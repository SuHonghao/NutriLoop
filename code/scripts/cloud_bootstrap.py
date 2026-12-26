"""CloudStudio 启动检查。仅 --prepare 创建隔离环境、下载依赖并检查前向推理。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from scripts.cloud_identity import require_cloud

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
VENV = ROOT / "runtime/cloud310"
TORCH = "https://download.pytorch.org/whl/cu118"
PADDLE = ("https://paddle-whl.cdn.bcebos.com/stable/cu118/paddlepaddle-gpu/"
          "paddlepaddle_gpu-2.6.2-cp310-cp310-linux_x86_64.whl")


def gpu_library_path(venv, existing=""):
    """兼容 Paddle 动态查找的无版本库名，仅在本项目 runtime 内建相对软链接。"""
    runtime = ROOT / "runtime"
    venv = Path(venv).resolve()
    if venv != runtime / "cloud310" or runtime.is_symlink():
        raise ValueError("虚拟环境路径不符，请核对项目根目录")
    site = venv / "lib/python3.10/site-packages"
    links = runtime / "gpu-libs"
    if links.is_symlink() or site.resolve() != site:
        raise ValueError("项目 GPU 目录不能通过软链接指向别处")
    dirs = sorted(path for path in site.glob("nvidia/*/lib") if path.is_dir())
    libs = {}
    for path in dirs:
        if not path.resolve().is_relative_to(site):
            raise ValueError("NVIDIA 库目录越界")
        for file in path.glob("lib*.so.*"):
            match = re.fullmatch(r"(lib.+?\.so)\.(\d+(?:\.\d+)*)", file.name)
            if match and file.is_file() and file.resolve().is_relative_to(site):
                name, version = match.groups()
                libs.setdefault(name, {})[tuple(map(int, version.split(".")))] = file
    links.mkdir(exist_ok=True)
    for name, versions in libs.items():
        if len({v[0] for v in versions}) != 1:
            raise ValueError(f"发现不兼容的动态库版本 {name}，请核对环境")
        src = versions[max(versions)]
        dest = links / name
        if dest.is_symlink() and dest.resolve() == src.resolve():
            continue
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"已有不同的文件或链接，未覆盖 {dest}")
        dest.symlink_to(os.path.relpath(src, links))
    paths = [str(p) for p in (links, *dirs, site / "torch/lib")]
    paths.extend(p for p in existing.split(os.pathsep) if p)
    return os.pathsep.join(dict.fromkeys(paths))


def inspect_host(root):
    report = require_cloud()
    missing = [p for p in ("git", "nvidia-smi") if not shutil.which(p)]
    if missing:
        raise RuntimeError(f"缺少 {missing}，请检查 GPU 机型或镜像")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    if not gpu:
        raise RuntimeError("未发现 NVIDIA 显卡")
    lib, ver = platform.libc_ver()
    report.update(python=platform.python_version(), system=platform.machine(),
                  gpu=gpu, libc=f"{lib} {ver}", free_GiB=round(shutil.disk_usage(root).free/2**30, 1))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if platform.machine() != "x86_64" or lib != "glibc" or tuple(map(int, ver.split(".")[:2])) < (2, 28):
        raise RuntimeError("参考轮包要求 Linux x86_64 和 glibc 2.28 或更高版本")
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("用 python3.10 -m scripts.cloud_bootstrap 运行，或切换到具备 Python 3.10 的镜像")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--bundle", type=Path, help="项目目录外的 NutriLoop_SEED.zip")
    args = ap.parse_args()
    report = inspect_host(ROOT)
    if not args.prepare:
        print("诊断通过。添加 --prepare 才会进行环境准备。")
        return
    if args.bundle and not args.bundle.is_file():
        raise FileNotFoundError(args.bundle)
    if VENV.is_symlink() or not VENV.resolve().is_relative_to(ROOT):
        raise RuntimeError("云端环境路径异常")
    env = os.environ.copy()
    for k in ("NUTRILOOP_ALLOW_TRAIN", "PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(k, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PIP_REQUIRE_VIRTUALENV="1",
               PYTHONPATH=str(CODE),
               YOLO_CONFIG_DIR=str(ROOT/"runtime/ultralytics"), YOLO_AUTOINSTALL="false",
               FLAGS_allocator_strategy="auto_growth")
    py = VENV / "bin/python"
    if not (VENV / "pyvenv.cfg").is_file():
        if VENV.exists() and any(VENV.iterdir()):
            raise RuntimeError("目标目录非空且不是虚拟环境，未修改")
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], env=env, check=True)
    env.update(VIRTUAL_ENV=str(VENV), PATH=f"{VENV}/bin:{env['PATH']}")
    def run(*cmd):
        subprocess.run([str(py), *cmd], cwd=ROOT, env=env, check=True)
    run("-c", "import sys,pathlib; assert sys.prefix!=sys.base_prefix and sys.version_info[:2]==(3,10) "
        "and pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[1]).resolve()", str(VENV))
    install = ("-m", "pip", "install", "--timeout", "100", "--retries", "4")
    run(*install, "pip>=24,<26", "setuptools<81", "wheel")
    # CUDA 索引缺少部分构建依赖。仅从该索引取官方二进制包，
    # 再让普通索引按已安装的确切版本解析通用依赖。
    gpu_packages = ("torch==2.3.1+cu118", "torchvision==0.18.1+cu118")
    run(*install, "--no-deps", "--only-binary=:all:", "--index-url", TORCH, *gpu_packages)
    # 用官方 CUDA 11.8 轮包。续跑时只复用来自同一网址的确切版本。
    origin = ("from importlib.metadata import distribution; import json,sys; "
              "d=distribution('paddlepaddle-gpu'); "
              "assert d.version=='2.6.2' and json.loads(d.read_text('direct_url.json'))['url']==sys.argv[1]")
    probe = subprocess.run([str(py), "-c", origin, PADDLE], env=env, capture_output=True)
    deps = ["-r", "requirements.txt", "-r", "requirements-cloud.txt"]
    if probe.returncode:
        run(*install, "--force-reinstall", "--no-deps", PADDLE)
    run(*install, *gpu_packages, "paddlepaddle-gpu==2.6.2", *deps)
    run("-c", origin, PADDLE)
    run("-m", "pip", "check")
    # 与交互终端的激活脚本共用配置，首次 GPU 检查前即加入 cuDNN。
    env["LD_LIBRARY_PATH"] = gpu_library_path(VENV, env.get("LD_LIBRARY_PATH", ""))
    run("-m", "scripts.cloud_prepare", "check")
    if args.bundle:
        run("-m", "scripts.cloud_prepare", "restore", "--bundle", str(args.bundle.resolve()))
    else:
        run("-m", "scripts.cloud_prepare", "fetch")
    run("-m", "scripts.cloud_prepare", "lock")
    run("-m", "scripts.cloud_prepare", "probe")
    report["utc"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "model_probe_passed_no_training"
    report["source"] = "bundle" if args.bundle else "online"
    target = ROOT / "results/cloud"
    target.mkdir(exist_ok=True, parents=True)
    name = target / ("prepared_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    name.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"预检查完成，未训练。记录 {name}。后续使用 source scripts/activate_cloud.sh")


if __name__ == "__main__":
    main()
