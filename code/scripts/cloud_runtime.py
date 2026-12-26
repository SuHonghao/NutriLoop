"""云端环境与只读证据校验。所有优化器调用均须通过此门禁。"""
from __future__ import annotations

from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from core.inference import checked, sha256
from scripts.cloud_identity import require_cloud


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data, *, replace=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
            fp.write("\n")
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def ref(root, path):
    return {"path": str(Path(path).resolve().relative_to(Path(root).resolve())), "sha256": sha256(path)}


def require_gpu(*, train=False):
    env = require_cloud(train=train)
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    import paddle
    if not torch.cuda.is_available() or not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
        raise RuntimeError("PyTorch 与 Paddle 必须均能看到 CloudStudio CUDA 设备，禁止回退 CPU")
    paddle.set_device("gpu:0")
    if not paddle.device.get_device().startswith("gpu:"):
        raise RuntimeError("Paddle 未启用 GPU")
    env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), system=platform.platform(),
               python=platform.python_version(),
               dependencies={dist.metadata["Name"]: dist.version for dist in metadata.distributions()
                             if dist.metadata["Name"]})
    return env


def git_commit(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal", "--", "."):
        raise RuntimeError(f"{root} 存在未提交变更，先固定代码版本并排除数据与生成目录")
    return commit


def register(root, entry):
    import fcntl
    file = Path(root) / "registry/model_registry.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    with (file.parent / ".model_registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reg = read(file) if file.exists() else {}
        key = entry["model_version"]
        if key in reg:
            raise FileExistsError(f"拒绝覆盖模型 {key}")
        reg[key] = entry
        save(file, reg, replace=True)


def thresholds(root):
    path = Path(root) / "registry/thresholds.json"
    digest = Path(str(path) + ".sha256").read_text().strip().split()[0]
    if sha256(path) != digest:
        raise ValueError("置信度阈值锁摘要不符")
    values = read(path)
    if not all(isinstance(values[k], (float, int)) and 0 <= values[k] <= 1 for k in ("det", "rec")):
        raise ValueError("置信度阈值超出范围")
    return values


def initial_files(root, cfg):
    # 配置为项目相对路径。锁文件同时记录上游仓库版本与全部初始文件。
    root = Path(root)
    refs = {k: ref(root, root / p) for k, p in cfg["inputs"].items()}
    from scripts.cloud_assets import pins, verified_source
    source = root / "vendor/PaddleOCR"
    commit = git_commit(source) if (source / ".git").exists() else verified_source(source)
    expected = pins()
    if commit != expected["commit"]:
        raise ValueError("PaddleOCR 上游版本不符")
    for role in ("det", "rec"):
        actual = refs[role]
        expected_hash = expected["weights"].get(actual["path"])
        if not expected_hash or actual["sha256"] != expected_hash:
            raise ValueError(f"{role} 初始权重与登记的官方文件不符")
    return {"initial": refs, "paddleocr_commit": commit}


def checked_config(root, entry):
    path = checked(root, {"path": entry["train_config_path"], "sha256": entry["config_sha256"]})
    return read(path)
