"""云端环境与只读证据校验。所有优化器调用均须通过此门禁。"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from core.inference import checked, sha256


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


def require_cloud(*, train=False):
    """核对 CloudStudio 预置域名与空间标识。缺任何一项立即终止，不引入框架。"""
    host = os.environ.get("X_IDE_SPACE_HOST", "").lower()
    region = os.environ.get("X_IDE_SPACE_REGION", "")
    key = os.environ.get("X_IDE_SPACE_KEY", "")
    if platform.system() != "Linux":
        raise RuntimeError("只允许在 CloudStudio Linux 工作空间运行，已拒绝本机执行")
    if not re.fullmatch(r"(?:[a-z0-9-]+\.)*cloudstudio\.(?:club|net)", host) or not (
            re.fullmatch(r"[a-zA-Z0-9_-]{8,128}", key) and re.fullmatch(r"[a-z0-9-]+", region)):
        raise RuntimeError("未识别到 CloudStudio 预置 X_IDE_SPACE_KEY / REGION / HOST，已停止")
    if train and os.environ.get("NUTRILOOP_ALLOW_TRAIN") != "cloudstudio":
        raise RuntimeError("未在云端显式开启本次训练 NUTRILOOP_ALLOW_TRAIN=cloudstudio")
    return {"region": region, "host": host,
            "workspace_sha256": hashlib.sha256(key.encode()).hexdigest()}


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
    return {"initial": refs, "paddleocr_commit": git_commit(root / "vendor/PaddleOCR")}


def checked_config(root, entry):
    path = checked(root, {"path": entry["train_config_path"], "sha256": entry["config_sha256"]})
    return read(path)
