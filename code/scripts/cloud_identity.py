"""纯标准库检查。安装依赖前也须使用同一套 CloudStudio 门禁。"""
import hashlib
import os
import platform
import re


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
