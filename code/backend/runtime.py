"""线上版本只在装载、试推理与准入全部通过后更换。无 CUDA 设备自动回退已核验的同源 ONNX FP32。"""
from __future__ import annotations
from dataclasses import dataclass, field
import threading
import json
from PIL import Image
from scripts import gatekeeper
from scripts.eval_io import run_identity
from core import inference

LABELS = ("energy_row","protein_row","sodium_row")


def lossless_onnx(root, version: str) -> bool:
    """判定指定 ONNX FP32 版本是否源自已批准的原生版本，且固定验证集正确行数不降、漏检数不升（零精度损失）。"""
    if not version.endswith("__fp32"):
        return False
    base = version[:-6]
    reg_file = root / "registry/model_registry.json"
    hist_file = root / "registry/gate_history.json"
    base_app = root / f"registry/approvals/{base}.json"
    if not (reg_file.is_file() and hist_file.is_file() and base_app.is_file()):
        return False
    if not gatekeeper.is_approved(root, base):
        return False
    registry = json.loads(reg_file.read_text())
    entry = registry.get(version)
    if not entry or entry.get("converted_from") != base:
        return False
    base_val = json.loads(base_app.read_text()).get("validation", {})
    ident = run_identity(entry)
    for row in reversed(json.loads(hist_file.read_text())):
        val = row.get("validation") or {}
        if row.get("version") == version and val.get("identity") == ident:
            return (
                val.get("healthy") is True
                and val.get("correct", -1) >= base_val.get("correct", 999)
                and val.get("missed", 999) <= base_val.get("missed", -1)
            )
    return False


@dataclass
class Loaded:
    """线程安全的已加载模型容器，串行化单实例推理调用。"""
    version: str
    model: object
    thresholds: dict
    mutex: threading.Lock = field(default_factory=threading.Lock)

    def predict(self,image):
        with self.mutex:
            return self.model.predict(image)


class Runtime:
    """线上推理运行时管理器：负责模型准入校验、无 CUDA 自动 ONNX 回退、R0 样本健康探测及原子版本切换/回滚。"""
    def __init__(self,root):
        self.root=root
        self.current = self.previous = None
        self.mutex=threading.Lock()
        self.state=root/"registry/deployment_state.json"
        if self.state.exists():
            self.current=self.prepare(json.loads(self.state.read_text())["current"])

    def prepare(self,version):
        """按准入记录加载目标模型（无 GPU 时自动尝试同源无损 ONNX FP32），并用 R0 样本做试推理健康检查。"""
        if not (gatekeeper.is_approved(self.root,version) or lossless_onnx(self.root,version)):
            raise ValueError("没有有效的验证准入记录")
        registry=json.loads((self.root/"registry/model_registry.json").read_text())
        entry=registry[version]
        actual_version=version
        try:
            engine=inference.load_model(self.root,version)
        except RuntimeError as exc:
            fp32=f"{version}__fp32"
            if "CUDA" not in str(exc) or fp32 not in registry or not (
                gatekeeper.is_approved(self.root,fp32) or lossless_onnx(self.root,fp32)
            ):
                raise
            engine=inference.load_model(self.root,fp32)
            entry=registry[fp32]
            actual_version=fp32
        candidate=Loaded(actual_version,engine,entry["thresholds"])
        # 不读取验证或测试图，健康检查只用已复核的训练侧样本。
        sample=next((self.root/"data_assets/snapshots/R0/yolo/images").glob("*.png"),None)
        if not sample:
            raise ValueError("缺少 R0 健康检查样本")
        with Image.open(sample) as img:
            rows=candidate.predict(img.convert("RGB"))
        if not rows or any(r["row_label"] not in LABELS or len(r["bbox"])!=4 for r in rows):
            raise ValueError("试推理未输出可用行")
        return candidate

    def switch(self,version=None,rollback=False):
        """原子切换线上模型版本或一键回滚至上一稳定版本；新版本装载失败时保持当前服务不中断。"""
        with self.mutex:
            old = self.current
            state=json.loads(self.state.read_text()) if self.state.exists() else {}
            cur_base = (old.version.split("__")[0] if old else None)
            if rollback:
                version=state.get("previous_stable_deployment")
            if not version or version==(old.version if old else None) or (rollback and version==cur_base and old and old.version==version):
                raise ValueError("没有可切换的目标版本")
            if not rollback:
                if gatekeeper.is_approved(self.root,version):
                    permit=json.loads((self.root/f"registry/approvals/{version}.json").read_text())
                    if permit.get("previous") not in ((old.version if old else None), cur_base):
                        raise ValueError("准入对照版已变化，请重新验证")
                elif not lossless_onnx(self.root,version):
                    raise ValueError("目标版本未通过验证")
            if rollback and self.previous and self.previous.version in (version, f"{version}__fp32"):
                new=self.previous
            else:
                new=self.prepare(version)
            target_record = version.split("__")[0] if lossless_onnx(self.root,version) and not gatekeeper.is_approved(self.root,version) else version
            if gatekeeper.is_approved(self.root,target_record) and state.get("current") != target_record:
                result=gatekeeper.record_switch(self.root,target_record,state.get("current"))
            else:
                result={**state, "loaded_version": new.version}
            self.previous,self.current=old,new
            return result
