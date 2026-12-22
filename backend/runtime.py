"""线上版本只在装载、试推理与准入全部通过后更换。"""
from __future__ import annotations
from dataclasses import dataclass, field
import threading
import json
from PIL import Image
from scripts import gatekeeper
from core import inference

LABELS = ("energy_row","protein_row","sodium_row")
@dataclass
class Loaded:
    version: str
    model: object
    thresholds: dict
    mutex: threading.Lock = field(default_factory=threading.Lock)

    def predict(self,image):
        with self.mutex:
            return self.model.predict(image)

class Runtime:
    def __init__(self,root):
        self.root=root
        self.current = self.previous = None
        self.mutex=threading.Lock()
        self.state=root/"registry/deployment_state.json"
        if self.state.exists():
            self.current=self.prepare(json.loads(self.state.read_text())["current"])

    def prepare(self,version):
        if not gatekeeper.is_approved(self.root,version):
            raise ValueError("没有有效的验证准入记录")
        entry=json.loads((self.root/"registry/model_registry.json").read_text())[version]
        candidate=Loaded(version,inference.load_model(self.root,version),entry["thresholds"])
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
        with self.mutex:
            old = self.current
            state=json.loads(self.state.read_text()) if self.state.exists() else {}
            if rollback:
                version=state.get("previous_stable_deployment")
            if not version or version==(old.version if old else None):
                raise ValueError("没有可切换的目标版本")
            if not rollback:
                if not gatekeeper.is_approved(self.root,version):
                    raise ValueError("目标版本未通过验证")
                permit=json.loads((self.root/f"registry/approvals/{version}.json").read_text())
                if permit.get("previous") != (old.version if old else None):
                    raise ValueError("准入对照版已变化，请重新验证")
            if rollback and self.previous and self.previous.version==version:
                new=self.previous
            else:
                new=self.prepare(version)
            result=gatekeeper.record_switch(self.root,version,old.version if old else None)
            self.previous,self.current=old,new
            return result
