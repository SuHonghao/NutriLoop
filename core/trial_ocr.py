"""采集前试读。只用已发布的 PP-OCRv4 ONNX 参数做前向推理。与正式模型登记完全隔离。"""
from __future__ import annotations

from core.inference import group_tokens

class TrialOCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)

    def predict(self, image):
        import numpy as np
        pixels=np.ascontiguousarray(np.asarray(image.convert("RGB"))[:,:,::-1])
        blocks,_=self.engine(pixels,use_cls=False)
        # OCR 提供文字置信度，没有营养行检测置信度。交给规则服务提示逐行人工核对。
        return group_tokens([(r[0],(r[1],r[2])) for r in blocks or []])
