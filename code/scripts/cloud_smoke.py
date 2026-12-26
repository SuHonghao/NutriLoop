"""仅在课程 CloudStudio 用合成输入验证两套框架各一次参数更新和重载。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import uuid

from scripts.cloud_identity import require_cloud


def _losses(log: Path):
    """两个优化器各产生且只产生一条有限损失记录。"""
    result = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        role, value = row["model"], row["loss"]
        if (role not in ("det", "rec") or role in result or row["step"] != 1
                or not math.isfinite(value)):
            raise ValueError(f"单步损失记录异常 {role}")
        result[role] = value
    if set(result) != {"det", "rec"}:
        raise ValueError("缺少检测或识别的单步损失记录")
    return result


def _delta(model, state):
    """检测与识别都抽查首个多维权重，排除仅有 BN 统计变化的情况。"""
    import numpy as np

    name, param = next((k, v) for k, v in model.named_parameters() if len(v.shape) > 1)
    before = param.detach().cpu().numpy().astype("float32")
    after = state[name].detach().cpu().numpy().astype("float32")
    diff = float(np.abs(after - before).max())
    if not math.isfinite(diff) or diff <= 0:
        raise ValueError(f"权重未发生有效更新 {name}")
    return {"parameter": name, "max_abs_update": diff}


def _synthetic(folder):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 640), "white")
    draw = ImageDraw.Draw(image)
    lines, boxes = [], []
    for idx, text in enumerate(("Energy 301kJ 4%", "Protein 3g 5%", "Na 123mg 6%")):
        y = 160 * (1 + idx)
        draw.text((100, y - 18), text, fill="black", font_size=32)
        lines.append((image.crop((80, y - 32, 560, y + 32)), text))
        boxes.append(f"{idx} 0.5 {y / 640} 0.75 0.10")
    label = folder / "boxes.txt"
    label.write_text("\n".join(boxes), encoding="utf-8")
    return [(image, label)], lines


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    # 先检查平台和单次显式许可，拒绝本机时连框架也不导入。
    require_cloud(train=True)
    from scripts import train_baseline_and_round as t
    env = t.require_gpu(train=True)
    import torch
    import paddle

    code_root = Path(__file__).resolve().parents[1]
    root = code_root.parent
    cfg = t.read(code_root / "configs/training.json")
    t.validate_cfg(cfg)
    lock = t.initial_files(root, cfg)
    if lock != t.read(root / "registry/initial_lock.json"):
        raise ValueError("初始材料与锁文件不一致")
    cfg.update(lock)
    for role in ("det", "rec"):
        cfg[role]["max_steps"] = 1  # 只改变内存副本，不改正式训练配置。
    chars = t.alphabet(t.checked(root, cfg["initial"]["alphabet"]))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), git=t.git_commit(root),
                  synthetic_only=True, gpu=env["gpu"], cuda=env["cuda"],
                  torch=str(torch.__version__), paddle=paddle.__version__)

    # 不读取照片分区，不调用正式训练入口或模型注册函数。
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pairs, lines = _synthetic(folder)
        t._probe_models(root, cfg, chars, pairs, lines)
        print("INITIAL_FORWARD_OK", flush=True)
        det, rec = folder / "det.pt", folder / "rec.pdparams"
        log_path = folder / "loss.jsonl"
        with log_path.open("x", encoding="utf-8") as log:
            steps = t._fit_det(root, cfg, pairs, det, log)
            if steps != 1:
                raise ValueError("检测更新步数异常")
            model = t._initial_detector(root, cfg)
            state = torch.load(det, map_location="cpu", weights_only=True)
            report["det"] = dict(steps=steps, batch=cfg["det"]["batch_size"], **_delta(model, state))
            model.load_state_dict(state)
            model.eval()
            image = pairs[0][0]
            x, transform = t.det_input(image, cfg["det"]["size"])
            with torch.no_grad():
                output = model(torch.from_numpy(x[None]).cuda())[0].cpu().numpy()
            t.decode_yolo(output, transform, image.size, cfg["det"])
            report["det"]["output"] = list(output.shape)
            del model, state
            torch.cuda.empty_cache()

            steps = t._fit_rec(root, cfg, lines, chars, rec, log)
            if steps != 1:
                raise ValueError("识别更新步数异常")
            model = t.make_rec(root, t.checked(root, cfg["initial"]["architecture"]), len(chars),
                               t.checked(root, cfg["initial"]["rec"]), initial=True)
            state = paddle.load(str(rec))
            report["rec"] = dict(steps=steps, batch=cfg["rec"]["batch_size"], **_delta(model, state))
            model.set_state_dict(state)
            model.eval()
            x = t.rec_input(lines[0][0], cfg["rec"])
            with paddle.no_grad():
                output = model(paddle.to_tensor(x[None])).numpy()
            t.decode_ctc(output[0], chars)
            report["rec"]["output"] = list(output.shape)
        for role, value in _losses(log_path).items():
            report[role]["loss"] = value

    report["status"] = "SYNTHETIC_GPU_STEP_OK"
    path = root / "results/cloud" / f"smoke_{uuid.uuid4().hex}.json"
    t.save(path, report)
    print(path, json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
