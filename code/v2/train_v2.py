"""NutriLoop V2 两阶段高精度模型训练脚本（运行于 CloudStudio Tesla T4 GPU）。

完整训练三套模型（全部与已冻结 R0–R3 资产隔离，输出至 --out）：
  - Stage 1: YOLOv8s 整表 ROI 检测器（640px, 60 epochs, Cosine LR + 强旋转/透视/明暗增强）
  - Stage 2: YOLOv8m 矫正表内三行高精检测器（960px, 100 epochs, Cosine LR + 强光影/透视增强）
  - Stage 3: PP-OCRv4 单行高清文本识别器精调（48×320, 40 epochs, Cosine LR + 真实+合成 9,000+ 行）

同时保留完整训练日志、验证集指标曲线与权重 SHA-256 清单。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageEnhance

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_stage1_table(dataset_dir: Path, out_dir: Path, epochs: int = 60, imgsz: int = 640, batch: int = 16, device: str = "0"):
    from ultralytics import YOLO
    s1_yaml = (dataset_dir / "stage1_table/data.yaml").resolve()
    t0 = perf_counter()
    model = YOLO("yolov8s.pt")
    results = model.train(
        data=str(s1_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(out_dir / "runs"),
        name="stage1_table_yolov8s",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        weight_decay=0.0005,
        # 强几何与光影增强：适配任意倾角、反光、弱光包装拍照
        degrees=35.0,
        translate=0.12,
        scale=0.5,
        shear=4.0,
        perspective=0.0008,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.45,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.8,
        close_mosaic=10,
        patience=20,
        workers=4,
        seed=20261227,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights/best.pt"
    dst = out_dir / "weights/stage1_table.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(best.read_bytes())
    return {
        "stage": "stage1_table",
        "weight": str(dst),
        "sha256": sha256_file(dst),
        "elapsed_s": round(perf_counter() - t0, 2),
        "epochs": epochs,
        "imgsz": imgsz,
    }


def train_stage2_rows(dataset_dir: Path, out_dir: Path, epochs: int = 100, imgsz: int = 960, batch: int = 8, device: str = "0"):
    from ultralytics import YOLO
    s2_yaml = (dataset_dir / "stage2_rows/data.yaml").resolve()
    t0 = perf_counter()
    model = YOLO("yolov8m.pt")
    results = model.train(
        data=str(s2_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(out_dir / "runs"),
        name="stage2_rows_yolov8m",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=4.0,
        weight_decay=0.0005,
        # 矫正后表内仍可能有轻微残余倾角、强反光与弱光
        degrees=6.0,
        translate=0.08,
        scale=0.35,
        shear=2.0,
        perspective=0.0004,
        hsv_h=0.02,
        hsv_s=0.55,
        hsv_v=0.50,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.5,
        close_mosaic=15,
        patience=25,
        workers=4,
        seed=20261227,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights/best.pt"
    dst = out_dir / "weights/stage2_rows.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(best.read_bytes())
    return {
        "stage": "stage2_rows",
        "weight": str(dst),
        "sha256": sha256_file(dst),
        "elapsed_s": round(perf_counter() - t0, 2),
        "epochs": epochs,
        "imgsz": imgsz,
    }


def _augment_rec_crop(im: Image.Image, rng: random.Random) -> Image.Image:
    """对单行裁图施加定向反光/弱光/轻微透视/模糊增广，贴合实拍难例分布。"""
    w, h = im.size
    arr = np.asarray(im, dtype=np.float32)

    # 轻度透视微扰
    if rng.random() < 0.6:
        j = rng.uniform(0.005, 0.025)
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + np.array([
            [rng.uniform(0, j) * w, rng.uniform(0, j) * h],
            [-rng.uniform(0, j) * w, rng.uniform(0, j) * h],
            [-rng.uniform(0, j) * w, -rng.uniform(0, j) * h],
            [rng.uniform(0, j) * w, -rng.uniform(0, j) * h],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        arr = cv2.warpPerspective(arr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 模拟反光亮点或弱光欠曝
    r = rng.random()
    if r < 0.25:
        # 局部高光斑
        cx = rng.uniform(0.1, 0.9) * w
        cy = rng.uniform(0.1, 0.9) * h
        rx = rng.uniform(0.08, 0.30) * w
        ry = rng.uniform(0.25, 0.70) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        spot = np.exp(-0.5 * (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2))
        arr = arr + spot[:, :, None] * rng.uniform(60.0, 145.0)
    elif r < 0.50:
        # 弱光 + ISO 噪点
        gain = rng.uniform(0.42, 0.78)
        gamma = rng.uniform(1.2, 2.0)
        arr = ((np.clip(arr, 0, 255) / 255.0) ** gamma) * 255.0 * gain
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(3.0, 12.0), arr.shape)
        arr = arr + noise

    out = np.clip(arr, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.0))
    pil = Image.fromarray(out)
    if rng.random() < 0.4:
        pil = ImageEnhance.Contrast(pil).enhance(rng.uniform(0.75, 1.35))
    return pil


def train_stage3_rec(
    repo_root: Path,
    dataset_dir: Path,
    out_dir: Path,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.5e-4,
):
    """基于官方 PP-OCRv4 中文学生模型全参数微调（Cosine LR + 验证集最佳权重保存）。"""
    import paddle
    from core.inference import alphabet, decode_ctc, make_rec, rec_input, rgb
    from core.metrics import normalized

    t0 = perf_counter()
    paddle.set_device("gpu:0")
    paddle.seed(20261227)
    rng = random.Random(20261227)

    arch = repo_root / "vendor/PaddleOCR/configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml"
    alpha_path = repo_root / "vendor/PaddleOCR/ppocr/utils/ppocr_keys_v1.txt"
    init_ckpt = repo_root / "pretrained/ch_PP-OCRv4_rec_train/student.pdparams"
    chars = alphabet(alpha_path)
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    rec_cfg = {"height": 48, "width": 320}

    s3_dir = dataset_dir / "stage3_rec"

    def load_split(name: str):
        rows = []
        for line in (s3_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            rel, txt = line.split("\t", 1)
            p = s3_dir / rel
            if p.is_file() and txt and all(ch in char_to_idx for ch in txt):
                rows.append((p, txt))
        return rows

    train_rows = load_split("train")
    val_rows = load_split("val")
    print(f"[stage3_rec] train_rows={len(train_rows)}, val_rows={len(val_rows)}, epochs={epochs}", flush=True)

    net = make_rec(repo_root, arch, len(chars), init_ckpt, initial=True)
    # 关闭 SVTR stop_gradient，让整个骨干与 CTC 头共同进化
    net.ctc_encoder.encoder.use_guide = False

    steps_per_epoch = max(1, math.ceil(len(train_rows) / batch_size))
    total_steps = steps_per_epoch * epochs
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=lr, T_max=total_steps, eta_min=lr * 0.02)
    optimizer = paddle.optimizer.AdamW(
        learning_rate=scheduler,
        parameters=net.parameters(),
        grad_clip=paddle.nn.ClipGradByGlobalNorm(10.0),
        weight_decay=1e-4,
    )

    best_acc = -1.0
    dst = out_dir / "weights/stage3_rec.pdparams"
    dst.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "runs/stage3_rec_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as logf:
        for ep in range(1, epochs + 1):
            net.train()
            rng.shuffle(train_rows)
            ep_loss = 0.0
            n_batches = 0
            for i in range(0, len(train_rows), batch_size):
                batch = train_rows[i : i + batch_size]
                xs, ys = [], []
                for p, txt in batch:
                    im = _augment_rec_crop(rgb(p), rng)
                    xs.append(rec_input(im, rec_cfg))
                    ys.append([char_to_idx[ch] for ch in txt])
                lens = [len(y) for y in ys]
                max_l = max(lens)
                padded = [y + [0] * (max_l - len(y)) for y in ys]
                optimizer.clear_grad()
                logits = net(paddle.to_tensor(np.stack(xs)))
                T = logits.shape[1]
                # 过滤极少数超长异常样本防 CTC 报错
                valid_idx = [k for k, y in enumerate(ys) if len(y) + sum(a == b for a, b in zip(y, y[1:])) <= T]
                if not valid_idx:
                    continue
                if len(valid_idx) < len(ys):
                    logits = paddle.gather(logits, paddle.to_tensor(valid_idx, dtype="int32"), axis=0)
                    padded = [padded[k] for k in valid_idx]
                    lens = [lens[k] for k in valid_idx]
                loss = paddle.nn.functional.ctc_loss(
                    logits.transpose([1, 0, 2]),
                    paddle.to_tensor(padded, dtype="int32"),
                    paddle.full([len(lens)], T, dtype="int64"),
                    paddle.to_tensor(lens, dtype="int64"),
                    blank=0,
                    reduction="mean",
                )
                loss.backward()
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
                n_batches += 1

            # 验证集整行归一化完全匹配率
            net.eval()
            ok = 0
            with paddle.no_grad():
                for i in range(0, len(val_rows), batch_size):
                    batch = val_rows[i : i + batch_size]
                    xs = [rec_input(rgb(p), rec_cfg) for p, _ in batch]
                    probs = net(paddle.to_tensor(np.stack(xs))).numpy()
                    for prob, (_, gt) in zip(probs, batch):
                        pred_txt, _ = decode_ctc(prob, chars)
                        if normalized(pred_txt) == normalized(gt):
                            ok += 1
            val_acc = ok / max(1, len(val_rows))
            avg_loss = ep_loss / max(1, n_batches)
            rec_log = {"epoch": ep, "loss": round(avg_loss, 5), "val_acc": round(val_acc, 4), "val_ok": ok, "val_total": len(val_rows)}
            logf.write(json.dumps(rec_log) + "\n")
            logf.flush()
            print(f"[stage3_rec] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc*100:.2f}% ({ok}/{len(val_rows)})", flush=True)
            if val_acc >= best_acc:
                best_acc = val_acc
                paddle.save(net.state_dict(), str(dst))

    return {
        "stage": "stage3_rec",
        "weight": str(dst),
        "sha256": sha256_file(dst),
        "best_val_acc": round(best_acc, 4),
        "elapsed_s": round(perf_counter() - t0, 2),
        "epochs": epochs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=REPO_ROOT)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", default="1,2,3", help="要训练的阶段，如 1,2,3")
    p.add_argument("--s1-epochs", type=int, default=60)
    p.add_argument("--s2-epochs", type=int, default=100)
    p.add_argument("--s3-epochs", type=int, default=35)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    summary = {}
    if "1" in stages:
        summary["stage1"] = train_stage1_table(args.dataset, args.out, epochs=args.s1_epochs, device=args.device)
    if "2" in stages:
        summary["stage2"] = train_stage2_rows(args.dataset, args.out, epochs=args.s2_epochs, device=args.device)
    if "3" in stages:
        summary["stage3"] = train_stage3_rec(args.repo, args.dataset, args.out, epochs=args.s3_epochs)

    (args.out / "v2_training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[train_v2] ALL DONE:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
