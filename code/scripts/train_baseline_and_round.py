"""只在 CloudStudio GPU 上从同一对官方权重训练。每步恰好一次优化器更新。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
from time import perf_counter
import uuid

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.inference import (alphabet, checked, decode_ctc, decode_yolo, det_input,
                            make_det, make_rec, rec_input, rgb, sha256)
from scripts.cloud_runtime import (checked_config, git_commit, initial_files, read, ref, register,
                                   require_gpu, save, thresholds)

BASE = re.compile(r"R(?:0|[1-3]_(?:feedback|random))")


def verify_run(root, version):
    """评估和重放前全量校验。R0 尚未标定时允许 thresholds 为空。"""
    from scripts.export_snapshot import verify_snapshot
    root = Path(root)
    item = read(root / "registry/model_registry.json")[version]
    dataset = item["dataset_version"]
    if (item["model_version"] != version or not BASE.fullmatch(dataset)
            or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", item["git_commit"])
            or not re.fullmatch(re.escape(dataset) + r"(?:__fp16|__fp32|__retrain_[0-9a-f]+)?", version)):
        raise ValueError(f"训练记录版本异常 {version}")
    cfg = checked_config(root, item)
    if cfg["code_commit"] != item["git_commit"] or item["initial"] != cfg["initial"]:
        raise ValueError("登记的代码版本或初始权重与训练配置不一致")
    manifest = root / "data_assets/snapshots" / dataset / "manifest.json"
    if sha256(manifest) != item["manifest_sha256"]:
        raise ValueError(f"快照摘要不符 {dataset}")
    verify_snapshot(root, dataset)
    for role in ("det", "rec"):
        checked(root, item["weights"][role])
        if item["completed_steps"][role] != cfg[role]["max_steps"]:
            raise ValueError(f"优化步数不符 {version}/{role}")
    for key in ("det", "rec", "alphabet", "architecture"):
        checked(root, cfg["initial"][key])
    return item


def validate_cfg(cfg):
    aug = cfg["augmentation"]
    if (aug.get("flip_lr") is not False or aug.get("flip_ud") is not False or
            not 0 <= aug["perspective"] <= .05 or not 0 <= aug["brightness"] <= .3):
        raise ValueError("仅允许轻度透视和明暗增强，禁止水平或垂直翻转")
    if cfg["schedule"] != "constant" or cfg["optimizer"] != "AdamW":
        raise ValueError("本协议使用固定学习率 AdamW")
    for role in ("det", "rec"):
        opts = cfg[role]
        if (any(type(opts[k]) is not int or opts[k] < 1 for k in ("max_steps", "batch_size"))
                or not 0 < opts["lr"] < 1):
            raise ValueError(f"{role} 步数、批量或学习率不合法")
    if cfg["det"]["size"] % 32 or cfg["det"]["size"] < 32:
        raise ValueError("YOLO 输入长宽须为正的 32 倍数")
    if (cfg["rec"]["height"], cfg["rec"]["width"]) != (48, 320):
        raise ValueError("本配置按 PP-OCRv4 的 48×320 输入校验")


def dataset_files(snapshot, manifest, chars):
    ids = [row["image_id"] for row in manifest["images"]]
    pairs = [(snapshot / "yolo/images" / f"{i}.png", snapshot / "yolo/labels" / f"{i}.txt") for i in ids]
    rec = (snapshot / "paddle_rec").resolve()
    lines = []
    # 单位与全部真实转录均须被词典覆盖，禁止静默丢字符。
    required = set("能量蛋白质钠千焦千卡kJkcal克毫克gmg0123456789.% ")
    for line in (rec / "rec_gt.txt").read_text(encoding="utf-8").splitlines():
        name, text = line.split("\t", 1)
        path = (rec / name).resolve()
        if not path.is_relative_to(rec) or not text or not path.is_file():
            raise ValueError(f"行图引用缺失或越界 {name}")
        lines.append((path, text))
        required.update(text)
    missing = required - set(chars)
    if missing:
        raise ValueError(f"字符字典缺少 {sorted(missing)}，须在 R0 前固定完整字典及配套权重")
    if len(lines) != 3 * len(pairs) or any(not p.is_file() for pair in pairs for p in pair):
        raise ValueError("训练数据数量不匹配")
    return pairs, lines


def _batches(items, opts, rng):
    # 每轮洗牌后顺序消费。跨越 epoch 边界时接续下一批，避免最后一批改变 batch size。
    remaining = []
    for _ in range(opts["max_steps"]):
        count = opts["batch_size"]
        while len(remaining) < count:
            batch = list(items)
            rng.shuffle(batch)
            remaining.extend(batch)
        yield remaining[:count]
        del remaining[:count]


def augment(image, cfg, rng, boxes=()):
    """只向内微调四角，四点透视后重新取水平外包框。"""
    import cv2
    import numpy as np
    from PIL import Image, ImageEnhance
    w, h = image.size
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    offsets = np.array([[rng.random(), rng.random()] for _ in src], dtype=np.float32)
    dst = src + (np.array([w, h], dtype=np.float32) - 2*src) * offsets * cfg["perspective"]
    warp = cv2.getPerspectiveTransform(src, dst)
    out = Image.fromarray(cv2.warpPerspective(np.asarray(image), warp, (w, h),
                                             borderMode=cv2.BORDER_REPLICATE))
    out = ImageEnhance.Brightness(out).enhance(1 + rng.uniform(-1, 1)*cfg["brightness"])
    warped = []
    for cls, cx, cy, bw, bh in boxes:
        corners = np.array([[(cx+i*bw/2)*w, (cy+j*bh/2)*h]
                            for i in (-1,1) for j in (-1,1)], np.float32)
        pts = cv2.perspectiveTransform(corners[None], warp)[0]
        warped.append((cls, *pts.min(axis=0), *pts.max(axis=0)))
    return out, warped


def _record(log, role, step, loss):
    value = float(loss)
    if not math.isfinite(value):
        raise ValueError(f"{role} 在第 {step} 步损失非有限值")
    log.write(json.dumps({"model": role, "step": step, "loss": value}) + "\n")
    log.flush()


def _initial_detector(root, cfg):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    # v8 检测头从 80 类改为 3 类，仅迁移形状兼容的官方参数。
    net = make_det()
    net.load(YOLO(str(checked(root, cfg["initial"]["det"]))).model)
    net.args = get_cfg()
    return net.to("cuda:0")


def _probe_models(root, cfg, chars, pairs, lines):
    """仅在云端加载两套初始参数，做一次前向检查，尽早发现包或字典问题。"""
    import torch
    import paddle
    detector = _initial_detector(root, cfg)
    detector.eval()
    im = rgb(pairs[0][0])
    x, t = det_input(im, cfg["det"]["size"])
    with torch.no_grad():
        out = detector(torch.from_numpy(x[None]).to("cuda:0"))[0].cpu().numpy()
        decode_yolo(out, t, im.size, cfg["det"])
    del detector
    torch.cuda.empty_cache()
    recognizer = make_rec(root, checked(root, cfg["initial"]["architecture"]), len(chars),
                          checked(root, cfg["initial"]["rec"]), initial=True)
    recognizer.eval()
    x = rec_input(rgb(lines[0][0]), cfg["rec"])
    with paddle.no_grad():
        decode_ctc(recognizer(paddle.to_tensor(x[None])).numpy()[0], chars)
    del recognizer
    gc.collect()
    paddle.device.cuda.empty_cache()


def _fit_det(root, cfg, pairs, target, log):
    require_gpu(train=True)
    import numpy as np
    import torch
    opts = cfg["det"]
    size = opts["size"]
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    net = _initial_detector(root, cfg).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=opts["lr"], weight_decay=cfg["weight_decay"])
    for step, batch in enumerate(_batches(pairs, opts, rng), 1):
        xs, labels = [], []
        for idx, (photo, label) in enumerate(batch):
            raw = [list(map(float, line.split())) for line in label.read_text().splitlines()]
            im, boxes = augment(rgb(photo), cfg["augmentation"], rng, raw)
            x, (sx, sy, dx, dy) = det_input(im, size)
            xs.append(x)
            for cls, x1, y1, x2, y2 in boxes:
                labels.append([idx, cls, ((x1+x2)*sx/2+dx)/size, ((y1+y2)*sy/2+dy)/size,
                               (x2-x1)*sx/size, (y2-y1)*sy/size])
        ys = torch.as_tensor(labels, dtype=torch.float32, device="cuda:0")
        payload = {"img": torch.from_numpy(np.stack(xs)).to("cuda:0"),
                   "batch_idx": ys[:, 0], "cls": ys[:, 1:2], "bboxes": ys[:, 2:]}
        optimizer.zero_grad(set_to_none=True)
        loss, _ = net(payload)
        loss = loss.sum() / len(batch)
        _record(log, "det", step, loss.detach().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
    torch.save(net.state_dict(), target)
    return step


def _enable_ctc_backbone(net):
    # PP-OCRv4 双头基线有 NRTR 为骨干提供梯度。本项目只保留 CTC，
    # 因而要关闭 SVTR 的 stop_gradient，避免仅训练识别头。
    svtr = net.ctc_encoder.encoder
    if not hasattr(svtr, "use_guide"):
        raise RuntimeError("PP-OCRv4 编码器与固定版本不符")
    svtr.use_guide = False


def _fit_rec(root, cfg, lines, chars, target, log):
    require_gpu(train=True)
    import numpy as np
    import paddle
    paddle.seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    opts = cfg["rec"]
    indexes = {ch: i for i, ch in enumerate(chars)}
    net = make_rec(root, checked(root, cfg["initial"]["architecture"]), len(chars),
                   checked(root, cfg["initial"]["rec"]), initial=True)
    _enable_ctc_backbone(net)
    net.train()
    optimizer = paddle.optimizer.AdamW(learning_rate=opts["lr"], parameters=net.parameters(),
                                       grad_clip=paddle.nn.ClipGradByGlobalNorm(10.),
                                       weight_decay=cfg["weight_decay"])
    for step, batch in enumerate(_batches(lines, opts, rng), 1):
        xs, ys = [], []
        for path, text in batch:
            im, _ = augment(rgb(path), cfg["augmentation"], rng)
            xs.append(rec_input(im, opts))
            ys.append([indexes[ch] for ch in text])
        lens = [len(y) for y in ys]
        padded = [y + [0] * (max(lens) - len(y)) for y in ys]
        optimizer.clear_grad()
        logits = net(paddle.to_tensor(np.stack(xs)))
        timesteps = logits.shape[1]
        if any(len(y) + sum(a == b for a,b in zip(y, y[1:])) > timesteps for y in ys):
            raise ValueError("字符及重复间隔超过 CTC 输出步数，请核对转录或重新约定输入宽度")
        loss = paddle.nn.functional.ctc_loss(logits.transpose([1, 0, 2]),
                    paddle.to_tensor(padded, dtype="int32"),
                    paddle.full([len(ys)], timesteps, dtype="int64"),
                    paddle.to_tensor(lens, dtype="int64"), blank=0, reduction="mean")
        _record(log, "rec", step, loss.item())
        loss.backward()
        if step == 1 and not any(p.grad is not None for p in net.backbone.parameters()):
            raise RuntimeError("识别器骨干无梯度，未更新参数")
        optimizer.step()
    paddle.save(net.state_dict(), str(target))
    return step


def _prepare(root, version, prior=None):
    from scripts.export_snapshot import verify_snapshot
    if not BASE.fullmatch(version):
        raise ValueError("版本必须是 R0 或 R1 至 R3 的 feedback / random 分支")
    cfg_path = root / "code/configs/training.json"
    if not cfg_path.is_file():
        cfg_path = root / "configs/training.json"
    source = read(cfg_path) if prior is None else checked_config(root, prior)
    validate_cfg(source)
    lock = read(root / "registry/initial_lock.json")
    if initial_files(root, source) != lock:
        raise ValueError("初始权重、字典、架构或 PaddleOCR 代码已变化，拒绝训练")
    commit = git_commit(root)
    if prior and (prior["backend"] != "native" or commit != prior["git_commit"] or any(
            source[k] != lock[k] for k in ("initial", "paddleocr_commit"))):
        raise ValueError("重训要求原生组合及其原始 Git 提交")
    if prior is None and (root / "registry/final_freeze.json").exists():
        raise ValueError("已封存终局，请勿追加实验")
    registry = root / "registry/model_registry.json"
    entries = read(registry) if registry.exists() else {}
    if prior is None and version in entries:
        raise ValueError(f"{version} 已登记，禁止覆盖")
    if version != "R0":
        base = verify_run(root, "R0")
        if not prior:
            target_cfg = checked_config(root, base)
            if (source != {k: v for k, v in target_cfg.items() if k not in ("initial", "paddleocr_commit", "environment", "code_commit")}
                    or base["git_commit"] != commit):
                raise ValueError("训练配置或代码改变，无法与 R0 等预算对照")
            prev = int(version[1]) - 1
            if prev:
                for arm in ("feedback", "random"):
                    verify_run(root, f"R{prev}_{arm}")
    th = thresholds(root) if prior or version != "R0" else None
    snap = root / "data_assets/snapshots" / version
    manifest = verify_snapshot(root, version)
    chars = alphabet(checked(root, lock["initial"]["alphabet"]))
    pairs, lines = dataset_files(snap, manifest, chars)
    from scripts.ingest_and_split import load_partitions, round_budget
    increment = round_budget(load_partitions(root))
    if len(pairs) != 24 + int(version[1]) * increment:
        raise ValueError("图片数量与冻结配额不符")
    return {**source, **lock}, commit, th, sha256(snap / "manifest.json"), chars, pairs, lines


def run(root, version, *, prior=None, check_only=False):
    env = require_gpu(train=not check_only)
    root = Path(root).resolve()
    cfg, commit, th, digest, chars, pairs, lines = _prepare(root, version, prior)
    _probe_models(root, cfg, chars, pairs, lines)
    if check_only:
        return {"version": version, "images": len(pairs), "rows": len(lines),
                "git_commit": commit, "manifest_sha256": digest, "gpu": env["gpu"]}
    # 重训复用原始配置字节，当前实测环境另列归档，避免污染三元组。
    if not prior:
        cfg["environment"] = env
        cfg["code_commit"] = commit
    name = version if not prior else version + "__retrain_" + uuid.uuid4().hex[:12]
    folder = root / "artifacts/models" / name
    folder.mkdir(parents=True, exist_ok=False)
    cfg_path = folder / "training.json"
    save(cfg_path, cfg)
    if prior and sha256(cfg_path) != prior["config_sha256"]:
        raise ValueError("历史配置摘要不一致")
    save(folder / "environment.json", env)
    det, rec = folder / "det.pt", folder / "rec.pdparams"
    start = perf_counter()
    stamp = datetime.now(timezone.utc).isoformat()
    with (folder / "loss.jsonl").open("x") as log:
        det_steps = _fit_det(root, cfg, pairs, det, log)
        det_time = perf_counter() - start
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        start_rec = perf_counter()
        rec_steps = _fit_rec(root, cfg, lines, chars, rec, log)
        rec_time = perf_counter() - start_rec
    if (det_steps, rec_steps) != (cfg["det"]["max_steps"], cfg["rec"]["max_steps"]):
        raise RuntimeError("未完成足额更新，禁止发布")
    # 再验一次，避免训练过程中快照或代码被改动。
    if _prepare(root, version, prior)[1:4] != (commit, th, digest):
        raise ValueError("训练期间材料发生变化，禁止注册")
    entry = dict(model_version=name, dataset_version=version, git_commit=commit,
                 backend="native", manifest_sha256=digest, thresholds=th,
                 train_config_path=str(cfg_path.relative_to(root)), config_sha256=sha256(cfg_path),
                 weights={"det": ref(root, det), "rec": ref(root, rec)}, initial=cfg["initial"],
                 started_at=stamp, elapsed_seconds=perf_counter()-start,
                 stage_seconds={"det": det_time, "rec": rec_time},
                 completed_steps={"det": det_steps, "rec": rec_steps},
                 evaluation=cfg["evaluation"], environment=ref(root, folder / "environment.json"),
                 log=ref(root, folder / "loss.jsonl"),
                 reproduced_from=prior["model_version"] if prior else None)
    register(root, entry)
    return name


def full_retrain(root, version):
    require_gpu(train=True)
    prior = verify_run(root, version)
    return run(root, prior["dataset_version"], prior=prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--round", required=True, help="R0、R1_feedback、R1_random 等")
    parser.add_argument("--check-only", action="store_true", help="云端检查依赖、锁、配额及一次初始参数前向推理")
    args = parser.parse_args()
    print(run(args.root, args.round, check_only=args.check_only))


if __name__ == "__main__":
    main()
