"""将终局实测结果转成电子表格可读文件和可编辑 SVG。无需联网、字体文件或绘图库。"""
from __future__ import annotations

import argparse
from collections import Counter
from csv import DictWriter
from html import escape
import json
from pathlib import Path

from core.metrics import ERRORS


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _svg(path, width, height, content):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>'
        '<g font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#12283b">'
        + "".join(content) + "</g></svg>", encoding="utf-8")


def _text(x, y, text, size=14, anchor="start", color="#12283b"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">'
            f'{escape(str(text))}</text>')


def _rect(x, y, w, h, color):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>'


def _line(x1, y1, x2, y2, color="#dce3e8", dashed=False):
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1"{dash}/>'


def _circle(cx, cy, r, color, opacity="0.82"):
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" '
            f'fill-opacity="{opacity}" stroke="white" stroke-width="1.5"/>')


def _paired_chart(path, rows, increment):
    """生成 R1–R3 同轮反馈减随机配对差值热力矩阵 SVG（按 4 类拍摄条件与 12 款实拍商品双维度展开）。"""
    columns = [d for d in rows if d["kind"] == "paired"]
    names = {"clear": "清晰", "tilt": "斜拍", "glare": "反光", "low_light": "弱光"}
    svg = [_text(24, 34, "端到端正确率差值 · 反馈组减随机组", 21),
           _text(24, 61, f"每轮每组新增 {increment} 张。单位为百分点，绿色为反馈组较高，橙色为随机组较高。", 13)]
    for i in range(3):
        svg.append(_text(305+125*i, 98, f"R{i+1}", 15, "middle"))
    y = 110
    for key, title in (("condition", "按拍摄条件"), ("product_id", "按商品编号")):
        svg.append(_text(24, y+17, title, 16))
        y += 26
        for name in sorted(columns[0]["groups_pp"][key]):
            text = names.get(name, name) if key == "condition" else name
            svg.append(_text(24, y+20, text if len(text) < 26 else text[:21]+"…", 13))
            for i, c in enumerate(columns):
                p = c["groups_pp"][key][name]
                bg = "#d3f1e4" if p > 0 else "#fce4d7" if p < 0 else "#f0f3f5"
                svg.extend([_rect(246+125*i, y, 118, 26, bg),
                            _text(305+125*i, y+18, f"{p:+.2f}" if p else "0", 14, "middle")])
            y += 29
        y += 6
    _svg(path, 650, y+15, svg)


def _series(path, reports, errors=False):
    """绘制各模型版本端到端正确行数条形图（accuracy.svg）或五类主错因堆叠分解图（errors.svg）。"""
    colors = ["#336c99", "#25806f", "#df9943", "#ac5356", "#7453a2"]
    top = "主错因分布 · 每行只计最先命中的原因" if errors else "端到端表现 · 同批测试图正确行数"
    svg = [_text(24, 34, top, 21)]
    if errors:
        for i, label in enumerate(ERRORS):
            svg.extend([_rect(24+i*146, 60, 16, 12, colors[i]), _text(48+i*146, 72, label)])
    else:
        svg.append(_text(24, 72, "每行须定位正确且含量、单位、百分比均正确。漏检计入分母。"))
    y = 100
    for version, row in reports.items():
        m = row["metrics"]
        svg.append(_text(24, y+16, version, 13))
        x = 185
        if errors:
            bars = [(m["primary"][k], colors[j]) for j, k in enumerate(ERRORS)]
            value = f'{m["total"]-m["correct"]} 行'
        else:
            bars = [(m["correct"], "#25806f" if "feedback" in version else
                     "#336c99" if "random" in version else "#536471")]
            value = m["end_to_end"]["display"]
        svg.append(_rect(185, y, 420, 22, "#f3f5f7"))
        for n, color in bars:
            w = n*420/m["total"]
            if n:
                svg.append(_rect(x, y, w, 22, color))
                if w > 24:
                    svg.append(_text(x+w/2, y+16, n, 12, "middle", "white"))
            x += w
        svg.append(_text(620, y+16, value, 13))
        y += 36
    _svg(path, 800, y+10, svg)


def _tradeoff_chart(path, reports):
    """精度—时延—体积权衡散点气泡图（横轴 P95 时延 ms，纵轴端到端准确率 %，气泡面积对应模型体积 MB）。"""
    pts = []
    for ver, rep in reports.items():
        pct = float(rep["metrics"]["end_to_end"]["percent"] or 0.0)
        ms = float(rep["p95_ms"])
        mb = float(rep["size_mb"])
        color = ("#d97706" if "__" in ver else
                 "#25806f" if "feedback" in ver else
                 "#336c99" if "random" in ver else "#536471")
        pts.append((ver, ms, pct, mb, color))

    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    mbs = [p[3] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_pad = max((x_max - x_min) * 0.18, max(x_max * 0.08, 1.0))
    y_pad = max((y_max - y_min) * 0.18, 4.0)
    lo_x, hi_x = max(0.0, x_min - x_pad), x_max + x_pad
    lo_y, hi_y = max(0.0, y_min - y_pad), min(100.0, y_max + y_pad)
    if hi_y - lo_y < 5.0:
        lo_y, hi_y = max(0.0, lo_y - 2.5), min(100.0, hi_y + 2.5)
    mb_max = max(max(mbs), 1.0)

    L, T, W, H = 76, 112, 660, 290
    svg = [
        _text(24, 34, "精度—时延—体积权衡 · 同设备单图推理", 21),
        _text(24, 58, "横轴为单图 P95 时延 (ms，越左越快)，纵轴为端到端正确率 (%，越高越准)，圆点大小对应权重体积 (MB)。", 13, color="#4a6070"),
    ]
    legends = (("#536471", "R0 基线"), ("#25806f", "反馈选样分支"), ("#336c99", "随机补样分支"), ("#d97706", "ONNX 轻量化"))
    for idx, (col, name) in enumerate(legends):
        svg.extend([_circle(34 + idx * 165, 82, 6, col, "0.9"), _text(46 + idx * 165, 87, name, 13)])

    for step in range(5):
        frac = step / 4
        gy = T + H - frac * H
        yv = lo_y + frac * (hi_y - lo_y)
        svg.extend([_line(L, gy, L + W, gy, "#e6ecef", dashed=step not in (0, 4)),
                    _text(L - 10, gy + 4, f"{yv:.1f}%", 12, "end", "#526878")])
        gx = L + frac * W
        xv = lo_x + frac * (hi_x - lo_x)
        svg.extend([_line(gx, T, gx, T + H, "#eef2f5", dashed=step not in (0, 4)),
                    _text(gx, T + H + 20, f"{xv:.1f} ms", 12, "middle", "#526878")])

    svg.append(_text(L + W / 2, T + H + 46, "单图 P95 推理时延 (ms)", 13, "middle"))
    for idx, (ver, ms, pct, mb, col) in enumerate(pts):
        cx = L + (ms - lo_x) / max(hi_x - lo_x, 1e-6) * W
        cy = T + H - (pct - lo_y) / max(hi_y - lo_y, 1e-6) * H
        r = 7.0 + 9.0 * (mb / mb_max) ** 0.5
        dy = -r - 6 if idx % 2 == 0 else r + 15
        svg.extend([
            _circle(cx, cy, r, col),
            _text(cx, cy + dy, f"{ver} ({pct:.1f}%, {ms:.1f}ms, {mb:.1f}MB)", 11, "middle", col),
        ])
    _svg(path, 780, T + H + 64, svg)


def source_audit_rows(root: Path):
    """区分图像物理来源（公开 OFF vs 自拍实拍）与闭环入训通道（冷启动 / 报错与规则回流 / 随机补样）。"""
    rows = []
    snaps = root / "data_assets/snapshots"
    order = ("R0", "R1_feedback", "R1_random", "R2_feedback", "R2_random", "R3_feedback", "R3_random")
    if snaps.is_dir():
        for ver in order:
            mf = snaps / ver / "manifest.json"
            if not mf.is_file():
                continue
            data = json.loads(mf.read_text(encoding="utf-8"))
            imgs = data.get("images", [])
            src = Counter(r.get("source", "unknown") for r in imgs)
            rsn = Counter(r.get("reason", "unknown") for r in imgs)
            err = Counter(r.get("main_error", "未判定") for r in imgs)
            reflow = sum(rsn[k] for k in ("user_report", "nrv_conflict", "missing", "low_confidence"))
            n = len(imgs) or 1
            rows.append({
                "version": ver,
                "role": "train_snapshot",
                "total_images": len(imgs),
                "total_rows": data.get("row_count", len(imgs) * 3),
                "public_off_images": src["public"],
                "self_shot_images": src["self"],
                "cold_start_images": rsn["cold_start"],
                "feedback_reflow_images": reflow,
                "feedback_reflow_pct": f"{100 * reflow / n:.1f}%",
                "random_draw_images": rsn["random"],
                "user_report": rsn["user_report"],
                "nrv_conflict": rsn["nrv_conflict"],
                "missing_row": rsn["missing"],
                "low_confidence": rsn["low_confidence"],
                **{f"err_{k}": err[k] for k in (*ERRORS, "无错误")},
            })
    parts_dir = root / "data_assets/partitions"
    for split, role in (("val_fixed", "fixed_validation"), ("locked_test", "locked_evaluation")):
        pf = parts_dir / f"{split}.json"
        if not pf.is_file():
            continue
        imgs = json.loads(pf.read_text(encoding="utf-8"))
        src = Counter(r.get("source", "unknown") for r in imgs)
        rows.append({
            "version": split,
            "role": role,
            "total_images": len(imgs),
            "total_rows": len(imgs) * 3,
            "public_off_images": src["public"],
            "self_shot_images": src["self"],
            "cold_start_images": 0,
            "feedback_reflow_images": 0,
            "feedback_reflow_pct": "0.0%",
            "random_draw_images": 0,
            "user_report": 0,
            "nrv_conflict": 0,
            "missing_row": 0,
            "low_confidence": 0,
            **{f"err_{k}": 0 for k in (*ERRORS, "无错误")},
        })
    return rows


def product_sensitivity(reports, comparisons):
    """同轮配对，以一整款商品为单位，逐款去掉后重算差值。"""
    rows = []
    for pair in comparisons:
        if pair["kind"] != "paired":
            continue
        v, ref = pair["version"], pair["reference"]
        a, b = (reports[key]["metrics"]["groups"]["product_id"] for key in (v, ref))
        if not a or a.keys() != b.keys():
            raise ValueError("配对商品清单不一致或为空")
        counts = []
        for name in sorted(a):
            n = a[name]["denominator"]
            if n <= 0 or n != b[name]["denominator"]:
                raise ValueError("配对商品行数不一致或为空")
            counts.append((a[name]["numerator"] - b[name]["numerator"], n))
        total = sum(n for _, n in counts)
        delta = sum(d for d, _ in counts)
        reduced = [100 * (delta - d) / (total - n) for d, n in counts if n < total]
        rows.append(dict(version=v, reference=ref, products=len(counts),
                         wins=sum(d > 0 for d, _ in counts), ties=sum(d == 0 for d, _ in counts),
                         losses=sum(d < 0 for d, _ in counts), delta_rows=delta,
                         total_rows=total, delta_pp=100 * delta / total,
                         omit_one_min_pp=min(reduced, default=None),
                         omit_one_max_pp=max(reduced, default=None)))
    return rows


def export_tables(target, reports, ledger, root: Path | None = None):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    scores, groups, changes = [], [], []
    increment = ledger.get("increment", 8)
    for version, report in reports.items():
        m = report["metrics"]
        base_ver = version.split("__")[0]
        scores.append({"version": version, "train_images": 24 + int(base_ver[1]) * increment,
                       "end_to_end": m["end_to_end"]["display"],
                       "recognition": m["recognition"]["display"], "mAP@0.5": m["map_50"],
                       "missed": m["missed"], "fp_including_duplicates": m["false_positives"],
                       "duplicates": m["duplicates"],
                       **{f"AP_{k}": v for k, v in m["ap_50"].items()},
                       **{f"{metric}_{k}": counts["display"] for k, result in m["detection"].items()
                          for metric, counts in result.items()},
                       **{k: report[k] for k in ("p95_ms", "median_ms", "size_mb")}, **m["primary"],
                       **{f"nrv_{k}": v for k, v in m["ablation"].items()}})
        for axis, bins in m["groups"].items():
            for name, value in bins.items():
                groups.append({"version": version, "axis": axis, "name": name, **value})
    for row in ledger["paired"]:
        for axis, bins in row["groups_pp"].items():
            for name, d in bins.items():
                changes.append({"version": row["version"], "reference": row["reference"],
                                "kind": row["kind"], "overall_pp": row["delta_pp"],
                                "overall_rows": row["delta_rows"], "axis": axis,
                                "name": name, "group_pp": d})
    _csv(target / "metrics.csv", scores)
    _csv(target / "groups.csv", groups)
    _csv(target / "comparisons.csv", changes)
    _csv(target / "product_sensitivity.csv", product_sensitivity(reports, ledger["paired"]))
    _csv(target / "lightweight.csv", ledger["lightweight"])
    _paired_chart(target / "paired.svg", ledger["paired"], increment)
    _series(target / "errors.svg", reports, errors=True)
    _series(target / "accuracy.svg", reports)
    _tradeoff_chart(target / "tradeoff.svg", reports)
    inferred_root = root or (target.parents[1] if len(target.parents) >= 2 else None)
    if inferred_root is not None:
        audit = source_audit_rows(Path(inferred_root))
        if audit:
            _csv(target / "source_audit.csv", audit)


def main():
    p = argparse.ArgumentParser(description="从实验目录补充生成精度—时延权衡图与各轮样本来源构成审计表")
    p.add_argument("--root", type=Path, required=True, help="实验工作树根目录（例如 ../nl-app）")
    p.add_argument("--out", type=Path, help="输出目录（默认写入 <root>/results/final）")
    args = p.parse_args()
    root = args.root.resolve()
    out = (args.out or (root / "results/final")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = source_audit_rows(root)
    if audit:
        _csv(out / "source_audit.csv", audit)
    final_dir = root / "results/final"
    if not (final_dir / "ledger.json").is_file():
        final_dir = root / "reports/final"
    ledger_file = final_dir / "ledger.json"
    if ledger_file.is_file():
        ledger = json.loads(ledger_file.read_text(encoding="utf-8"))
        reports = {
            ver: json.loads((final_dir / f"{ver}.json").read_text(encoding="utf-8"))
            for ver in ledger["reports"]
        }
        export_tables(out, reports, ledger, root=root)
    print(f"已输出补充图表与来源审计至 {out}")


if __name__ == "__main__":
    main()
