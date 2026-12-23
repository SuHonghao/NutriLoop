"""将终局实测结果转成电子表格可读文件和可编辑 SVG。无需联网、字体文件或绘图库。"""
from __future__ import annotations

from csv import DictWriter
from html import escape

from core.metrics import ERRORS


def _csv(path, rows):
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


def _paired_chart(path, rows, increment):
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


def export_tables(target, reports, ledger):
    scores, groups, changes = [], [], []
    increment = ledger.get("increment", 8)
    for version, report in reports.items():
        m = report["metrics"]
        scores.append({"version": version, "train_images": 24 + int(version[1]) * increment,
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
