# NutriLoop V2 高精度扩容与两阶段架构实验报告（`results/v2_scale/`）

本目录归档 **NutriLoop V2 两阶段高精度版** 的完整训练与终局评测结果（独立于已冻结的 `R0–R3` 闭环对照资产 `data_assets/`、`registry/` 与 `results/final/`，原实验零改动）。所有指标均在与 `R0–R3` **完全一致的 48 张实拍锁定测试集（144 行）与 `core/metrics.py` 严格评测口径** 下于 CloudStudio NVIDIA Tesla T4 实测产出，严格零数据泄漏。

---

## 一、核心成果对比（`locked_test` 48 张实拍图 / 144 行）

| 指标 | `R0`（冷启动，24 图） | `R3_feedback`（旧闭环最佳，84 图） | **V2 两阶段扩容版** | 较 `R3_feedback` 提升 |
|---|---:|---:|---:|---:|
| **`val_fixed` 端到端（18 行）** | 66.67% (12/18) | 72.22% (13/18 零样本) | **`100.00%` (18/18)** | **+27.78 pp** |
| **`locked_test` 端到端（144 行）** | 16.67% (24/144) | 52.08% (75/144) | **`95.14%` (137/144)** | **+43.06 pp** |
| **`locked_test` 检测 `mAP@0.50`** | 0.140 | 0.590 | **`0.9526`** | **+0.3626** |
| 清晰场景 (`clear`, 36 行) | 11.11% (4/36) | 66.67% (24/36) | **`97.22%` (35/36)** | **+30.55 pp** |
| 反光场景 (`glare`, 36 行) | 25.00% (9/36) | 58.33% (21/36) | **`97.22%` (35/36)** | **+38.89 pp** |
| 弱光场景 (`low_light`, 36 行) | 13.89% (5/36) | 44.44% (16/36) | **`97.22%` (35/36)** | **+52.78 pp** |
| 斜拍场景 (`tilt`, 36 行) | 16.67% (6/36) | 38.89% (14/36) | **`88.89%` (32/36)** | **+50.00 pp** |
| 错因分布（漏框 / 框错行 / 数字 / 单位 / 百分比） | 95 / 21 / 1 / 1 / 2 | 16 / 27 / 20 / 1 / 5 | **`0` / `6` / `1` / `0` / `0`** | 漏框/单位/百分比全清零 |
| 单图推理中位时延（Tesla T4） | 60.7 ms | 171.7 ms | **`202.0 ms`** | 保持实时可用 |

- **12 款未见过实拍商品中，8 款达到全场景 `100.00% (12/12)`**（`P39, P41, P42, P45, P46, P47, P48, P50`），另有 `P43 / P49` 达 `91.67% (11/12)`、`P44` 达 `83.33% (10/12)`、`P40` 达 `75.00% (9/12)`。

---

## 二、数据扩容与架构升级要点

1. **Open Food Facts 全量中文扫库与 NRV 零冲突提纯**（[`code/v2/collect_off_scale.py`](../../code/v2/collect_off_scale.py)、[`code/v2/autolabel_nrv.py`](../../code/v2/autolabel_nrv.py)）：
   - 通过 Search-a-licious 高速检索接口扫描全部 `countries:"en:china"`、`lang:"zh"`、`languages:"en:chinese"` 共 5,900+ 条目，硬性剔除 12 款 `locked_test` 与 6 款 `val_fixed` 条码防泄漏，下载 1,931 张中文候选原图；
   - 经 GB 28050 数学公式零冲突自检（`|印制 NRV% - 计算 NRV%| <= 1`）严格提纯出 **302 张**高纯真图，并融合 `R1–R3` 人工精标难例 **31 张**，构成 **333 张纯国标真图**（训练集中做 3× 均衡加权，验证集绝不重复）。
2. **真背景强仿真实拍难例合成**（[`code/v2/synth_hard_labels.py`](../../code/v2/synth_hard_labels.py)）：
   - 以已下载的真实食品包装照片为底纹，结合多种中文字体、配料表与条码干扰、反光高光斑、暗光欠曝与 ISO 噪点、大倾角透视畸变，生成 **2,000 张（6,000 行）** 100% 精准标注的难例训练图。
3. **三阶段协同训练与几何/物理闭环推理**（[`code/v2/train_v2.py`](../../code/v2/train_v2.py)、[`code/v2/infer_v2.py`](../../code/v2/infer_v2.py)）：
   - **Stage 1（`YOLOv8s` 640px 整表定位）**：验证集 `mAP@0.50 = 99.4%`、`mAP@0.50:0.95 = 91.0%`；
   - **Stage 2（`YOLOv8m` 960px 表内三行检测，50 epochs）**：验证集 **Precision `100.0%` / Recall `100.0%` / `mAP@0.50 = 99.5%` / `mAP@0.50:0.95 = 91.2%`**；
   - **Stage 3（`PP-OCRv4` SVTR+CTC 单行精调，25 epochs，8,274 行/轮）**：验证集整行严格完全匹配 **`97.50%` (547/561)**；
   - **推理几何与国标闭环**：`0°` 正视优先 + 表行距 `H_pitch` 紧框防串行 + 精细小步倾角兜底与可逆单应反投影 + CLAHE/Gamma/锐化 TTA + GB 28050 NRV% 一致性仲裁。

---

## 三、权重清单与摘要（保存于 CloudStudio `/workspace/v2_work/out/weights/`）

| 权重文件 | 体积 | SHA-256 |
|---|---:|---|
| `stage1_table.pt` | 64.1 MB (67,242,198 B) | `3f2bdbb33834db344b866f7f4e6b25c56670c419d4ec07d1f48e4495fb7d40c4` |
| `stage2_rows.pt` | 49.7 MB (52,099,595 B) | `65ddcc09c8c9f0de89602821e15b2b14aea1fc3408f3ca7026a81e21f7bbfd90` |
| `stage3_rec.pdparams` | 24.2 MB (25,415,430 B) | `910ba07562ee281390227e8c1ce97a3891fb781e6a0e403c9fbbb95cbb7948d7` |

## 四、目录文件清单

- [`v2_final_report.json`](v2_final_report.json)：完整机器可读评测明细（含 `val_fixed` / `locked_test` 逐图逐行记录、消融结果、三阶段验证指标与权重 SHA-256）；
- [`v2_metrics.csv`](v2_metrics.csv)：`R0–R3` 与 `V2`（初版 / 0° 优先 / 终局版）全周期对比与推理消融汇总表；
- [`v2_groups.csv`](v2_groups.csv)：四大实拍场景（清晰 / 反光 / 弱光 / 斜拍）与 12 款未见商品逐组对比表；
- [`v2_weights_sha256.csv`](v2_weights_sha256.csv)：V2 三套核心训练权重体积与 SHA-256 指纹表；
- [`fig_v2_evolution.png`](fig_v2_evolution.png) / [`.svg`](fig_v2_evolution.svg)：全周期准确率演进图（`16.67% → 52.08% → 95.14%`）；
- [`fig_v2_conditions_products.png`](fig_v2_conditions_products.png) / [`.svg`](fig_v2_conditions_products.svg)：四大实拍场景与 12 款未见商品突破对比图；
- [`fig_v2_errors.png`](fig_v2_errors.png) / [`.svg`](fig_v2_errors.svg)：五大类错因清零演进图；
- **[GitHub Release `v2.0-dataset`](https://github.com/SuHonghao/NutriLoop/releases/tag/v2.0-dataset)**：完整 V2 三阶段训练集（`dataset_v2_compact.tar`，493 MB）、实拍锁定测试集（`NL-locked_test.zip`，57 MB）、公开验证集（`val_fixed_imgs.tar.gz`，11 MB）与扫库提纯清单下载归档。
