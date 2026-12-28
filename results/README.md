# NutriLoop 实验结果总索引（`results/`）

本目录集中归档 **NutriLoop 数据闭环模型进化系统** 的全部实验产物，与源代码目录（[`code/`](../code/)）彻底分离。底层数据资产快照清单与模型冻结契约保留在顶层 [`data_assets/`](../data_assets/) 和 [`registry/`](../registry/)，以完整维持 `final-r1-r3-20261225` 的 `.sha256` 校验与三元组可复现链路。

> **大体积二进制权重说明**：全部 9 套模型权重文件（`.pt` / `.pdparams` / `.onnx`，合计 284 MB）及原始图片包受体积限制未直接提交至 Git，已按 SHA-256 校验清单完整归档于 GitHub Release：
> - 终局全量模型与评测归档：[`final-r1-r3-20261225`](https://github.com/SuHonghao/NutriLoop/releases/tag/final-r1-r3-20261225)
> - 初始基线与数据原包：[`handoff-r1-20261224`](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)

---

## 一、目录结构导航

| 子目录 | 内容说明 | 对应大作业考核点 |
|---|---|---|
| [`v2_scale/`](v2_scale/) | **V2 两阶段高精度扩容版（`locked_test` `95.14%`、`val_fixed` `100.00%`）**：全量 OFF 扫库提纯 + 真背景合成增广、三阶段 T4 精训报告、CSV 报表、3 张 PNG/SVG 对比图与权重 SHA-256 清单 | 高精度工程冲刺（95%+ 实拍端到端目标突破） |
| [`v2_upgrade/`](v2_upgrade/) | **V2.5 CloudStudio NVIDIA L40 升级实测**：Lab 4 `R3_feedback` ONNX FP32/FP16 压缩与加速（`-49.32%` 体积 / `2.19×–2.25×` 加速）、本地 `Qwen2.5-VL-7B` 难例救场（V2 读数 `95.14% → 99.31%` / 严格含框 `95.83%`）与 Lab 5 4-Agent + 68 条知识库 RAG 实测报告 | Lab 4 模型轻量化加速、VLM 难例级联兜底、Lab 5 4-Agent + RAG 落地 |
| [`final/`](final/) | **48 张实拍锁定测试集（144 行）R0–R3 等预算对照终局统一评测**：9 套模型逐图预测 JSON 及 `.sha256`、`ledger.json`、合并去重后的 6 张 CSV 报表与 4 张可编辑 SVG 矢量图 | 考核点 3、4、5（进化账本、对照归因、来源审计、精度-时延权衡） |
| [`onnx/`](onnx/) | 稳定版 `R0` 导出 ONNX FP32 / FP16 的同机基准测试报告 | 考核点 5（模型轻量化定量对比） |
| [`reproduction/`](reproduction/) | `R2_feedback` 与 `R3_feedback` 历史三元组重放（`replay_eval`）一致性复核报告及 `.sha256` | 大作业要求（4）（历史模型可复现与重放评估） |
| [`models_logs/`](models_logs/) | 7 组原生模型（`R0`、`R1–R3` 双分支）的训练超参快照 `training.json`、宿主环境指纹 `environment.json` 与 600 步损失明细 `loss.jsonl`（归档自冻结工作树 `artifacts/models/`） | 考核点 1、4（三元组配置与训练过程审计） |
| [`checks/`](checks/) | 各关键节点核验回执（数据冻结、单步联调、试训、R0 验证与回流、R1–R3 训练、ONNX、终局评测、Release 资产校验）及训练损失曲线 SVG | 全流程工程验收证据 |
| [`reviews/`](reviews/) | `R1`、`R2`、`R3` 与 `locked_test` 的 Label Studio 人工精标脱敏导出（`review.json`、`review-decisions.json` 及 `.sha256`） | 考核点 2、3（预标注纠错与人工签收留痕） |
| [`cloud/`](cloud/) | CloudStudio NVIDIA Tesla T4 GPU 环境与 CUDA/ONNX 预检查回执 | 训练环境复现凭证 |

---

## 二、终局核心指标速查（`locked_test`：48 图 / 144 行）

所有 9 套模型在同一台 CloudStudio Tesla T4 实例与固定阈值（`det=0.05, rec=0.90`）下一次性统一评测，详细分析见 [`docs/results_r1_r3.md`](../docs/results_r1_r3.md)。

| 模型版本 | 训练图数 | 端到端正确率 | 检测 mAP@0.5 | 真值框 OCR | 漏框数 | P95 时延 | 权重体积 | NRV% 额外真错捕获 |
|---|---:|---|---:|---|---:|---:|---:|---|
| `R0`（冷启动基线） | 24 | 16.67% (24/144) | 0.140 | 65.97% (95/144) | 95 | 153.8 ms | 37.61 MB | +1 行（误报 0） |
| `R1_feedback` | 44 | 25.00% (36/144) | 0.186 | 68.75% (99/144) | 71 | 198.8 ms | 37.61 MB | +2 行（误报 0） |
| `R1_random` | 44 | 47.22% (68/144) | 0.454 | 68.06% (98/144) | 42 | 207.5 ms | 37.61 MB | +3 行（误报 0） |
| `R2_feedback` | 64 | 29.86% (43/144) | 0.254 | **74.31% (107/144)** | 56 | 195.0 ms | 37.61 MB | +1 行（误报 0） |
| `R2_random` | 64 | **54.86% (79/144)** | 0.531 | **74.31% (107/144)** | 20 | 270.6 ms | 37.61 MB | +3 行（误报 0） |
| **`R3_feedback`** | **84** | **52.08% (75/144)** | **0.590** | 72.92% (105/144) | **16** | 260.3 ms | 37.61 MB | **+5 行（误报 0）** |
| `R3_random` | 84 | 33.33% (48/144) | 0.309 | 70.14% (101/144) | 67 | 175.0 ms | 37.61 MB | +3 行（误报 0） |
| `R0__fp32`（ONNX） | 24 | 16.67% (24/144) | 0.140 | 65.97% (95/144) | 95 | **69.4 ms** | 37.72 MB | +1 行（误报 0） |
| `R0__fp16`（ONNX） | 24 | 16.67% (24/144) | 0.140 | 66.67% (96/144) | 95 | **76.5 ms** | **19.06 MB** | +1 行（误报 0） |
| **`V2_scale`（两阶段扩容终局版）** | **333真+2000合** | **`95.14%` (137/144)** | **`0.953`** | **81.94% (118/144)** | **`0`** | 202.0 ms（中位） | 138.1 MB（三段） | **漏框/单位/百分比全清零** |
| `R3_feedback__fp32`（L40 ONNX） | 84 | 52.08% (75/144) | 0.590 | 72.92% (105/144) | 16（未命中 43） | **48.3 ms**（中位 36.1 ms, **2.25×**） | 35.98 MB | 零精度损失（`Δ = 0.00 pp`） |
| **`R3_feedback__fp16`**（L40 ONNX） | 84 | **54.17% (78/144)** | **0.605** | 72.92% (105/144) | **15**（未命中 41） | **49.8 ms**（中位 37.2 ms, **2.19×**） | **18.17 MB (-49.3%)** | 较原生 `+2.08 pp`、单位错归零 |
| **`V2 + Qwen2.5-VL-7B`**（L40 难例级联） | 仅触发 5/48 图 (10.4%) | **读数 `99.31%` (143/144)** / 含框 **`95.83%` (138/144)** | 0.953 | — | 0 | 常规图 0 额外延迟 | 本地 7B (`bf16`) | 7 失败行救回 6 行，1 例幻觉被国标 0 漏拦截 |

---

## 三、关键报表与矢量图表清单（可直接插入课程报告）

### 报表文件（[`final/`](final/)）
- [`final/metrics.csv`](final/metrics.csv)：9 套模型全部检测、识别、端到端、时延、体积、主错因与 NRV% 消融总表
- [`final/comparisons.csv`](final/comparisons.csv)：同轮 `feedback - random` 配对差值与相邻轮次增量明细（按拍摄条件与商品分组）
- [`final/groups.csv`](final/groups.csv)：按 4 种拍摄条件（清晰 / 反光 / 斜拍 / 弱光）与 12 款实拍商品的分项正确率
- [`final/product_sensitivity.csv`](final/product_sensitivity.csv)：Leave-One-Product-Out 逐商品敏感性检验（R3 9 胜 3 负，优势区间 `+15.91 pp ~ +21.97 pp`）
- [`final/lightweight.csv`](final/lightweight.csv)：`R0` 原生 vs `R0__fp32` / `R0__fp16` 体积、时延与精度零损失对比
- [`final/source_audit.csv`](final/source_audit.csv)：物理图片来源（公开 OFF 150 张 + 实拍 48 张）与各轮闭环入训通道构成审计

### 矢量图表（可直接无损插入 Word / 论文）
- [`final/accuracy.svg`](final/accuracy.svg)：9 套模型端到端正确行数对比图
- [`final/errors.svg`](final/errors.svg)：各版本主错因分解堆叠图（漏框 / 框错行 / 数字错 / 单位错 / 百分比错）
- [`final/paired.svg`](final/paired.svg)：R1–R3 同轮反馈减随机按拍摄条件与商品编号热力矩阵图
- [`final/tradeoff.svg`](final/tradeoff.svg)：精度—时延—模型体积三维权衡气泡图
- [`checks/r0_loss_20261224.svg`](checks/r0_loss_20261224.svg)：正式 `R0` 双模型 300 步损失曲线
- [`checks/r1_r3_loss_20261225.svg`](checks/r1_r3_loss_20261225.svg)：`R1–R3` 双分支（反馈 vs 随机）全量训练损失曲线

### 历史重放验证（[`reproduction/`](reproduction/)）
- `R2_feedback_replay_eval_6091999c543a461f949c639bf20d9b01.json`：`records_identical=True`, `metrics_identical=True`, `delta_correct=0`
- `R3_feedback_replay_eval_4a631f654d9f4ecfb8f47e51e3a8584e.json`：`records_identical=True`, `metrics_identical=True`, `delta_correct=0`
