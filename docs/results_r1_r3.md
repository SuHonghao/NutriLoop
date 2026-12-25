# NutriLoop R1–R3 双分支对照实验、ONNX 轻量化与终局评测完整报告

**完成日期**：2026 年 12 月 25 日 · **正式训练代码提交**：`35597ee727a8d4f9c8b42d99889b2c9c5bce4f83` · **云端硬件**：CloudStudio NVIDIA Tesla T4（Python 3.10.22 / PyTorch 2.3.1+cu118 / PaddlePaddle-GPU 2.6.2 / ONNXRuntime-GPU 1.18.0）

[返回首页](../README.md) · [项目进度](status.md) · [续跑手册](continue.md) · [终局账本 JSON](../reports/final/ledger.json) · [指标总表 CSV](../reports/final/metrics.csv) · [全量模型与交接包 Release](https://github.com/SuHonghao/NutriLoop/releases/tag/final-r1-r3-20261225)

---

## 1. 实验闭环总览

在已冻结的 **198 张图片（162 款商品）** 四区隔离框架下，本项目完成了从冷启动基线 `R0`（24 图 / 72 行）出发的 **R1、R2、R3 三轮等预算双分支（`feedback` 主动反馈回流 vs `random` 配对随机抽样）对照训练**、**稳定版 ONNX（FP32 / FP16）轻量化导出与测速**、**48 张 / 144 行独立实拍测试集（`locked_test`）真值封存与 9 版本一次性统一终局评测**，以及 **`R2_feedback` 与 `R3_feedback` 历史重放（`replay_eval`）一致性复核**。

| 轮次 / 阶段 | 候选池与配对 | 反馈选样 / 随机选样 / 交集 → 去重精标并集 | 单支累计训练规模 | 固定验证集 `val_fixed`（18 行）端到端 | 线上部署状态 |
|---|---|---|---|---|---|
| **R0 基线** | 冷启动公开图 24 张 | 24 张人工逐行核准 | 24 图 / 72 行 | **12/18 (66.67%)** · P95 221.9 ms | `R0`（初始准入上线） |
| **R1 对照** | 40 张（20 对同基准） | 20 / 20 / 重合 13 → **并集 27 张（81 行）** | 44 图 / 132 行 | `R1_feedback`: 12/18 · `R1_random`: 13/18 | 保持 `R0`（跨容器环境差异 + 正确行数持平） |
| **R2 对照** | 40 张（20 对同基准） | 20 / 20 / 重合 10 → **并集 30 张（90 行）** | 64 图 / 192 行 | `R2_feedback`: 14/18 · `R2_random`: 17/18 | 保持 `R0`（门禁严格校验宿主环境一致性，不篡改环境字段） |
| **R3 对照** | 40 张（20 对同基准） | 20 / 20 / 重合 8 → **并集 32 张（96 行）** | 84 图 / 252 行 | **`R3_feedback`: 17/18 (94.44%)** · `R3_random`: 13/18 | 保持 `R0`（同上，全部 9 套版本留待同一实例终局评测） |
| **ONNX 轻量化** | 稳定版 `R0` 导出 | `R0__fp32` 与 `R0__fp16` 双精度转换 | 同 `R0`（零重训） | 均为 **12/18**（零精度损失，P95 降至 144.9 / 129.1 ms） | 无显卡环境自动无损回退 `R0__fp32` |
| **终局评测** | `locked_test` 实拍 | 12 款商品 × 4 种拍摄条件 = **48 图（144 行）** | 0（严格隔离） | 9 套封存版本一次性统一开封评测 + 2 套历史重放 | `records_identical=True`, `metrics_identical=True` |

---

## 2. 锁定实拍测试集（`locked_test`：48 图 / 144 行）终局统一评测

所有 9 套模型在同一台 CloudStudio Tesla T4 实例、同一软件环境及固定阈值（`det=0.05`, `rec=0.90`）下一次性评测（详见 [`reports/final/metrics.csv`](../reports/final/metrics.csv) 与 [`docs/checks/final_eval_20261225.json`](checks/final_eval_20261225.json)）：

| 模型版本 | 训练图数 | 整图端到端正确率 | 检测 mAP@0.5 | 真值框裁行 OCR | 主错因（漏框 / 框错行 / 数字错 / 单位错 / 百分比错） | 误检框（含重复） | 单图 Median / P95 时延 | 权重体积 | NRV% 规则额外真错捕获 |
|---|---:|---|---:|---|---|---:|---|---:|---|
| **`R0`** | 24 | 16.67% (24/144) | 0.140 | 65.97% (95/144) | 95 / 21 / 1 / 1 / 2 | 38 (2) | 60.7 / 153.8 ms | 37.61 MB | +1 行（误报 +0） |
| **`R1_feedback`** | 44 | 25.00% (36/144) | 0.186 | 68.75% (99/144) | 71 / 30 / 4 / 1 / 2 | 56 (3) | 94.9 / 198.8 ms | 37.61 MB | +2 行（误报 +0） |
| **`R1_random`** | 44 | 47.22% (68/144) | 0.454 | 68.06% (98/144) | 42 / 24 / 7 / 2 / 1 | 54 (9) | 118.5 / 207.5 ms | 37.61 MB | +3 行（误报 +0） |
| **`R2_feedback`** | 64 | 29.86% (43/144) | 0.254 | **74.31% (107/144)** | 56 / 35 / 5 / 1 / 4 | 52 (0) | 90.6 / 195.0 ms | 37.61 MB | +1 行（误报 +0） |
| **`R2_random`** | 64 | **54.86% (79/144)** | 0.531 | **74.31% (107/144)** | 20 / 25 / 12 / 1 / 7 | 119 (6) | 175.9 / 270.6 ms | 37.61 MB | +3 行（误报 +0） |
| **`R3_feedback`** | 84 | **52.08% (75/144)** | **0.590** | 72.92% (105/144) | **16** / 27 / 20 / 1 / 5 | 115 (5) | 171.7 / 260.3 ms | 37.61 MB | **+5 行（误报 +0）** |
| **`R3_random`** | 84 | 33.33% (48/144) | 0.309 | 70.14% (101/144) | 67 / 22 / 3 / 0 / 4 | 52 (2) | 87.4 / 175.0 ms | 37.61 MB | +3 行（误报 +0） |
| **`R0__fp32`** | 24 | 16.67% (24/144) | 0.140 | 65.97% (95/144) | 95 / 21 / 1 / 1 / 2 | 38 (2) | **33.1 / 69.4 ms** | 37.72 MB | +1 行（误报 +0） |
| **`R0__fp16`** | 24 | 16.67% (24/144) | 0.140 | 66.67% (96/144) | 95 / 21 / 1 / 1 / 2 | 38 (2) | **36.3 / 76.5 ms** | **19.06 MB** | +1 行（误报 +0） |

### 核心图表

![精度—时延—体积权衡图](../reports/final_supplement/tradeoff.svg)

![各版本端到端准确率对比](../reports/final/accuracy.svg)

![同轮反馈减随机与轮次增量对比](../reports/final/paired.svg)

![各版本主错因分解](../reports/final/errors.svg)

![R1-R3 双分支训练损失曲线](checks/r1_r3_loss_20261225.svg)

---

## 3. 配对差异、拍摄条件与商品敏感性分析

详见 [`reports/final/comparisons.csv`](../reports/final/comparisons.csv)、[`reports/final/groups.csv`](../reports/final/groups.csv) 与 [`reports/final/product_sensitivity.csv`](../reports/final/product_sensitivity.csv)：

1. **三轮双分支演化规律（如实报告）**：
   - **反馈分支单调稳步爬升**：端到端正确率从 `R0` 的 `16.67% (24/144)` 连续提升至 `R1_feedback` `25.00% (+8.33 pp)`、`R2_feedback` `29.86% (+4.86 pp)`、`R3_feedback` **`52.08% (+22.22 pp，累计较 R0 +35.42 pp / +51 行)`**；检测 `mAP@0.5` 从 `0.140 → 0.186 → 0.254 → 0.590`（全场最高），主错因中的「漏框」从 `95` 行大幅压降至全场最低的 **`16` 行**。
   - **前两轮随机占优与第三轮反馈反超**：由于每轮均从官方预训练权重重新固定更新 300 步，前两轮（44 / 64 图）中反馈分支集中纳入大量难例与复杂版式，300 步内检测框收敛慢于包含更多常规版式的随机分支（R1 反馈减随机 `-22.22 pp / -32 行`，R2 `-25.00 pp / -36 行`）；但到 84 图规模（R3）时，随机分支在固定 300 步下出现明显波动回落（`R3_random` 降至 `33.33%`，较 `R2_random` `-21.53 pp`），而反馈分支累积的高价值错例显著改善了能量（AP `0.816`）、蛋白质（AP `0.564`）与钠行定位，**在 R3 实现对随机分支 `+18.75 pp（+27 行）` 的全面反超**。
2. **四种实拍条件分解（R3 反馈 vs R3 随机，每类 36 行）**：
   - 清晰（`clear`）：`66.67% (24/36)` vs `44.44% (16/36)`（**`+22.22 pp`**）
   - 局部反光（`glare`）：`58.33% (21/36)` vs `36.11% (13/36)`（**`+22.22 pp`**）
   - 斜拍（`tilt`）：`38.89% (14/36)` vs `22.22% (8/36)`（**`+16.67 pp`**）
   - 弱光（`low_light`）：`44.44% (16/36)` vs `30.56% (11/36)`（**`+13.89 pp`**）
3. **逐商品敏感性（Leave-One-Product-Out，12 款实拍商品）**：
   - `R3_feedback` 对比 `R3_random` 在 12 款商品中取得 **9 胜 0 平 3 负**，剔除任一单款商品后的优势区间稳定在 **`+15.91 pp` 至 `+21.97 pp`** 之间，表明 R3 反馈优势并非由个别商品偶然拉动。
4. **NRV% 规则校验消融**：
   - 在全部 9 套模型上，开启 NRV% 一致性校验均实现了 **0 次额外误报（`extra_false = 0`）**，并在 `R3_feedback` 上额外捕获 **5 行** 高置信度数值/百分比静默识别错误。

---

## 4. 数据来源构成审计与标注工时记录

### 4.1 物理来源与闭环入训通道审计（[`reports/final_supplement/source_audit.csv`](../reports/final_supplement/source_audit.csv)）

| 数据集 / 快照 | 角色 | 总图数 / 总行数 | 公开 OFF 图 | 独立实拍图 | 冷启动图 | 反馈回流图（占比） | 随机补样图 | 用户报错触发 | 低置信度触发 |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `R0` | 训练快照 | 24 / 72 | 24 | 0 | 24 | 0 (0.0%) | 0 | 0 | 0 |
| `R1_feedback` | 训练快照 | 44 / 132 | 44 | 0 | 24 | 20 (45.5%) | 0 | 18 | 2 |
| `R1_random` | 训练快照 | 44 / 132 | 44 | 0 | 24 | 0 (0.0%) | 20 | 0 | 0 |
| `R2_feedback` | 训练快照 | 64 / 192 | 64 | 0 | 24 | 40 (62.5%) | 0 | 38 | 2 |
| `R2_random` | 训练快照 | 64 / 192 | 64 | 0 | 24 | 0 (0.0%) | 40 | 0 | 0 |
| `R3_feedback` | 训练快照 | 84 / 252 | 84 | 0 | 24 | 60 (71.4%) | 0 | 58 | 2 |
| `R3_random` | 训练快照 | 84 / 252 | 84 | 0 | 24 | 0 (0.0%) | 60 | 0 | 0 |
| `val_fixed` | 固定验证 | 6 / 18 | 6 | 0 | — | — | — | — | — |
| `locked_test` | 锁定测试 | 48 / 144 | 0 | 48 | — | — | — | — | — |

### 4.2 各轮选样重合与标注工时（[`data_assets/selections/R*_labor.json`](../data_assets/selections/)）

- **R1**：候选 40 张两遍筛查 `1458.72 s`（首遍 7 张含咨询记录，F201 表头 `100mL` 复算不影响入选）；反馈 20 张、随机 20 张、交集 13 张，去重精标并集 **27 张（81 行）**，平台签收总耗时 `531.65 s`（反馈支 `437.38 s`，随机支 `342.45 s`）。
- **R2**：候选 40 张两遍筛查后反馈 20 张、随机 20 张、交集 10 张，去重精标并集 **30 张（90 行）**，全部经本机 Label Studio 1.23.2 核验发布（操作代号 `shh`）。
- **R3**：候选 40 张两遍筛查后反馈 20 张、随机 20 张、交集 8 张，去重精标并集 **32 张（96 行）**，全部经本机 Label Studio 1.23.2 核验发布（操作代号 `shh`）。
- **`locked_test`**：12 款商品 × 4 条件共 **48 张（144 行）** 无预标独立制作真值并一次性封存（操作代号 `shh`，与 R2/R3 同人标注，按规程在此说明）。

---

## 5. ONNX 轻量化与历史重放（`replay_eval`）核验

### 5.1 稳定版 `R0` 原生 vs ONNX（[`reports/final/lightweight.csv`](../reports/final/lightweight.csv) & [`docs/checks/onnx_20261225.json`](checks/onnx_20261225.json)）

| 版本 | 端到端正确行数 (`locked_test`) | 固定验证集 (`val_fixed`) | 权重总体积 | `locked_test` 中位时延 | `locked_test` P95 时延 | 相对原生加速 / 压缩收益 |
|---|---|---|---|---:|---:|---|
| **`R0` (Native)** | 24/144 (基准) | 12/18 | 37.61 MB | 60.67 ms | 153.84 ms | 基准 |
| **`R0__fp32`** | 24/144 (`Δ = 0`) | 12/18 (`Δ = 0`) | 37.72 MB | **33.09 ms** | **69.41 ms** | **P95 降低 54.9%，零精度损失** |
| **`R0__fp16`** | 24/144 (`Δ = 0`) | 12/18 (`Δ = 0`) | **19.06 MB** | **36.26 ms** | **76.47 ms** | **体积压缩 49.3%，P95 降低 50.3%** |

### 5.2 历史重放一致性（[`reports/reproduction/`](../reports/reproduction/)）

- **`R2_feedback` (`replay_eval`)**：`same_environment=True`，`records_identical=True`，`metrics_identical=True`，`delta_correct=0`，`delta_map_50=0.0`，`elapsed_s=21.54 s`。
- **`R3_feedback` (`replay_eval`)**：`same_environment=True`，`records_identical=True`，`metrics_identical=True`，`delta_correct=0`，`delta_map_50=0.0`，`elapsed_s=26.17 s`。

---

## 6. GitHub 仓库与 Release 全量归档索引

- **Git 主分支（`main`）直接收录**：
  - 全部前后端、推理、主动学习选样、门禁、ONNX 导出、终局评测与展示页源码
  - 云端一键自动化脚本：[`tools/cloud_automation/`](../tools/cloud_automation/)（`run_r1_cloud.sh`、`run_r2_cloud.sh`、`run_r3_cloud.sh`、`run_final_cloud.sh`）
  - 终局评测账本、逐版本预测明细、CSV 报表与 SVG 矢量图：[`reports/final/`](../reports/final/)、[`reports/final_supplement/`](../reports/final_supplement/)、[`reports/onnx/`](../reports/onnx/)、[`reports/reproduction/`](../reports/reproduction/)
  - 模型注册表、门禁历史、部署状态与终局封存锁：[`registry/`](../registry/)
  - 三轮选样名单、盲审记录、工时账本、分区表、快照清单与测试真值：[`data_assets/`](../data_assets/)
  - 各模型训练配置、环境指纹与 600 步损失明细：[`artifacts/models/`](../artifacts/models/)
  - Label Studio 各轮签收凭据与脱敏标注导出：[`docs/reviews/`](reviews/)
- **GitHub Release 二进制权重与交接包归档**：
  - **终局与 R1–R3 全量归档 Release**：[`final-r1-r3-20261225`](https://github.com/SuHonghao/NutriLoop/releases/tag/final-r1-r3-20261225)（含 `NL-models-R0-R3-ONNX.zip` 全部 9 套模型权重、`R1/R2/R3-up.zip`、`R1/R2/R3-down.zip`、`test-up.zip`、`final-down.tar.gz`、`NL-reviews-and-manifests.zip`、`NutriLoop-final-main.bundle` 及 [`final_release_assets_20261225.json`](checks/final_release_assets_20261225.json) 校验清单）
  - **初始数据与基线图片原包 Release**：[`handoff-r1-20261224`](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)（含 `NL-initial.zip`、`NL-baseline.zip`、`NL-R0.zip`、`NL-R1.zip`、`NL-R2.zip`、`NL-R3.zip`、`NL-locked_test.zip`）
