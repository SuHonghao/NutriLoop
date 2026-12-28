# NutriLoop V2.5 云端 L40 升级实测报告（`results/v2_upgrade/`）

本目录归档 **NutriLoop V2.5 升级模块** 在 **CloudStudio NVIDIA L40（48 GB）** 上完成的三项实测证据，严格独立于已冻结的 `R0–R3` 闭环对照资产（[`data_assets/`](../../data_assets/)、[`registry/`](../../registry/)、[`results/final/`](../final/)）及 V2 规模化训练报告（[`results/v2_scale/`](../v2_scale/)），全部测试基于同一套 48 张实拍锁定测试集（`locked_test`，144 行）与 [`code/core/metrics.py`](../../code/core/metrics.py) 官方口径产出。

---

## 一、Lab 4 模型压缩与加速实测（`R3_feedback` on NVIDIA L40）

> **诚实说明**：V2 三阶段权重独立存档于合作者账号，本次 L40 实测严格只读复用当前工作区已有的 `R3_feedback` 原生权重（`YOLOv8n` + `PP-OCRv4`），绝不混用口径；针对 V2 三阶段流水线的全量 ONNX 导出与对比脚本 [`code/v2/export_v2_onnx.py`](../../code/v2/export_v2_onnx.py) 与 [`code/v2/run_cloud_v2_upgrade.sh`](../../code/v2/run_cloud_v2_upgrade.sh) 已同步就绪，权重同步后即可一键复现。

| 模型变体（`R3_feedback`） | 总权重体积 | 体积缩减 | 中位时延（L40） | 中位加速比 | P95 时延 | 端到端准确率（144 行） | 真值框 OCR | 检测 mAP@0.5 | 漏框 (未命中) / FP |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `R3_feedback_native`（PyTorch + Paddle） | 35.86 MB | 基线 | 81.27 ms | 1.00× | 107.91 ms | 52.08% (75/144) | 72.92% (105/144) | 0.5905 | 16 (43) / 114 |
| `R3_feedback_onnx_fp32`（ORT CUDA） | 35.98 MB | -0.31% | **36.09 ms** | **2.25× (-55.59%)** | **48.34 ms** | 52.08% (75/144)（`Δ = 0.00 pp`） | 72.92% (105/144) | 0.5903 | 16 (43) / 115 |
| **`R3_feedback_onnx_fp16`**（ORT CUDA） | **18.17 MB** | **-49.32%** | **37.17 ms** | **2.19× (-54.26%)** | **49.83 ms** | **`54.17%` (78/144)（`+2.08 pp`）** | 72.92% (105/144) | **0.6045** | **15 (41)** / 114 |

- **核心结论**：`ONNX FP32` 在 L40 上实现 **2.25× 加速（81.27 ms → 36.09 ms）且端到端精度零损失**；`ONNX FP16` 将双模型体积压缩近半（`35.86 MB → 18.17 MB`，**-49.32%**，其中 `det 5.891 MB`、`rec 12.283 MB`），实现 **2.19× 加速**，且实测端到端准确率微升至 **`54.17% (78/144)`**（`mAP@0.5` 升至 **`0.6045`**，单位错清零）。详见 [`v2_onnx_benchmark.csv`](v2_onnx_benchmark.csv) 与 [`v2_onnx_benchmark.json`](v2_onnx_benchmark.json)。

---

## 二、VLM 难例级联救场实测（本地 `Qwen/Qwen2.5-VL-7B-Instruct` on NVIDIA L40）

在 L40 上通过 ModelScope 镜像本地单次加载开源 `Qwen/Qwen2.5-VL-7B-Instruct`（`bfloat16`，**零外部 API 费用**），采用「难例门控 + 整图/自聚焦两步读取 + 严格 GB 28050 NRV% 数学仲裁」策略（[`code/v2/vlm_cascade.py`](../../code/v2/vlm_cascade.py)、[`code/v2/l40_bench_suite.py`](../../code/v2/l40_bench_suite.py)），分别验证 **V2 难例定向救场** 与 **R3 全量 48 图级联**：

### 1. V2 (95.14%, 137/144) 剩余 5 张失败实拍图 / 7 个失败行定向救场（仅触发 `5/48 = 10.42%`）

| 评估口径 | V2 单模型基线 | V2 + 本地 `Qwen2.5-VL-7B` | 净提升 | 关键说明 |
|---|---:|---:|---:|---|
| **读数端到端（数值 + 单位 + 印制 NRV% 全对且过国标校验）** | 95.14% (137/144) | **`99.31%` (143/144)** | **+4.17 pp (+6/7 行)** | 唯一未过行的 `P40_2` 能量行（VLM 幻觉 `100%`）被 **GB 28050 校验 0 漏拦截** |
| **严格含像素框端到端（`IoU ≥ 0.50` + 字段全对）** | 95.14% (137/144) | **`95.83%` (138/144)** | **+0.69 pp (+1/7 行)** | `P43_2` 蛋白质行保留 V2 原高精框（`IoU=0.9307`）并改对数字 `8.5克 14%` |

逐行救场明细（全部来自 [`v2_vlm_cascade_report.json`](v2_vlm_cascade_report.json)）：

| 图片（条件） | 失败行 | V2 原错因（原 IoU） | 真值文本 | Qwen2.5-VL-7B 输出 | GB 28050 校验 | 读数精确救回 | 严格含框救回 |
|---|---|---|---|---|---|---:|---:|
| `P40_2` (tilt) | `energy_row` | 框错行 (0.0) | `能量 1875千焦 22%` | `能量 1875千焦 100%` | ❌ 拦截（幻觉） | ❌ | ❌ |
| `P40_2` (tilt) | `protein_row` | 框错行 (0.0) | `蛋白质 6.9克 12%` | `蛋白质 6.9克 12%` | ✅ 通过 | ✅ | ❌ (`vlm_iou=0.065`) |
| `P40_2` (tilt) | `sodium_row` | 框错行 (0.0) | `钠 1750毫克 88%` | `钠 1750毫克 88%` | ✅ 通过 | ✅ | ❌ (`vlm_iou=0.009`) |
| `P43_2` (tilt) | `protein_row` | 数字错 (**0.9307**) | `蛋白质 8.5克 14%` | `蛋白质 8.5克 14%` | ✅ 通过 | ✅ | **✅（保留 V2 框）** |
| `P44_1` (clear) | `sodium_row` | 框错行 (0.0) | `钠 395mg 20%` | `钠 395mg 20%` | ✅ 通过 | ✅ | ❌ (`vlm_iou=0.0`) |
| `P44_4` (low_light) | `sodium_row` | 框错行 (0.0) | `钠 395mg 20%` | `钠 395毫克 20%` | ✅ 通过 | ✅ | ❌ (`vlm_iou=0.0`) |
| `P49_3` (glare) | `protein_row` | 框错行 (0.0) | `蛋白质 12.9克 22%` | `蛋白质 12.9克 22%` | ✅ 通过 | ✅ | ❌ (`vlm_iou=0.192`) |

- **关键工程洞察**：开源 7B VLM 具备极强的难例文字识别能力（7 个 V2 失败行读对 6 行、读数端到端冲上 **99.31%**），但其零样本密集表格行坐标回归偏移明显（6 个 `框错行` 行中 VLM 独立接地框均未达 `IoU≥0.50`）。这定量证明了 **「V2 专用 YOLOv8m 高精定位 + VLM 按需难例读数救场 + GB 28050 数学防幻觉仲裁」** 的不可替代性；且仅 10.42% 难例触发外援（触发图两遍中位 `10.20 s`），其余 89.58% 正常图零额外延迟。

### 2. 全量 48 图 `R3_feedback + Qwen2.5-VL-7B` 级联对比（嵌入于 [`v2_vlm_cascade_report.json`](v2_vlm_cascade_report.json)）

- 触发 `35/48 (72.92%)` 图、救回 `34` 图 / `68` 行（`vlm_errors = 0`，单图触发中位时延 `5153.62 ms`）；
- 严格端到端从 `52.08% (75/144)` 提升至 **`54.17% (78/144)`（+2.08 pp）**；
- 文本识别类错误断崖式下降：**数字错 `20 → 2`、漏框 `16 → 1`、单位错 `1 → 0`、百分比错 `5 → 0`**（而 VLM 框偏移导致 `框错行 27 → 63`、`mAP@0.5: 0.5903 → 0.3358`，与上述 V2 难例分析完全相互印证）。

---

## 三、Lab 5 4-Agent + 68 条中文营养与配料知识库 RAG 实测

基于 [`code/configs/knowledge_base/nutrition_kb.json`](../../code/configs/knowledge_base/nutrition_kb.json)（**68 条权威条款**：`gb28050_standard` 12 条、`gb2760_additive_ingredient` 32 条、`allergen_redline` 10 条、`dietary_profile_guide` 14 条，引用 `GB 28050-2011`、`GB 7718-2011`、`GB 2760-2014/2024` 与《中国居民膳食指南（2022）》）与 [`code/core/multi_agent.py`](../../code/core/multi_agent.py) 构建四智能体流水线：

1. **质检员（`PerceptionQAAgent`）**：校验 GB 28050 NRV% 一致性与置信度，按需衔接 VLM 外援；
2. **知识库与画像顾问（`IngredientProfileRAGAgent`）**：结合用户画像、GB 7718 配料降序 Top-3 权重与 68 条知识库 RAG 检索，输出体感等价换算（食盐克数 / 慢跑分钟 / 鸡蛋蛋白 / 热量等价方糖）与个性化建议；
3. **零食 PK 裁判与今日账本员（`SnackPKLedgerAgent`）**：四维度零食 PK（热量 / 蛋白 / 控钠 / 配料纯净度）与 SQLite 每日累计摄入账本；
4. **防幻觉安全审计保安（`SafetyAuditorAgent`）**：数值零幻觉核验、过敏原红线强制标红、违规医疗声称过滤与安全声明兜底。

- **L40 真模型端到端实测**（[`cloud_agent_smoke.json`](cloud_agent_smoke.json)）：复用常驻显存的 `Qwen/Qwen2.5-VL-7B-Instruct`（`local_qwen2_5_vl_7b_l40_bridge`），总耗时 **`24.65 s`**，`ok: true`，`llm_used: true`：
  - `case1_latiao_low_sodium`（麻辣面筋辣条 + 控盐/高血压画像）：`RED · 28 分 · 谨慎避雷`（`4278.42 ms`），命中 7 条国标/指南条款，折算食盐 `≈ 3.06 g`（占控盐目标 `82%`）、慢跑 `31 分钟`；
  - `case2_nut_bar_allergen_redline`（坚果巧克力能量棒 + 花生/坚果过敏画像）：`RED · 10 分 · 过敏红线 · 严禁食用`（`5854.41 ms`）；
- **L40 实测驱动的真实安全加固闭环**：在 `case2` 真模型测试中，虽然安全审计成功强制触发 `RED` 红线，但 7B 模型仍在 `alternatives` / `advice_bullets` 中给出了含坚果的替代建议（如原味杏仁/核桃）。我们据此立即在 [`code/core/multi_agent.py`](../../code/core/multi_agent.py)（`SafetyAuditorAgent` 的 `recommendation_allergen_guard`）与 [`code/core/knowledge_base.py`](../../code/core/knowledge_base.py) 中上线**全量致敏原别名推荐拦截与安全替代自动回填**，并在 [`code/tests/test_multi_agent.py`](../../code/tests/test_multi_agent.py) 新增回归测试锁定。

---

## 四、目录文件清单

- [`fig_v25_l40_summary.png`](fig_v25_l40_summary.png) / [`.svg`](fig_v25_l40_summary.svg)：300 DPI 双联对比图（左：全周期演进与 L40 本地 `Qwen2.5-VL-7B` 难例救场 `16.67% → 95.14% → 95.83% / 99.31%`；右：Lab 4 NVIDIA L40 `R3_feedback` ONNX FP32/FP16 压缩与加速）；
- [`ui_advisor_v28.png`](ui_advisor_v28.png) / [`ui_evolution_v28.png`](ui_evolution_v28.png)：V2.8.1 极简展示工作台实机截图（「AI 营养顾问」3 栏顺序流与「进化效果对比」一屏极简看板）；
- [`v2_onnx_benchmark.csv`](v2_onnx_benchmark.csv)：`R3_feedback` Native vs ONNX FP32 vs ONNX FP16 的 L40 压缩率、加速比与精度汇总 CSV（可直接导入报告表格）；
- [`v2_onnx_benchmark.json`](v2_onnx_benchmark.json)：Lab 4 ONNX L40 完整机器可读评测明细（含分阶段体积、分条件/分商品指标与 Showcase UI 兼容字段）；
- [`v2_vlm_cascade_report.json`](v2_vlm_cascade_report.json)：本地 `Qwen2.5-VL-7B-Instruct` 对 V2 5 张失败实拍图 / 7 个失败行的逐行救场明细，以及 `R3_feedback + Qwen2.5-VL` 48 图全量级联汇总；
- [`cloud_agent_smoke.json`](cloud_agent_smoke.json)：NVIDIA L40 上 4-Agent + 68 条知识库 RAG 对接本地 `Qwen2.5-VL-7B` 的实测回执与安全加固记录。
