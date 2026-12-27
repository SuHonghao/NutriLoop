# NutriLoop　数据闭环驱动的食品营养标签核对与模型进化系统

> **深圳大学 人工智能课程实训（1504600001）期末大作业**  
> 面向中文食品包装营养成分表场景，基于 **Label Studio**、**YOLOv8n** 与 **PP-OCRv4** 构建可度量、可复现的数据闭环：定位能量、蛋白质、钠三行，读取含量、单位与 NRV%，依据国标 `GB 28050` 做数值一致性校验，在同等标注预算下对照验证「主动反馈回流选样（`feedback`）」与「配对随机补样（`random`）」的模型进化效果。

---

## 快速导航

- **[课程大作业完整报告（Word 版，含 V2 95.14% 突破章节与独立首页）](docs/deliverables/NutriLoop_大作业报告.docx)** · [独立首页（1 页）](docs/deliverables/NutriLoop_大作业报告_独立首页.docx) · **[答辩汇报 PPT（11 页精简版）](docs/deliverables/NutriLoop_答辩汇报.pptx)**
- **[V2 两阶段高精度扩容版实验结果（`locked_test` 95.14% / `val_fixed` 100.00%）](results/v2_scale/README.md)**
- **[R1–R3 等预算闭环对照与 ONNX 完整报告（Markdown 版）](docs/results_r1_r3.md)**
- **[实验结果与图表总索引（`results/README.md`）](results/README.md)**
- **[系统架构与全流程实施指南](docs/NutriLoop_实施指南与全流程方案.md)**
- **[AI 协作清单（按大作业提交规范整理）](docs/AI协作清单.md)**
- **[报告撰写与现场答辩演示手册](docs/report_handoff.md)**
- **[GitHub Release 全套权重与交接包 (`final-r1-r3-20261225`)](https://github.com/SuHonghao/NutriLoop/releases/tag/final-r1-r3-20261225)** · [初始数据基线 (`handoff-r1-20261224`)](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)

---

## 仓库目录结构（代码与实验结果分离）

本仓库按「**源代码 / 实验结果 / 数据资产 / 模型契约 / 文档**」五大顶层目录清晰组织，并完整保留冻结标签 `final-r1-r3-20261225` 与正式训练基线提交 `35597ee` 的可复现链路：

```text
NutriLoop/
├── code/                     # 【源代码区】全部工程源码、配置、演示工作台与自动化测试
│   ├── core/                 # 核心推理、脱敏、NRV 数值校验、指标计算与营养解读
│   ├── backend/              # FastAPI 在线识别与反馈回流后端、SQLite 持久化与模型热切换
│   ├── frontend/             # 在线核对界面与候选池两遍盲审前端
│   ├── ml_backend/           # Label Studio 预标注 ML Backend 协议服务
│   ├── showcase/             # 零第三方 Web 依赖的课程展示工作台（含双击启动脚本）
│   ├── scripts/              # 数据划分、快照导出、双模型微调、门禁准入、ONNX 导出与终局评测
│   ├── v2/                   # 【V2 高精度扩容】OFF 全量扫库、NRV 零冲突提纯、真背景合成、三阶段训练与几何闭环推理
│   ├── tools/                # 答辩真闭环一键启动器、复核发布 CLI、采集助手与云端自动化脚本
│   ├── configs/              # 训练超参 training.json、Label Studio 模板与 198 图登记表
│   └── tests/                # 229 项自动化测试套件与测试夹具
├── results/                  # 【实验结果区】与源码彻底分离的全部定量报表、图表与核验凭据
│   ├── README.md             # 结果总索引与核心指标速查
│   ├── v2_scale/             # V2 两阶段扩容版 95.14% 终局评测 JSON、CSV 总表、3 张高清对比图与权重指纹
│   ├── final/                # 48 图/144 行 R0–R3 终局统一评测 JSON、去重 CSV 总表与 4 张 SVG 矢量图
│   ├── onnx/                 # R0 ONNX FP32/FP16 轻量化基准测试报告
│   ├── reproduction/         # R2_feedback & R3_feedback 历史三元组重放（replay_eval）报告
│   ├── models_logs/          # 7 组模型训练配置、环境指纹与 600 步损失日志（loss.jsonl）
│   ├── checks/               # 各阶段工程核验回执（JSON）与训练损失曲线（SVG）
│   ├── reviews/              # R1–R3 与 locked_test 的 Label Studio 人工核验导出与签收凭据
│   └── cloud/                # CloudStudio Tesla T4 环境预检查回执
├── data_assets/              # 【数据资产区】分区表、评测真值、三轮选样与快照清单（保留 .sha256）
├── registry/                 # 【契约注册表】模型注册表、冻结锁、门禁历史与部署状态（保留 .sha256）
├── docs/                     # 【文档区】架构文档、实验报告、AI 协作清单、答辩手册与 archive/ 过程归档
├── pyproject.toml            # Pytest 路径配置（pythonpath = ["code"]）
├── requirements*.txt         # 基础 / 试读 / 云端 GPU 依赖清单
└── 启动试用.command          # macOS 一键启动本地试读工作台
```

---

## 核心实验结论（2026-12-25 · CloudStudio NVIDIA Tesla T4）

在已冻结的 **198 张图片（162 款独立商品）** 四区隔离框架（R0 冷启动 24 张、固定验证 6 张、R1–R3 候选各 40 张、独立实拍锁定测试集 48 张 / 144 行）下，已完成全部 3 轮双分支对照训练、ONNX 轻量化与历史重放核验：

1. **三轮反馈分支单调进化并在 R3 全面反超随机分支**：
   - 在 48 张独立实拍锁定测试集（144 行）上，`feedback` 分支端到端正确率从 `R0` 的 `16.67% (24/144)` 持续提升至 `R1_feedback` `25.00%`、`R2_feedback` `29.86%`、**`R3_feedback` `52.08% (75/144)`**（较 R0 累计 `+35.42 pp / +51 行`）；检测 `mAP@0.5` 达全场最高 **`0.590`**，漏框从 `95` 行压降至全场最低 **`16` 行**。
   - 在 84 图等预算规模（R3）下，`R3_feedback` 以 **`+18.75 pp`（`+27 行`，12 款商品 9 胜 3 负，剔除任一单款商品优势稳定在 `+15.91 ~ +21.97 pp`）** 领先同预算随机分支 `R3_random`（`33.33%`）；在固定验证集 `val_fixed` 上达到 **`17/18 (94.44%)`**。
   - 开启 `GB 28050` NRV% 规则一致性校验在全部 9 个版本上均实现 **0 误报**，并在 `R3_feedback` 上额外捕获 **5 行** 高置信度静默错误。
2. **ONNX 轻量化无损加速与压缩**：
   - `R0__fp32` 端到端精度零损失（`Δ = 0`），单图 P95 时延从 `153.8 ms` 降至 **`69.4 ms`（降低 54.9%）**。
   - `R0__fp16` 权重体积从 `37.61 MB` 压缩至 **`19.06 MB`（压缩 49.3%）**，P95 时延降至 **`76.5 ms`**。
3. **三元组历史重放 100% 一致**：
   - 基于「数据集快照 + `configs/training.json` + 代码提交 `35597ee`」对 `R2_feedback` 与 `R3_feedback` 执行 `replay_eval`，均满足 `records_identical=True`、`metrics_identical=True`（`Δ = 0`）。
4. **V2 全量扩容与两阶段高精度工程突破（2026-12-27 · 零泄漏实拍达 `95.14%`）**：
   - 独立于已冻结的 `R0–R3` 闭环对照资产，新增 [`code/v2/`](code/v2/) 管线：通过 Open Food Facts Search-a-licious 全量扫描 5,900+ 中文条目（硬排除 12 款 `locked_test` 与 6 款 `val_fixed` 条码防泄漏），经 GB 28050 NRV% 数学零冲突严格提纯出 **302 张**高纯真图并融合 `R1–R3` 人工精标 **31 张**（共 **333 张纯国标真图**，训练 3× 加权），再基于真实包装底纹合成 **2,000 张**强反光/弱光/大斜拍难例图。
   - 在 CloudStudio Tesla T4 上完成三阶段充分训练（Stage 1 `YOLOv8s` 640px 整表定位 `mAP@50 = 99.4%` → Stage 2 `YOLOv8m` 960px 三行检测 **`P=100% / R=100% / mAP@50=99.5% / mAP@50-95=91.2%`** → Stage 3 `PP-OCRv4` 精调验证集 **`97.50%`**），推理端引入 `0°` 正视优先、GB 28050 行距 `H_pitch` 紧框防串行与多视图 NRV 物理闭环仲裁。
   - 在同一套 48 张实拍 `locked_test`（144 行）上端到端严格准确率从 `R3_feedback` 的 `52.08%` 跃升至 **`95.14% (137/144)`**（**+43.06 pp**，`mAP@0.5 = 0.9526`，`val_fixed` 达 **`100.00% (18/18)`**）；清晰/反光/弱光三大条件均达 **`97.22% (35/36)`**、斜拍达 **`88.89% (32/36)`**，12 款未见实拍商品中 **8 款全场景 100%**，实现**漏框 0、单位错 0、百分比错 0**（仅 1 例数字错），中位推理延迟 `202.0 ms`。详见 [`results/v2_scale/README.md`](results/v2_scale/README.md)。

---

## 数据集配额（OFF 扩充版 198 图）

每轮候选池 40 款商品按计量基准配成 20 对，反馈组与随机组分别在每对中各选 1 张（交集只精标一次，确保等预算可比）：

| 分区 | 图片数 | 入训图片数 | 单支累计训练规模 | 角色说明 |
|---|---:|---:|---:|---|
| `R0` 冷启动 | 24 | 24 | 24 图 / 72 行 | 公开图冷启动起点 |
| `val_fixed` 固定验证 | 6 | 0 | — | 门禁准入与阈值标定验证集 |
| `R1` 候选池 | 40 | 各 20 | 44 图 / 132 行 | 交集 13 张 → 去重精标 27 张 |
| `R2` 候选池 | 40 | 各 20 | 64 图 / 192 行 | 交集 10 张 → 去重精标 30 张 |
| `R3` 候选池 | 40 | 各 20 | 84 图 / 252 行 | 交集 8 张 → 去重精标 32 张 |
| `locked_test` 锁定测试 | 48 | 0 | — | 12 款实拍商品 × 4 条件（144 行），仅用于终局统一评测 |

---

## 快速启动与运行验证

### 1. 启动课程展示与进化对比产品工作台（免 GPU、零第三方 Web 依赖）

内置 **「进化效果对比台」**（支持 48 图锁定实拍测试集跨版本检测框与读数对比、`R0`→`R3` / `ONNX FP32/FP16` 一键热切换与回滚演示、历史重放凭证与四联图表）及升级后的 **「标签上传核对」**（支持 0°–360° 全向视角校准、3D 四点透视拉平、表区自动聚焦裁切、GB 28050 NRV% 校验与报错回流队列）。

双击 [`code/showcase/启动展示页.command`](code/showcase/启动展示页.command)（自动选用 `.venv-trial` 启用 OCR），或在仓库根目录执行：

```bash
.venv-trial/bin/python code/showcase/server.py --port 8788
# 浏览器访问 http://127.0.0.1:8788/showcase/
```

### 2. 启动本地试用服务（含通用 OCR 试读与反馈核对）

macOS 可直接双击根目录 [`启动试用.command`](启动试用.command)，或命令行运行：

```bash
python3 -m venv .venv-trial
.venv-trial/bin/python -m pip install -r requirements-trial.txt
PYTHONPATH=code .venv-trial/bin/python -m frontend.app --demo --trial-ocr --port 8765 --open
```

### 3. 启动答辩现场真闭环（Label Studio + 实时预标注 + 在线报错回流）

```bash
PYTHONPATH=code .venv-trial/bin/python code/tools/live_demo.py --label-studio ../nl-ls/bin/label-studio --root ../nl-app
```

> 若无 GPU/未恢复模型权重，可省略 `--root` 启动通用 OCR 真回流演示；完整步骤见 [`docs/report_handoff.md`](docs/report_handoff.md)。

### 4. 运行自动化测试套件

仓库根目录已配置 [`pyproject.toml`](pyproject.toml)，安装 `requirements.txt` 后直接执行即可：

```bash
.venv/bin/python -m pytest -q
node code/tests/review_editor.cjs
```

> 说明：离线测试全部使用合成数据与临时目录，包含超时、重复提交去重、分区污染拦截、非法模型版本拒绝及 ONNX 回退验证；本机环境下不会触发任何云端 GPU 训练。
