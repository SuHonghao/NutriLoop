# NutriLoop　数据闭环驱动的食品营养标签核对与模型进化系统

> **深圳大学 人工智能课程实训（1504600001）期末大作业**  
> 面向中文食品包装营养成分表场景，基于 **Label Studio**、**YOLOv8n** 与 **PP-OCRv4** 构建可度量、可复现的数据闭环：定位能量、蛋白质、钠三行，读取含量、单位与 NRV%，依据国标 `GB 28050` 做数值一致性校验，在同等标注预算下对照验证「主动反馈回流选样（`feedback`）」与「配对随机补样（`random`）」的模型进化效果。

---

## 快速导航

- **[课程大作业完整报告（Word 版，17 页纯黑高清学术排版 · 10 组 350-DPI 图表 · V1 `R0–R3` → V2 → V2.5 完整版）](docs/deliverables/NutriLoop_大作业报告.docx)** · [独立首页（1 页）](docs/deliverables/NutriLoop_大作业报告_独立首页.docx) · **[答辩汇报 PPT（8 页精华版）](docs/deliverables/NutriLoop_答辩汇报.pptx)**
- **[CloudStudio 云端 Web 演示指南（1 条命令启动 + HTTPS 预览地址 · `docs/cloudstudio_demo.md`）](docs/cloudstudio_demo.md)**
- **[V2 两阶段高精度扩容版实验结果（`locked_test` 95.14% / `val_fixed` 100.00%）](results/v2_scale/README.md)**
- **[V2.5 CloudStudio L40 实测报告（ONNX 2.19×–2.25× 加速 + Qwen2.5-VL 难例救场 99.31% 读数 + 4-Agent 68 条知识库）](results/v2_upgrade/README.md)**
- **[R1–R3 等预算闭环对照与 ONNX 完整报告（Markdown 版）](docs/results_r1_r3.md)**
- **[实验结果与图表总索引（`results/README.md`）](results/README.md)**
- **[系统架构与全流程实施指南](docs/NutriLoop_实施指南与全流程方案.md)**
- **[AI 协作清单（按大作业提交规范整理）](docs/AI协作清单.md)**
- **[报告撰写与现场答辩演示手册](docs/report_handoff.md)**
- **[GitHub Release V2 数据集资产包 (`v2.0-dataset`)](https://github.com/SuHonghao/NutriLoop/releases/tag/v2.0-dataset)** · [全套权重与交接包 (`final-r1-r3-20261225`)](https://github.com/SuHonghao/NutriLoop/releases/tag/final-r1-r3-20261225) · [初始数据基线 (`handoff-r1-20261224`)](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)

---

## 仓库目录结构（代码与实验结果分离）

本仓库按「**源代码 / 实验结果 / 数据资产 / 模型契约 / 文档**」五大顶层目录清晰组织，并完整保留冻结标签 `final-r1-r3-20261225` 与正式训练基线提交 `35597ee` 的可复现链路：

```text
NutriLoop/
├── code/                     # 【源代码区】全部工程源码、配置、演示工作台与自动化测试
│   ├── core/                 # 核心推理、脱敏、NRV 数值校验、指标计算、营养解读、包装图营养表/可选配料提取（label_extractor.py，本地 RapidOCR / 阿里云通义千问 Qwen-VL）、68 条知识库检索（knowledge_base.py）与 4-Agent 协同编排（multi_agent.py）
│   ├── backend/              # FastAPI 在线识别、反馈回流、/api/agent/* 顾问接口、SQLite 持久化与模型热切换
│   ├── frontend/             # 在线核对界面与候选池两遍盲审前端
│   ├── ml_backend/           # Label Studio 预标注 ML Backend 协议服务
│   ├── showcase/             # 零第三方 Web 依赖的极简 3 模块展示工作台（「AI 营养顾问」、「标签核对与回流」支持上传图检测框与人类/VLM 双源反馈控件、「进化效果对比」看板及 CloudStudio 一键启动脚本 start_cloudstudio.sh）
│   ├── scripts/              # 数据划分、快照导出、双模型微调、门禁准入、ONNX 导出与终局评测
│   ├── v2/                   # 【V2/V2.5 工程引擎】OFF 扫库提纯、真背景合成、三阶段训练与几何闭环推理，及 vlm_cascade.py、export_v2_onnx.py、l40_bench_suite.py、run_cloud_l40_r3_and_vlm.sh
│   ├── tools/                # 答辩真闭环一键启动器、复核发布 CLI、采集助手与云端自动化脚本
│   ├── configs/              # 训练超参 training.json、Label Studio 模板、198 图登记表与 knowledge_base/nutrition_kb.json（68 条中文营养/配料知识库）
│   └── tests/                # 301 项自动化测试套件（含 test_multi_agent.py、test_v2_upgrade.py 与 test_label_extractor.py 23 项）与测试夹具
├── results/                  # 【实验结果区】与源码彻底分离的全部定量报表、图表与核验凭据
│   ├── README.md             # 结果总索引与核心指标速查
│   ├── report_hd_figs/       # 10 组 350-DPI 报告高清数据分析图与 Retina 2× 实机 UI 截图（≥ 2440 px）
│   ├── v2_upgrade/           # V2.5 NVIDIA L40 实测报告（R3 ONNX FP32/FP16 加速、Qwen2.5-VL 难例救场、4-Agent 本地 LLM 冒烟回执）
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

## 核心实验结论（三代版本演进：`V1 (R0–R3) → V2 → V2.5`）

> **版本体系说明**：本项目采用两层清晰命名——**`V` 表示架构与系统大版本**，**`R` 专指 V1 闭环基线内的数据迭代轮次**：
> - **V1（`R0 → R1 → R2 → R3`）**：固定轻量架构与等预算控制变量，证明主动反馈闭环选样本身有效（`16.67% → 52.08%`，反超随机 `+18.75 pp`）；
> - **V2**：独立数据扩容（333 真图 + 2,000 合成难例）与两阶段高精架构升级，实拍端到端跃升至 **`95.14%`**；
> - **V2.5**：面向实用落地的系统进阶版，整合 L40 ONNX FP16 压缩加速（`2.19×` / `-49.3%`）、`Qwen-VL` 难例救场（读数 **`99.31%`**）、68 条国标知识库 4-Agent 营养顾问与极简 3 模块展示工作台。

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
5. **V2.5 CloudStudio NVIDIA L40 升级实测（2026-12-28 · Lab 4 压缩加速 + VLM 难例级联 + Lab 5 4-Agent 营养顾问）**：
   - **Lab 4 ONNX FP32/FP16 压缩与加速（`R3_feedback` on NVIDIA L40）**：`ONNX FP32` 实现 **2.25× 中位加速**（`81.27 ms → 36.09 ms`，`P95 48.34 ms`）且端到端精度零损失（`52.08%`）；`ONNX FP16` 将权重体积从 `35.86 MB` 压缩至 **`18.17 MB (-49.32%)`**、实现 **2.19× 加速**（`37.17 ms`），端到端达 **`54.17% (78/144)`（+2.08 pp）**、`mAP@0.5 = 0.6045`；V2 三阶段 ONNX 导出器 [`code/v2/export_v2_onnx.py`](code/v2/export_v2_onnx.py) 同步就绪。
   - **本地 `Qwen/Qwen2.5-VL-7B-Instruct` 难例级联救场（零 API 费用）**：仅对 V2 剩余 5 张失败图 / 7 个失败行触发（`5/48 = 10.42%`），读数端到端（数值+单位+NRV%全对）由 `95.14% (137/144)` 跃升至 **`99.31% (143/144)`（+4.17 pp，救回 6/7 行）**，唯一幻觉行（`P40_2` 能量 `100%`）被 GB 28050 校验 0 漏拦截；严格含像素框 `IoU ≥ 0.50` 口径升至 **`95.83% (138/144)`**；在 `R3_feedback` 全量 48 图级联中端到端 `52.08% → 54.17%`（数字错 `20 → 2`、漏框 `16 → 1`、单位/百分比错归零）。
   - **Lab 5 4-Agent 协同顾问 + 68 条中文营养/配料知识库 RAG**：构建「质检员 → 知识库与画像顾问 → 零食 PK 与今日账本员 → 防幻觉安全审计保安」全链路（核心面向营养成分表三行，配料表为可选输入，留空亦可完整输出 4-Agent 营养建议），支持离线知识库秒出与云端/本地 OpenAI 兼容模型切换；在 NVIDIA L40 本地 `Qwen2.5-VL-7B` 上 `24.65 s` 全用例实测通过，并针对实测暴露的致敏原推荐隐患完成 `SafetyAuditorAgent` 全别名拦截加固与回归测试（全套自动化测试扩展至 **301 项**）。详见 [`results/v2_upgrade/README.md`](results/v2_upgrade/README.md)。
   - **V2.5 极简展示工作台、Web 检测框与人类/VLM 反馈控件及 CloudStudio 一键演示**：将 Web 端精简为极简高质感 3 大核心模块，全新升级**上传包装图实时叠加带置信度与状态灯的三行检测框（能量/蛋白质/钠）+ 人类/VLM 双源反馈控件（标记正确/有误、6 类错因多选、可选改正文本留空亦可入队、VLM 自动复核帮填）**，同步新增腾讯云 CloudStudio 一键启动脚本 [`code/showcase/start_cloudstudio.sh`](code/showcase/start_cloudstudio.sh) 与标准 HTTPS 预览地址机制，以及基于 WS/T 428-2013 BMI/BMR 的个人体征画像与阿里云百炼 `DASHSCOPE_API_KEY` 单 Key 直连。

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

### 数据集二进制资产下载（GitHub Releases [`v2.0-dataset`](https://github.com/SuHonghao/NutriLoop/releases/tag/v2.0-dataset)）

为避免大体积原图污染 Git 历史，仓库内仅保留元数据、标注真值与 SHA-256 清单（`data_assets/`），完整训练与实拍评测图片包已统一归档至 **[GitHub Release `v2.0-dataset`](https://github.com/SuHonghao/NutriLoop/releases/tag/v2.0-dataset)**：

- `dataset_v2_compact.tar.part00` ~ `part10`（共 493 MB）：V2 三阶段精简训练集（333 张 NRV 零冲突纯国标真图 + 2,000 张真背景难例合成图）；
- `NL-locked_test.zip.part00` ~ `part01`（共 57 MB）：48 张实拍锁定测试集原图（144 行严格评测基准）；
- `val_fixed_imgs.tar.gz`（11 MB）：6 张固定公开验证集原图；
- `v2_metadata_manifests.tar.gz`（268 KB）：Open Food Facts 全量中文扫库清单、提纯标注与统计摘要；
- `SHA256SUMS.txt` & `SHA256SUMS_PARTS.txt`：整包与分卷双重 SHA-256 校验文件。

下载全部附件至同一目录后，执行以下命令即可完成合并、校验与解压：

```bash
shasum -a 256 -c SHA256SUMS_PARTS.txt
cat dataset_v2_compact.tar.part* > dataset_v2_compact.tar
cat NL-locked_test.zip.part* > NL-locked_test.zip
shasum -a 256 -c SHA256SUMS.txt
tar -xf dataset_v2_compact.tar
unzip NL-locked_test.zip -d locked_test_imgs
tar -xzf val_fixed_imgs.tar.gz
```

---

## 快速启动与运行验证

### 1. CloudStudio 云端在线演示启动与预览地址（免 GPU、1 条命令直达）

项目已适配腾讯云 **CloudStudio 课程工作空间**（课程主页：<https://cloudstudio.net/courses/36835559150264320> · 学习工作区：<https://cloudstudio.net/a/39421925908107264/learn>），完整部署与答辩演示说明见 **[`docs/cloudstudio_demo.md`](docs/cloudstudio_demo.md)**。在 CloudStudio 终端进入仓库根目录后执行：

```bash
# 可选：通过环境变量注入阿里云百炼单 Key，开启通义千问 Qwen-VL 外援复核与 4-Agent 云端增强（切勿写入代码）
# export DASHSCOPE_API_KEY="sk-..."

bash code/showcase/start_cloudstudio.sh
# 支持参数：--port 8788 / --host 0.0.0.0 / --auto-port / --install-ocr / --dry-run
```

- **CloudStudio 标准 HTTPS 预览地址**：脚本会自动识别工作空间预置环境变量 `X_IDE_SPACE_KEY`、`X_IDE_SPACE_REGION`、`X_IDE_SPACE_HOST` 并打印可点击地址（也可通过 `GET /api/status` 的 `cloudstudio.preview_url` 获取）：
  ```text
  https://<X_IDE_SPACE_KEY>--8788.<X_IDE_SPACE_REGION>.<X_IDE_SPACE_HOST>/showcase/
  ```
- 若未注入上述变量，点击 CloudStudio 右侧边栏 **「预览 / Preview」** 或底部 **「端口 (Ports)」** 打开 `8788` 端口即可访问；无 GPU CPU 空间与无 API Key 离线模式均完整可用。

### 2. 本地启动课程展示与进化对比产品工作台（免 GPU、零第三方 Web 依赖）

采用极简高质感 3 大核心模块设计（全矢量 SVG + 端口防冲突自动启动）：
- **「标签核对与回流」**：支持拖放/上传包装图自动执行 EXIF 剥离、360° 视角拉平与本地 RapidOCR，在原图画布实时叠加**能量 / 蛋白质 / 钠三行带置信度与红黄绿状态灯的检测框**；点击任意框即可展开**人类 / VLM 双源反馈控件**（标记「正确/有误」、多选 6 类错因、填写可选改正文本支持留空入队，或一键调用 `Qwen-VL` 自动复核与帮填），提交后幂等写入 SQLite 并实时更新同屏 `ls_tasks` 回流队列；
- **「AI 营养顾问」**：极简 3 栏顺序流（`① 个人体征 BMI/BMR 画像与过敏原红线` → `② 单图/批量上传先跑本地 RapidOCR 营养表三行识图，配料表为可选项且留空不影响建议，按需一键 Qwen-VL Check` → `③ 4-Agent 营养建议与可选配料拆解、环形评分仪、生活化换算、国标知识库依据与批量优选 PK`），顶部收纳 `API 设置` 与 `68 条知识库` 抽屉；
- **「进化效果对比」**：一屏极简看板（`R0`→`R3` / `ONNX FP32/FP16` 热切换与回滚 + V2 `95.14%` / L40 ONNX / Qwen-VL `99.31%` / 4-Agent 四列大数字卡片 + `同图效果对比` / `进化图表与重放` 子切换）。

双击 [`code/showcase/启动展示页.command`](code/showcase/启动展示页.command)（自动选用 `.venv-trial` 启用本地 RapidOCR 并自动避让端口占用），或在仓库根目录执行：

```bash
# 可选：通过环境变量注入阿里云百炼单 Key，自动启用通义千问（qwen-plus + qwen-vl-max），切勿将密钥写入代码
# export DASHSCOPE_API_KEY="sk-..."

.venv-trial/bin/python code/showcase/server.py --port 8788
# 浏览器访问 http://127.0.0.1:8788/showcase/
```

### 3. 启动本地试用服务（含通用 OCR 试读与反馈核对）

macOS 可直接双击根目录 [`启动试用.command`](启动试用.command)，或命令行运行：

```bash
python3 -m venv .venv-trial
.venv-trial/bin/python -m pip install -r requirements-trial.txt
PYTHONPATH=code .venv-trial/bin/python -m frontend.app --demo --trial-ocr --port 8765 --open
```

### 4. 启动答辩现场真闭环（Label Studio + 实时预标注 + 在线报错回流）

```bash
PYTHONPATH=code .venv-trial/bin/python code/tools/live_demo.py --label-studio ../nl-ls/bin/label-studio --root ../nl-app
```

> 若无 GPU/未恢复模型权重，可省略 `--root` 启动通用 OCR 真回流演示；完整步骤见 [`docs/report_handoff.md`](docs/report_handoff.md)。

### 5. 运行自动化测试套件

仓库根目录已配置 [`pyproject.toml`](pyproject.toml)，安装 `requirements.txt` 后直接执行即可（共 **301 项**自动化测试通过，1 跳过）：

```bash
.venv/bin/python -m pytest -q
node code/tests/review_editor.cjs
```

> 说明：离线测试全部使用合成数据与临时目录，包含超时、重复提交去重、分区污染拦截、非法模型版本拒绝及 ONNX 回退验证；本机环境下不会触发任何云端 GPU 训练。
