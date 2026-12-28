# NutriLoop AI 协作清单（课程大作业提交件）

> **对应课程要求**：深圳大学《人工智能课程实训（1504600001）》期末大作业要求（5）——「鼓励使用 AI 编程工具完成工程实现，但须提交 AI 协作清单（模块、生成方式、核验方式），并在答辩中解释所提交系统的关键行为。」

本清单记录 **NutriLoop（数据闭环驱动的食品营养标签核对与模型进化系统）** 从工程搭建、数据处理、云端训练、终局评测到仓库整理全过程中 AI 编程工具的参与范围、生成方式、自动化与人工核验方式，并明确界定**纯人工独立完成的学术核心环节**。

---

## 一、AI 协助模块清单（模块 · 生成方式 · 核验方式）

| 序号 | 所属模块 | 对应仓库路径 | AI 工具与生成方式 | 核验方式（自动化校验 + 人工核验） | 答辩可解释的关键系统行为 |
|---:|---|---|---|---|---|
| 1 | **图像隐私脱敏与归正** | `code/core/desensitizer.py` | Codex 依据设计规程生成 EXIF 方向归正、透明通道铺白、整数遮罩涂黑与零元数据 PNG 重建函数 | **自动**：`code/tests/test_data.py` 与 `test_acceptance_suite.py` 验证尺寸、方向、越界遮罩拒绝与零 EXIF 复验<br>**人工**：对 150 张公开图与 48 张实拍图抽查遮罩位置与脱敏结果 | 所有入库与回流图像均经无损重建为纯像素 PNG 并复验零 EXIF，原始敏感信息不进入训练集或日志 |
| 2 | **GB 28050 营养素解析与 NRV% 校验** | `code/core/nrv_validator.py`<br>`code/core/nutrition_explainer.py` | Codex 实现 `Decimal` 精确计算、多单位归一化（`kcal→kJ`、`g→mg`）、红/黄/绿三态门禁、食用量换算与云端短句防幻觉守卫 | **自动**：`code/tests/test_nrv.py` 覆盖差值边界（`>2 pp`）、零值冲突、缺行、非法单位、3 秒超时与云端输出篡改拦截<br>**人工**：对照 GB 28050 附录 A/C 原文与真实包装复核换算结果；终局 9 版本消融实测 0 误报 | 识别结果未全绿前禁止解读；NRV% 规则可捕获高置信度静默数字错（R3 额外捕获 5 行，误报 0） |
| 3 | **双模型统一推理与 ONNX 适配** | `code/core/inference.py`<br>`code/core/trial_ocr.py` | Codex 实现 YOLOv8n 与 PP-OCRv4 的共享预处理、按类 NMS、CTC 贪心解码、Native/ONNX 双后端抽象及通用 OCR 试读封装 | **自动**：`code/tests/test_trial.py`、`test_r1_fixes.py` 验证试读推理与无 CUDA 自动回退；CloudStudio T4 实测 `results/checks/onnx_20261225.json`<br>**人工**：核对 Native 与 ONNX FP32/FP16 同机 144 行逐图输出一致性（`Δ = 0`） | 原生模型与 ONNX 模型共用完全一致的缩放、裁剪与解码口径，确保轻量化无精度漂移 |
| 4 | **在线服务、反馈回流与热切换** | `code/backend/main.py`<br>`code/backend/store.py`<br>`code/backend/runtime.py`<br>`code/frontend/` | Codex 生成 FastAPI 接口、SQLite 不可变预测快照触发器、SHA-256 幂等去重 + pHash 近重复关联、Label Studio 同步器、版本热切换/回滚及核对前端 | **自动**：`code/tests/test_acceptance_suite.py`、`test_r1_fixes.py` 验证重复提交合并、超时重试、历史预测不可改写、非法版本拒绝与回滚<br>**人工**：完成 R0 首次真回流验收（`results/checks/r0_loop_20261224.json`）及浏览器端现场联调 | `predictions` 表由 SQLite 触发器保证不可改写；异常反馈通过 `(image_sha256, model_version)` 去重并异步对账同步至 Label Studio |
| 5 | **Label Studio API 与 ML Backend 预标注** | `code/ml_backend/server.py`<br>`code/scripts/ls_api_client.py`<br>`code/scripts/ls_projects.py`<br>`code/scripts/ls_live_check.py` | Codex 按 Label Studio 公开 API 与 ML Backend 协议（`/health`、`/setup`、`/predict`）生成只读签名取图与预标注后端 | **自动**：`code/tests/test_ls.py`、`test_ls_projects.py` 校验任务导入、幂等查重与越界拦截；真机联调回执 `results/checks/label_studio_synthetic_20261223.json`、`label_studio_public_20261223.json`<br>**人工**：在本地 Label Studio 1.23.2 实测挂载预标注并完成单人计时对照 | 外部标注平台仅通过公开 HTTP API 与只读 HMAC 签名图交互；评测真值冻结后自动阻断图片分发 |
| 6 | **数据资产化、配对选样与快照导出** | `code/scripts/ingest_and_split.py`<br>`code/scripts/export_snapshot.py`<br>`code/scripts/select_round.py`<br>`code/scripts/restore_off_matched.py` | Codex 编写商品级四区隔离划分、防泄露分区锁、20 对同基准配对选样、去重并集工时统计与 YOLO/PaddleOCR 双格式快照导出 | **自动**：`code/tests/test_data.py`、`test_selection.py`、`test_off_rounds.py`、`test_restore_off_matched.py` 验证同款跨区拦截与三元组哈希；冻结回执 `results/checks/freeze_20261224.json`<br>**人工**：逐张核对 198 张商品身份、表头基准与隐私遮罩，人工完成 3 处公开图替换 | 严格按 `product_id` 隔离训练/验证/候选/锁定测试；每轮双分支交集只精标一次但分别按等预算 20 张入训 |
| 7 | **云端双模型微调、门禁准入与 ONNX 导出** | `code/scripts/train_baseline_and_round.py`<br>`code/scripts/gatekeeper.py`<br>`code/scripts/export_and_bench_onnx.py`<br>`code/scripts/cloud_*.py`<br>`code/tools/cloud_automation/` | Codex 实现 CloudStudio GPU 校验、固定 300 步双模型训练、验证集门禁准入与 ONNX FP32/FP16 导出基准；Claude/Codex 辅助编写云端一键续跑脚本 | **自动**：`code/tests/test_cloud.py`、`test_cloud_smoke.py`、`test_cloud_bootstrap.py`、`test_eval.py`；T4 实测回执 `results/checks/cloud_smoke_20261223.json`、`r0_20261224.json`、`r1_r3_training_20261225.json`<br>**人工**：在 CloudStudio T4 亲自执行 R0 与 R1–R3 全量双分支训练并核查损失曲线与准入状态 | 禁止本机降级训练；每次训练从相同官方预训练权重与固定随机种子 `20261222` 出发，严格控制变量 |
| 8 | **终局评测、报表图表与三元组历史重放** | `code/core/metrics.py`<br>`code/scripts/final_eval_and_reproduce.py`<br>`code/scripts/eval_report.py`<br>`code/scripts/eval_io.py` | Codex 实现 IoU@0.5 匹配、全点插值 mAP、主错因归因、逐商品敏感性、无依赖 SVG 绘图（含精度-时延-体积权衡图）及 `replay_eval` 一致性核验 | **自动**：`code/tests/test_eval.py`、`test_r1_fixes.py` 验证冻结锁、防重开封与图表 XML 合法性；实测重放报告 `results/reproduction/`<br>**人工**：对照 `results/final/metrics.csv` 核验全部 9 版本 144 行分子/分母及重放零差异（`Δ = 0`） | 锁定测试集封存后仅允许一次性统一开封评测；历史模型经「快照 + 配置 + `35597ee` 代码提交」三元组重放完全一致 |
| 9 | **展示工作台、现场答辩启动器与工具链** | `code/showcase/`<br>`code/tools/live_demo.py`<br>`code/tools/review_round.py`<br>`code/tools/publish_round.py`<br>`code/tools/handoff.py` | AI 辅助搭建零第三方 Web 依赖的 8 入口展示工作台、本地 Label Studio 复核/发布 CLI 与现场答辩一键真闭环启动器 | **自动**：`code/tests/test_review_round.py`、`test_publish_round.py`、`test_handoff.py`、`test_transfer_round.py`、`code/tests/review_editor.cjs`<br>**人工**：实际打开浏览器走通展示工作台、本地精标与现场真闭环流程 | 无需显卡即可通过展示页查看终局账本/图表，并通过 `live_demo.py` 现场演示「识别 → 报错 → Label Studio 回流任务生成」 |
| 10 | **仓库结构重组、结果分离与注释整理** | `README.md`<br>`results/README.md`<br>`docs/AI协作清单.md`<br>`pyproject.toml`<br>顶层目录拆分 | Antigravity（Gemini）根据大作业验收要求将源码与实验结果分离至 `code/` 与 `results/`，合并去重 `final`/`final_supplement`、归档过程文档、补全核心代码中文注释 | **自动**：重构后全量运行 `.venv-trial/bin/python -m pytest -q`（229 passed）及 `node code/tests/review_editor.cjs` 全部通过；冻结目录 `data_assets/` 与 `registry/` 零篡改<br>**人工**：由组员审查目录结构、文档内容与最终 Git 提交后推送 | 源码、实验结果、数据资产与模型契约边界清晰，同时 100% 保留 `final-r1-r3-20261225` 冻结标签与测试可运行性 |
| 11 | **V2 两阶段高精度扩容、合成增广与几何闭环推理** | `code/v2/`<br>`results/v2_scale/`<br>`code/core/trial_ocr.py` | Antigravity（Gemini）协同编写 OFF Search-a-licious 扫库、GB 28050 NRV% 零冲突自动提纯、真背景难例合成、CloudStudio T4 三阶段训练与行距 `H_pitch` 紧框几何闭环推理代码 | **自动**：硬排除 12 款 `locked_test` 与 6 款 `val_fixed` 条码防泄漏；T4 实测 `val_fixed` 100.00%（18/18）、`locked_test` **95.14%（137/144）**，三套权重均生成 SHA-256 并归档至 `results/v2_scale/`<br>**人工**：全流程由组员审核方案、授权 CloudStudio 课程算力并抽检合成样本与实拍推理结果 | 演示产品与 V2 推理管线均通过 `0°` 优先、行距紧框防串行与 GB 28050 NRV 物理闭环，实现零漏框、零单位错、零百分比错 |
| 12 | **V2.5–V2.8.1 L40 ONNX 轻量化、Qwen-VL 难例救场、4-Agent 知识库顾问与精简展示工作台** | `code/v2/export_v2_onnx.py`<br>`code/v2/vlm_cascade.py`<br>`code/v2/l40_bench_suite.py`<br>`code/configs/knowledge_base/nutrition_kb.json`<br>`code/core/{knowledge_base,multi_agent,label_extractor}.py`<br>`code/showcase/`<br>`results/v2_upgrade/` | Antigravity（Gemini）多智能体协同生成 L40 ONNX FP32/FP16 基准与 V2 三阶段 ONNX 导出脚本、本地 `Qwen2.5-VL-7B` 难例门控与 GB 28050 仲裁模块、68 条权威中文国标/配料知识库与 4-Agent 协同顾问（含体征 BMI/BMR 画像、零食 PK、SQLite 今日账本与安全审计保安）、阿里云百炼单 Key 接入及极简 3 模块展示工作台 | **自动**：全量 `pytest -q` 扩充至 **293 项通过（1 跳过）**（新增 `test_multi_agent.py` 26 项、`test_v2_upgrade.py` 24 项、`test_label_extractor.py` 15 项），叠加 `node --check`、`review_editor.cjs` 与实机 HTTP 烟测；在 CloudStudio NVIDIA L40 实测 ONNX FP16（体积 `-49.32%`、速度 `2.19×`、精度 `+2.08 pp`）、V2+Qwen-VL（读数端到端 `99.31% [143/144]`、严格含框 `95.83% [138/144]`）及真模型 4-Agent 实测（`24.65 s`），并针对实测捕获的“坚果过敏仍推荐杏仁/核桃”隐患上线 `recommendation_allergen_guard` 与回归测试<br>**人工**：由组员授权 L40 云端实测、现场核对 `results/v2_upgrade/` 全部指标与 UI 实机截图，并复核脱敏与 API 密钥零落盘边界 | 仅对 10.42%（5/48）V2 难例图按需触发 VLM 读数并经 GB 28050 拦截幻觉；安全审计保安独立执行数值防幻觉、过敏红线一票否决与推荐项致敏原净化，API Key 仅驻留内存零落盘 |

---

## 二、纯人工独立完成的核心环节（无 AI 代劳声明）

为保证课程实验数据的真实性与对照实验的科学性，以下关键环节均由小组成员**纯人工独立完成**：

1. **实拍测试集采集与防污染封存**：12 款未见商品 × 4 种拍摄条件（清晰 / 反光 / 斜拍 / 弱光）共 48 张实拍照片均由组员线下实物拍摄、条码查重并独立封存。
2. **标注效率计时对照与各轮精标签收**：
   - R0 单人 10 张纯手工标注 vs 10 张预标注纠错计时实验由组员独立完成；
   - R1（27 张）、R2（30 张）、R3（32 张）并集精标及 48 张 `locked_test`（144 行）终局真值全部由组员在本地 Label Studio 逐行核对签收（归档见 `results/reviews/`）。
3. **R2 / R3 两遍盲审选样**：R2 与 R3 候选池（各 40 张）两遍盲审全程纯人工独立判断，未咨询任何外部 AI（R1 首遍曾有 7 张咨询记录，已在实验报告与 `data_assets/selections/R1_labor.json` 中如实披露）。
4. **实验分析、报告定稿与现场答辩**：所有定量结论、局限性讨论（如前两轮随机占优与第三轮反馈反超的收敛机制分析）、小组分工比例及现场答辩讲解均由小组成员独立审核确认。
