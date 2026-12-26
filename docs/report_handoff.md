# 课程报告与答辩交接

**从现有工作稿续写。** 下载本仓库[私有交接附件](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)中的 `NutriLoop-evidence.zip`。解压后先读 `README.md`，在独立目录复制 `report/工作稿.docx` 继续编辑。`report/独立首页.docx` 可单独打印。教师和组员信息留空待填。报告、验收与答辩不需要下载原始照片、权重或额外开通 GPU。

工作稿已按 198 张、单人对照更新，保留原课程答题纸、架构图和可编辑表格。早期的 150 张总量、双人交叉标注、每轮新增 8 张方案已停用。60 张公开图试读只用于前期调查。完整实验结果见 [R1–R3 完整实验报告](results_r1_r3.md) 与 [结果总索引](../results/README.md)，历史阶段状态归档于 [archive/status.md](archive/status.md)。

## 可以直接引用的数字

| 来源与分母 | 已核验结果 | 答辩时需要说明 |
|---|---|---|
| [数据冻结](../results/checks/freeze_20261224.json) | 162 款商品、198 张图。公开图 150 张用于训练、验证与候选。实拍 12 款各 4 张用于锁定测试 | 按商品分区，锁定测试共 144 个目标行，已于 12-25 一次性开封评测 |
| [单人计时](archive/status.md#单人首稿实测) | 手工与通用预标纠错各 10 张。单图中位数为 78.13 秒与 29.43 秒，漏框均为 0/30，严格匹配为 0/30 与 27/30 | 预标离线生成，等待记 0 秒。同一人、不同商品、次序固定。手工用顿号分隔，事后另忽略顿号得 29/30，严格指标保持原值 |
| [正式 R0](../results/checks/r0_20261224.json) | 24 张、72 行，YOLOv8n 检测和 PP-OCRv4 识别各 300 步。固定验证 6 张，mAP@0.50 为 71.30%，人工框 OCR 17/18，整图端到端 12/18 | 错行 3、漏框 2、数字错 1。另有 4 个误检框。P95 为 221.87 毫秒，低于预设 500 毫秒。6 张图中 P95 就是最慢一张 |
| [首次回流](../results/checks/r0_loop_20261224.json) | 程序对照已审核训练标签发起一次报错，重复提交合并为一单。保留原预测，人工更正主要错因后通过五项文件检查 | 这是人工参与的联调。首稿计时和原训练快照均不变，不计自然用户报错 |
| [R1 两遍筛查](archive/status.md#r1-筛查与精标) | 两遍各 40 张，约 24 分 19 秒。首遍有 29 张至少报错一行，合计 52/120 行标有错因。反馈组 18 张按报错入选，2 张按低置信度入选 | 这些是初判，未经真值评测。首遍 7 张曾咨询 AI，工时已包含咨询。1 张表头有差异，复算没有改变选样 |
| R1–R3 训练与终局 | 三轮并集 27 / 30 / 32 张，终局 `R3_feedback` 52.08% (75/144) 反超 `R3_random` 33.33% (+18.75 pp) | 详细报表与矢量图均已归档至 [`results/final/`](../results/final/) |

![正式 R0 检测和识别损失，各 300 步](../results/checks/r0_loss_20261224.svg)

图中深线为最近 20 步的均值，两个纵轴量程不同。曲线反映训练损失变化。模型在新商品上的表现需要通过独立评测确认。

## 实验继续后补哪几处

| 工作稿位置 | 待补依据（均已生成于 `results/final/`） |
|---|---|
| 表 3（来源构成） | 直接引用 [`results/final/source_audit.csv`](../results/final/source_audit.csv)，同时列出物理图片来源（公开 OFF 150 张 + 实拍 48 张）与每轮闭环入训通道构成（冷启动 / 用户报错与规则回流 / 随机补样）及错因增量 |
| 表 5 与权衡图 | 从 [`results/final/metrics.csv`](../results/final/metrics.csv) 填入 9 个版本的 144 行指标，并插入 [`results/final/tradeoff.svg`](../results/final/tradeoff.svg)（精度—时延—体积权衡图）。R0 的 12/18 属于固定验证，保留在第 3.2 节 |
| 表 6 | 汇总 R1–R3 交集与工时（[`data_assets/selections/`](../data_assets/selections/)），核对 [`comparisons.csv`](../results/final/comparisons.csv)、[`product_sensitivity.csv`](../results/final/product_sensitivity.csv)，给出同轮反馈减随机、相邻轮次变化和逐商品敏感性 |
| 表 7 | 按 [`results/final/lightweight.csv`](../results/final/lightweight.csv) 比较 `R0` 原生与 `R0__fp32` / `R0__fp16` ONNX 轻量化收益 |
| 摘要、讨论与分工 | 在完成对照后总结收益、局限、回滚和历史重放（[`results/reproduction/`](../results/reproduction/)）。复查文献、[AI 协作清单](AI协作清单.md)与真实分工后补齐个人信息 |

## 演示顺序（现场真闭环）

1. **避免直接用离线 `--demo` 应付现场验收**（纯 `--demo` 不连 Label Studio，不会生成回流任务）。答辩现场在仓库根目录执行 `PYTHONPATH=code .venv-trial/bin/python code/tools/live_demo.py --label-studio ../nl-ls/bin/label-studio --root ../nl-app`（无显卡本机自动加载已核验的 `ONNX FP32` 进化模型；尚未导出 ONNX 时省略 `--root` 亦可演示通用 OCR 真回流）。
2. **智能预标注演示（考核点 2）**：打开终端输出的本机 Label Studio 地址，进入「智能预标注挂载演示」项目，展示经 `POST /api/ml/` 挂载预测后端后打开任务实时触发 `/predict` 生成三行框与转录、标注员仅需改错的过程。
3. **一次识别、一次报错、一次回流任务生成（考核点 5）**：在工作台上传一张独立练习包装图完成识别，选一行点「有误」提交错误类型与修正文本，展示顶栏「待复核」计数 +1，同时切回 Label Studio「在线异常反馈回流队列」项目刷新看到刚生成的带当时预测快照框的回流任务，并演示模型切换/回滚与反馈回放。
4. 对照 R0 与 R1~R3 进化账本、`errors.svg` 与 `tradeoff.svg`，讲解反馈选样对钠行定位等薄弱环节的归因贡献及 ONNX 轻量化收益。

提交前全文检索“待补”“待填”“待测”“待核”和空白横线。保留评分栏供教师填写。最终核对课程要求、独立首页、正文页数、两位组员学号、纸质版及注释源码。
