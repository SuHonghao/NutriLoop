# NutriLoop 换机交接

**从 R1 的 27 张精标复核接手。** 你可以用自己的电脑和课程 CloudStudio 账号完成后续工作。先在本机完成人工复核，核验两份训练快照后再开 GPU。交接时 R1 人工提交为 0/27，正式对照为 0/3 轮。R0 及之前的实测都保留。

[私有交接附件](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224) · [训练与终局步骤](continue.md) · [报告与答辩](../report_handoff.md) · [当前进度](status.md)

## 哪些工作已经完成

| 已经完成 | 接手时沿用的内容 |
|---|---|
| 冻结 198 张、162 款商品 | 公开图 150 张，实拍 48 张。保留分区、来源、遮罩和测试锁，不用重新搜图、拍照或抽样 |
| R0 单人 50 次提交 | 手工 10 张、通用预标纠错 10 张只用于计时。24 张人工复核训练图和 6 张独立验证图已有正式标签，不要重标 |
| R0 检测与识别各 300 步 | [验证](../../results/checks/r0_20261224.json)读对 12/18 行。P95 为 221.87 ms，目标 500 ms。[上线](../../results/checks/r0_service_20261224.json)和[首次反馈回流](../../results/checks/r0_loop_20261224.json)已验收。直接复用两个模型、阈值与准入记录 |
| R1 已推理并完成两遍筛查 | 40 张首遍和 40 张规则复看已封存。两支各选 20 张，重合 13 张，只做 27 份精标。不要再执行 R1 的 `prepare`、`freeze`、盲审或另行建单 |
| R1 有 81 行可编辑草稿 | 三行分别是能量、蛋白质、钠。AI 已核验坐标和字段，仍需本人对照照片逐行签收。接手人用自己的代号，一次只在一台机器操作 |

训练目录保留 R0 原提交 `35597ee727a8d4f9c8b42d99889b2c9c5bce4f83`。正式训练会核对 Git 历史、配置和基线摘要。不要把训练目录切换到 `main`。交接工具和文档在 `main`，两边分开运行。

## 第一次在自己电脑上恢复

使用 macOS 或 Linux 的 Bash。Windows 使用 WSL2，在 WSL 用户目录下操作。准备 Git、Python 3.10–3.12、venv、pip 和浏览器。推荐本机 Python 3.12，云端 GPU 使用 Python 3.10。磁盘至少要容纳原包、工作目录、临时快照和两套 Python 环境。

1. 登录有仓库权限的 GitHub 账号，打开[交接 Release](https://github.com/SuHonghao/NutriLoop/releases/tag/handoff-r1-20261224)。新建单独的工作文件夹，在其下建 `nl-assets`。先把下表前四个 ZIP 放入其中，保持原名，**不用解压**。
2. 用完整 Git 历史取得本次代码。任选一条路径。私有仓库登录不便时，直接使用 Release 的 `NutriLoop-main.bundle`。GitHub 自动生成的 Source code ZIP 不带训练所需的提交历史。

```bash
# 在新建工作文件夹内执行，二选一
git clone --branch main https://github.com/SuHonghao/NutriLoop.git NutriLoop
# 或把 Release 的 bundle 也下载到 nl-assets，在同级执行
# git clone --branch main nl-assets/NutriLoop-main.bundle NutriLoop
cd NutriLoop
bash tools/start_handoff.sh local
```

3. 看到“R0 官方初始材料、训练、准入与回流通过”和“平台与图片服务核验通过，已完成 0/27”后继续。初始化不会开始计时。首次安装依赖需要联网，私有 ZIP 和标注只在本机读取。已有记录时会显示实际进度。若从 bundle 克隆，`origin` 指向本地文件，后续要向 GitHub 推送时可运行 `git remote set-url origin https://github.com/SuHonghao/NutriLoop.git`。

| 附件 | 用途 | 下载时点 |
|---|---|---|
| [NL-initial.zip](https://github.com/SuHonghao/NutriLoop/releases/download/handoff-r1-20261224/NL-initial.zip) | 两套官方初始权重、PaddleOCR 源码、架构、字典与许可 | 首次，两端 |
| [NL-baseline.zip](https://github.com/SuHonghao/NutriLoop/releases/download/handoff-r1-20261224/NL-baseline.zip) | 已训 R0 权重、训练配置和日志、固定验证 6 张及真值、分区、阈值、签收与回流记录 | 首次，两端 |
| [NL-R0.zip](https://github.com/SuHonghao/NutriLoop/releases/download/handoff-r1-20261224/NL-R0.zip) | R0 正式 24 图、72 行、快照及精简裁定。恢复器从快照还原对应脱敏整图 | 首次，两端 |
| [NL-R1.zip](https://github.com/SuHonghao/NutriLoop/releases/download/handoff-r1-20261224/NL-R1.zip) | 40 张候选图、模型原预测、两遍判断、选样、27 张草稿和筛查补充记录 | 首次，两端 |
| `NL-R2.zip`、`NL-R3.zip` | 后两轮各 40 张脱敏候选图 | 各自在上一轮双支验证后，按手册恢复 |
| `NL-locked_test.zip` | 48 张脱敏实拍图，尚无真值 | R3 完成后独立标注，封存评测前不做模型试读 |
| `NutriLoop-R0-verified.zip` | 独立查看权重和静态核验，可选。正式训练目录已包含完整 R0 | 仅查看基线时 |
| `NutriLoop-evidence.zip` | 组内报告工作稿和实验依据 | 写报告时 |

在附件页下载 bundle 时可同时下载同名的 .sha256 文件。在 `nl-assets` 中执行 `shasum -a 256 -c NutriLoop-main.bundle.sha256` 或 `sha256sum -c NutriLoop-main.bundle.sha256`。

前四包的大小、SHA-256 和文件数见[机器校验清单](../../results/checks/handoff_assets.json)。恢复器自动检查摘要、路径、版本和配额。其余分区按 [continue.md](continue.md) 的时点用 `--part` 恢复。私有附件中的冻结清单保留签收来源和操作者信息。不要公开转发，不要把本机账号、令牌、数据库、私有导出或数据包提交到 Git。

### 本机目录约定

| 工作文件夹里的位置 | 内容 |
|---|---|
| `NutriLoop/` | 当前 main 及 `.venv`，以下命令默认从此处运行 |
| `nl-assets/` | 从 Release 下载的原包 |
| `nl-app/` | 固定提交的正式工作树，工具会创建。训练脚本从这里运行 |
| `nl-ls/` | 独立的 Label Studio 1.23.2 环境，仅本机需要 |
| `nl-review-R1/` | 本机本轮专用账号、提交凭据、计时、平台状态和最终导出。保留在个人受保护目录 |
| `nl-ready-R1/` | 本轮核准后才生成的发布增量 |

## 从第 1 张继续

```bash
.venv/bin/python -B tools/review_round.py --root ../nl-app --round R1 \
  --review-dir ../nl-review-R1 --label-studio ../nl-ls/bin/label-studio --serve
```

在本机打开 [复核页](http://127.0.0.1:18766/review/)，保持终端运行。输入自己的固定代号，逐张操作。

1. 放大核对表头、行名、含量、单位及右侧 NRV%。选中一行再拖动可重新画框，文本可以直接修改。行框从行名覆盖到百分比。检查倾斜或弯曲包装上的邻行干扰。
2. 点击“原始预测框”可对照模型原稿。主错因针对原始预测，沿用首遍判断，多项时按下拉列表顺序预填，可更正。F201 包装表头为每 100 毫升，首遍选成每 100 克，复算不改变选样。首遍判断原样保留。
3. 三行分别勾选，修改后需重勾。点击提交即签收这一张。提交后由程序回读平台记录。断点续审时继续用同一条命令、同一目录和代号。已提交的照片会跳过，中断的当前照片重新核对。若提示提交状态不明，保留整个目录，先重启核对，避免重复提交。
4. 最后一张完成后，检查 `../nl-review-R1/receipt.json` 与 `exports/` 下两份导出及各自的摘要。已有另一人开始本轮精标时，由同一人在原目录完成本轮并交付增量，避免在两处各审一遍。

## 核验并发布本轮

先执行第一条。未完成时退出码为 2，继续复核。退出码为 1 时检查报错。通过后再在全新目录发布并合入本机正式树。

```bash
.venv/bin/python -B tools/publish_round.py --root ../nl-app --round R1 --review-dir ../nl-review-R1
.venv/bin/python -B tools/publish_round.py --root ../nl-app --round R1 --review-dir ../nl-review-R1 --publish-to ../nl-ready-R1
.venv/bin/python -B tools/handoff.py merge --root ../nl-app --source ../nl-ready-R1
```

核对 `../nl-ready-R1/publish.json`、两支 `manifest.json` 和 `../nl-app/data_assets/selections/R1_labor.json`。每支均为 44 张、132 行。精标总用时按 27 张去重，筛查工时另列。发布成功后直接使用这个增量，已有同名目录时不要再次发布。

## 在自己的课程账号上恢复

登录[课程 CloudStudio](https://cloudstudio.net/a/39421925908107264/learn)。使用自己的持久工作空间。以下示例在空的 `/workspace/nl-team` 工作文件夹中运行。若平台的持久目录不同，两处改用实际目录即可。不要复用旧账号中的路径或令牌。

```bash
mkdir -p /workspace/nl-team/nl-assets
cd /workspace/nl-team
```

把上述四个 ZIP 和 `NutriLoop-main.bundle` 上传到课程端 `nl-assets`，保持原样。若已经通过完整 Git 克隆取得项目，可跳过克隆。云端普通工具也使用独立环境，GPU 环境在下一个手册中单独安装。

```bash
git clone --branch main nl-assets/NutriLoop-main.bundle NutriLoop
cd NutriLoop
bash tools/start_handoff.sh cloud
git -C ../nl-app rev-parse HEAD
```

结果应为 `35597ee727a8d4f9c8b42d99889b2c9c5bce4f83`。两端都恢复成功后，**继续 [R1 增量上传、课程 GPU 训练、R2/R3 和终局](continue.md)**。两支都从同一官方初始权重开始，保留 R0 作为已完成的共同基线。正式 GPU 只在课程端运行，等待人工操作或整理报告时停止计费实例。

### 恢复与交付检查

- 本机或云端重开后在 `NutriLoop/` 执行 `.venv/bin/python -B tools/handoff.py verify --root ../nl-app`。已验证的正式目录继续使用。不得删除原模型登记、伪造云端变量或用空目录替换中断的复核进度。
- 上传中断时先核对文件大小与摘要。目标存在差异时保留现有成果，在全新工作文件夹复原。遇到 `18766` 或 `8087` 端口占用先检查原复核窗口。Windows 在 WSL 内安装 Python 和 Git，浏览器访问同一本机地址，勿把服务绑定公共网络。
- 按轮保存实际代码提交、标注回执、两支快照、双向传输包及摘要和课程运行日志。记录换人、换机与环境变化。复核用本人代号，历史贡献保持原样。
- [报告工作说明](../report_handoff.md)和[证据清单](../evidence.md)列出已实测指标、局限和待补数据。课程提交前，分别检查报告正文、个人首页、源码、结果可复现性和答辩材料。
