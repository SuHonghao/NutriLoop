# Label Studio 标注与回流

> 12 月 24 日换机接手请先读[交接步骤](archive/handoff.md)和[训练与终局](archive/continue.md)。R0 已完成，R1 已筛查并选样。下文保留原流程供查阅。

> **配套 OFF 扩充版**请先读[新版分组与操作规程](off_matched.md)。采用数据包中的 198 行登记表，24 款单图冷启动，固定验证 6 张，三轮各 40 款同基准两两分组，每组每分支选一张，每支累计 24、44、64、84 张。锁定测试 12 款各 4 张。旧版 150 行采集表、同款三选一和每轮加 8 张仅供原方案使用。候选图不可提前试读。

下列步骤在团队私有环境中执行。服务端只调用 Label Studio 的 HTTP API。图片通过独立的只读服务提供，原始照片目录及 Label Studio 内部数据库均不对接。正式任务仅使用已按[采集与分区说明](data.md)冻结的脱敏整图。

## 本批采用单人标注

在本机验收目录双击 `启动单人标注.command`，详见同目录 `单人标注说明.md`。工具位于组内 `work/solo/`，通过本机 Label Studio 1.23.2 公开 API 导入、提交和导出，首次创建后复用专用实例。当前流程没有向甲乙双人项目添加数据。

先完成原排程甲的 10 张纯手工、10 张通用 OCR 纠错，分别按 30 行计漏标率。再独立标注 6 张验证图。最后复核全部 24 张训练图的 AI 修订预标，核对无误后逐图提交。计时首稿和预测均不直接入训。发布前自动在临时目录校验 142 份文件。只有本人确认发布才生成正式快照、固定验证标签及单人实测统计。两组图片不同，固定顺序和同人复核会影响解释。

下文保留双人设计、通用接口和后续回流说明。双人首稿导入、交叉计时及双人发布命令不适用于本次单人流程。两种方案使用相同的冻结分区与训练格式。

## 原双人首稿交接存档

**12 月 24 日已完成本机首稿导入，待开始人工标注。** 已在 Label Studio 1.23.2 建立 3 个独立组织，甲、乙和独立验证各有单独账号。甲乙各 2 个项目，验证 1 个项目，共计 46 项任务。先在 Django 进程内按角色登录并核对项目列表和签名图片，再经本机回环接口复查 5 个项目、46 个任务和 46 次签名取图。三个入口均已实测登录页、图片服务和正常退出。端口已关闭，尚未启动计时，人工提交 0 份。[冻结与任务核验摘要](../results/checks/freeze_20261224.json)

本批与冻结后的 24 张 R0、6 张固定验证图及 40 项计时分配一致。沿用已有的 5 个项目，请勿重建、重复导入或重跑预标注。

1. 汇总人在组内 `NutriLoop_198张验收` 目录依次打开 `启动标注_甲.command`、`启动标注_乙.command`、`启动标注_独立验证.command`。每次只运行一个入口，服务仅监听本机回环地址，标注平台使用 8085 端口，图片服务使用 9091 端口。
2. 使用独立浏览器窗口登录当前角色，核对项目列表。甲乙先开启对应计时再做首稿。独立验证项目不带预测。标注期间保留终端窗口。
3. 提交并退出网页登录后，回到终端按回车核对进度并关闭服务。待退出后再切换角色。账号、签名链接和导出文件均留在组内。

12 月 23 日在临时 Label Studio 1.23.2 实例中创建 8 个项目。20 张 R0 计时图每张交给两人各做一稿，另加 6 张无预测验证图，共 **26 张不同图片、46 个任务**。有任务的批次分别导入两次，核对后任务数不变，46 次签名取图均通过检查。临时实例已经停止，人工提交数为 0。[联调回执](../results/checks/label_studio_public_20261223.json)和[首稿工具检查](../results/checks/draft_checks_20261223.json)仅记录准备情况。

| 批次 | 甲 | 乙 |
|---|---|---|
| A | A1 手工 10 张 | A2 辅助 10 张，原始预测 28 行 |
| B | B1 辅助 10 张，原始预测 25 行 | B2 手工 10 张 |

辅助项目使用云端通用 PP-OCRv4。原始 53 行包含待纠正的错误，不能据此计算准确率。机器用时共 11.705 秒，首张含初始化。另记每人实际标注和等待时间。手工项目、独立验证项目均不加载预测。

### 另起独立环境复跑首稿准备

以下命令只适用于从组内包另建环境。已完成首稿导入的本机可跳过。

**已拿到组内包的汇总人**将 `公开图与双人计时.zip` 和 `首稿接入.zip` 解压，令 `study/`、`pool/`、`handoff/` 与仓库并排。在 macOS 或 Linux 的仓库根目录，用项目环境执行以下命令。可先用隔离的脱敏副本做独立首稿。

```bash
python -B ../handoff/prepare.py
python -B ../handoff/prepare.py serve
```

这两条命令只准备任务和提供只读图片。按第 1 节设置正式使用的私有实例和各项目权限，再按组内 `study/00_首稿交接.md` 分角色导入、核对和导出。不要重复执行第 2、3 节中生成同批首稿或重跑 OCR 的命令。两台设备使用受控内网转发。验证批次开始前，停止原图片服务，运行 `python -B ../handoff/prepare.py serve --group val_fixed`。

分区冻结后，在仓库根目录执行 `python ../study/首稿准备.py verify`。逐图摘要和分组一致后才能沿用提前完成的首稿，差异项先暂停、复核。所有独立首稿留存后，再进入第 3 节的正式裁定与[统计流程](data.md)。凭据、签名链接、导入文件、预测和原始导出仅限组内保管。

## 1. 建立独立项目

有 Docker 的主机可使用以下样例。容器只将 8085 端口映射到主机回环地址。第一次启动时在浏览器打开 [标注平台](http://127.0.0.1:8085)，建立管理员账号。记录实际镜像摘要，正式实验时用 `LS_IMAGE` 固定镜像。已有独立平台时可沿用它的内网 HTTPS 地址。

```bash
docker compose -f configs/label_studio.compose.yml up -d
docker compose -f configs/label_studio.compose.yml images
export LS_URL=http://127.0.0.1:8085
export LS_AUTH=PAT
export LS_ASSET_BASE=http://127.0.0.1:9091
```

通过环境密钥管理器为 `LS_TOKEN` 注入本次使用的凭据，为 `LS_ASSET_KEY` 注入至少 32 字节随机值。每个执行导入和图片服务的进程使用相同图片密钥，切换密钥后旧签名链接失效。避免将私有目录、导入 JSON 和接口凭据提交到 Git。按[官方凭据说明](https://labelstud.io/guide/access_tokens)，个人访问令牌使用 `LS_AUTH=PAT` 由客户端换取临时令牌。旧式令牌使用 `LS_AUTH=Token`，已有短期访问令牌使用 `LS_AUTH=Bearer`。

为 R0 裁定、固定验证、锁定测试、线上反馈分别建项目。两人计时另建四个首稿项目，每名标注员的纯手工与纠错分别隔离。标注员只访问分给自己的首稿。推荐采用下方 1.1 批量初始化。若选择手动逐项创建，可参考本例并记录每次返回的编号。两种方式任选一种。

```bash
python -m scripts.ls_api_client create --title NutriLoop-R0
```

在后续操作前把 `LS_PROJECT_ID` 设为当前项目返回的正整数。线上服务进程始终指定反馈项目编号。不要把评测、计时或日常报错任务导入同一个项目。模板 `configs/label_studio.xml` 关闭旋转，目标行区域 id 关联矩形框与一条文本。

### 1.1 一次建立八个空项目

在团队自己的标注环境中设置 `LS_URL`、`LS_AUTH`、`LS_TOKEN` 后运行。第一行只打印计划，不连接远端。第二行才通过[项目列表](https://api.labelstud.io/api-reference/api-reference/projects/list)和[项目创建](https://api.labelstud.io/api-reference/api-reference/projects/create)接口建立空项目，保存项目编号与摘要。只由一名管理员运行。

```bash
python -m scripts.ls_projects --prefix NutriLoop
python -m scripts.ls_projects --prefix NutriLoop --apply --out registry/ls_projects.json
```

同一站点、项目名前缀与模板可复跑。程序会核对项目说明、模板和编号，遇到无关同名项目、已冻结的项目编号改变或模板不同就停止。若已有手动建立的同名项目，请继续使用原项目，或为新实验使用另一前缀和独立清单文件。这个步骤只创建空项目，不上传照片，不关联用户，也不会自动限制成员访问。按平台支持的权限分配成员。首稿、裁定和测试的权限不能混用，若平台无法隔离则使用分开的私有实例。

| 标识 | 用途 |
|---|---|
| `R0` | 24 张初始训练图的裁定 |
| `val_fixed` | 6 张验证图的独立真值 |
| `locked_test` | 48 张测试图的独立真值 |
| `feedback` | 线上报错及每轮入选并集 |
| `A1_manual`、`A2_assisted` | A 批 10 张，成员 1 手工、成员 2 纠错 |
| `B1_assisted`、`B2_manual` | B 批 10 张，成员 1 纠错、成员 2 手工 |

### 1.2 仅用合成图复跑联调

该命令不需要已有标注账号，使用项目的 Python 环境执行。另为官方 Label Studio 准备独立环境。示例适用于 macOS 和 Linux，所有端口临时分配且只监听本机回环地址。请从项目根目录执行。

```bash
python3.12 -m venv runtime/ls-sandbox
runtime/ls-sandbox/bin/python -m pip install label-studio==1.23.2
python -m scripts.ls_live_check --executable runtime/ls-sandbox/bin/label-studio --work scratch/ls-preview --out reports/ls-live-check.json
```

复跑时输出文件须用新的名称。脚本用独立临时目录、独立账号和随机凭据，禁用遥测与版本查询。接口测试会创建样例项目，两次提交同一条任务，核对原始预测、图片、像素坐标、模拟纠错后的三行文本、再导出及八项目初始化的幂等性。最后关闭临时服务并删除临时实例。报告不保留凭据或任务内容，只有样例图片摘要、检查计数和模拟纠错示例。它验证公开接口兼容性，正式课程还需用真实上传、用户反馈、标注员复核和正式模型另做联调。

## 2. 启动只读图片服务与冷启动 OCR

在独立终端运行图片服务。当前页面浏览器必须能访问 `LS_ASSET_BASE` 对应端口。示例假定浏览器和服务在同一机器，分处两地时请使用受控的内网转发，并确保浏览器访问的协议与站点一致。不要使用公开文件目录。

```bash
python -m ml_backend.server --mode assets --split R0_train
```

另一个终端在具备 PaddleOCR 依赖及通用模型的环境中启动冷启动服务，仅运行推理。若容器需经宿主机网桥访问，给 `--host` 指定主机可被容器访问的私有网卡地址，并限制 9090 端口只允许标注容器连接。默认绑定 127.0.0.1，仅支持同网络空间访问。命令中的 `ML_BIND` 和 `ML_URL` 分别是服务监听地址及容器能访问的完整服务地址。

```bash
python -m ml_backend.server --mode ml --split R0_train --host "${ML_BIND:?请指定私有监听地址}"
python -m scripts.ls_api_client attach --url "${ML_URL:?请指定容器可访问的地址}"
```

第二条为独立终端执行的一次性挂载，针对 R0 预标注项目。按[容器网络说明](https://labelstud.io/guide/ml)检查 `http://host.docker.internal:9090` 在实际容器内是否可达。服务提供 `GET /health`、`POST /setup` 和 `POST /predict`，只读取已登记的 R0 图片，拒绝外部 URL、未登记图、纯手工首稿和测试图。服务没有训练接口。正式导入时已经随任务传入历史预测，避免重复执行批量预测。

## 3. 先计时，再独立裁定

先在[数据说明](data.md)中生成计时计划。以下命令以标注员 1 的 A 批纯手工项目为例。对其余三项按表替换 `--worker`、`--mode`、文件名和项目编号。每次 `prepare` 只生成本地导入文件，`import` 才发往当前配置的标注服务。

```bash
python -m scripts.ls_api_client prepare --split R0_train --study scratch/study --worker 1 --mode manual --out scratch/A1-in.json
python -m scripts.ls_api_client import --file scratch/A1-in.json
python -m scripts.ls_api_client status --file scratch/A1-in.json
python -m scripts.ls_api_client export --out scratch/A1-first.json
```

用 `ls_api_client prepare` 生成纠错项目和 R0 正式项目时还会写出同名 `.timing.json` 文件，逐图记录通用 OCR 预计算耗时。首次调用可能包含模型初始化。标注员表格中的 `wait_seconds` 只记录操作时真实等待预标注的时间，已提前算好的任务可以填 0，离线计算时间另报。

| 批次 | 标注员 | 模式 | 是否包含预测 |
|---|---|---|---|
| A | 1 | manual | 否 |
| A | 2 | assisted | 是 |
| B | 1 | assisted | 是 |
| B | 2 | manual | 否 |

`export` 在首次提交完成后执行，留存四份独立 JSON，供 `scripts.annotation_study --drafts` 汇总。纯手工项目和评测项目不挂载 ML Backend。两个标注员均完成后，切到独立、空白的 R0 裁定项目。以下命令用通用 OCR 生成 24 张正式任务。如有隔离预标注包，可改用第 3.1 节的生成与导入命令，两种方式只选一种。

```bash
python -m scripts.ls_api_client prepare --split R0_train --out scratch/R0-in.json
python -m scripts.ls_api_client import --file scratch/R0-in.json
python -m scripts.ls_api_client status --file scratch/R0-in.json
```

打开一条任务核实整图可见，矩形、转录和缺行符合当时识别结果。核实真实标注时，每张图恰好保留能量、蛋白质、钠三个完整行框，按原图抄写整行。人工裁定完成后运行下列命令，填写 `scratch/R0.csv` 后按[复核说明](data.md)发布训练快照。

```bash
python -m scripts.ls_api_client export --out scratch/R0.json
```

### 3.1 用隔离预标注辅助 R0 裁定

四个计时项目都不得查看隔离预标注。辅助组只用计时流程自带的通用 OCR。两人完成 20 张图共 40 份首稿后，保留 `scratch/study/plan.json`、`scratch/{A1,A2,B1,B2}-first.json` 及各自的 `.sha256`。本批 R0 和验证参考同包保管，请也先按第 4 节独立导出验证首稿。完成后再解压到仓库外。下例的 `../private/r0` 指向包内 `R0_隔离预标注` 目录，可换成实际路径。将只读图片服务切回 `R0_train`，沿用图片服务的 `LS_ASSET_BASE` 和 `LS_ASSET_KEY`，将 `LS_PROJECT_ID` 切到独立裁定项目。

```bash
python -m scripts.prefill_r0 --reference-dir ../private/r0
python -m scripts.ls_api_client import --file scratch/R0-prefill.json
python -m scripts.ls_api_client status --file scratch/R0-prefill.json
```

第一条命令先校验四组首稿，再核对来源、`r0_prelabel` 和图片摘要，仅在本地生成预测任务。可在该命令末尾加 `--edited ../private/edited.json` 使用复核页导出的修订草稿。换图或遮罩影响行框时，按提示人工补全。已在正式项目导入过任务时不要重复建单。逐图裁定、提交后按上节导出 `scratch/R0.json`。R0 快照发布后，工具停止生成任务。

## 4. 独立评测与后续回流

- 验证集与测试集各切换独立项目、独立导入输出文件。停止先前的图片服务，用 `--mode assets --split val_fixed` 或 `--mode assets --split locked_test` 重启。相应的 `prepare --split` 也换成同名分区。此时任务无预标注，人工独立核对完成后按[数据说明](data.md)冻结。冻结文件一经生成，图片服务拒绝继续读取对应分区。停止临时服务，并限制标注项目与导出文件访问权限。
- 线上报错和三轮入选并集由在线服务通过同一套客户端投递。线上 URL 由 `NUTRILOOP_PUBLIC_URL` 提供，须能在标注浏览器打开。导出后只将本轮入选并集的独立任务用于正式复核。保留主项目完整原始 JSON 供审计。按 `image_id` 和部署时的 `external_id` 核对候选并集，日常报错或其他版本记录不得混入。
- 对账使用[项目导入接口](https://api.labelstud.io/api-reference/api-reference/projects/import-tasks)和[分页任务列表](https://api.labelstud.io/api-reference/api-reference/tasks/list)。只有外部任务、脱敏图片引用、模型版本、区域、框与文本核验一致才算成功。整图漏检时仍须有该版本对应的空结果。外部项目中存在重复编号或内容漂移时先人工核对。
- 批量导入超时后先用 `status` 查询，再用原始文件重跑 `import`。已写入 `registry/ls_attempts/` 的请求只对账，不自动重投。若明确确认外部导入失败且没有遗留任务，先备份对应失败条目的尝试记录和摘要，再将它们移出该目录，仅补交未创建的任务。线上队列的补偿由服务端负责。

停止标注容器可用 `docker compose -f configs/label_studio.compose.yml stop`，项目数据保留在专用卷。容器配置参考[官方安装说明](https://labelstud.io/guide/install)。

### 固定验证集独立提交后的差异对照

验证项目不得载入预测。先独立提交 6 张图，执行第一条导出并保留同名摘要。确认四个计时项目也已导出首稿后，再打开组内对照包，在验证真值冻结前执行第二条。`../private/validation` 指向包内 `验证集_独立首稿后对照` 目录，`--photos` 使用冻结分区时的正式登记表。

```bash
python -m scripts.ls_api_client export --out scratch/val-first.json
python -m scripts.compare_val --reference-dir ../private/validation --tasks scratch/val-first.json --photos ../dataset/ready.csv --out scratch/val-diff.csv
```

对照表仅用于定位转录、计量基准和行框差异。人工回看原图裁定后另存正式导出，再按数据说明冻结。工具不回写标注，不计模型分数，不处理测试集，冻结后拒绝运行。私有目录、标注导出和对照表均不得提交到 Git。

### 按首次联调和当轮并集筛选

在反馈项目中，先找到首次联调任务的 `data.external_id`，对应 R0 训练侧脱敏图摘要加 `_R0`。以下示例中的 `LOOP_EXTERNAL_ID` 指该字段原值。

```bash
python -m scripts.ls_api_client export --external-id "${LOOP_EXTERNAL_ID:?请指定首次联调编号}" --out scratch/loop.json
python -m scripts.export_snapshot approve --tasks scratch/loop.json --decisions scratch/loop.csv
python -m scripts.queue_ops loop --task scratch/loop.json
```

每轮冻结并集后，先补建回流任务。人工标注完成后导出本轮入选并集。导出命令会复验条目数、图像编号和原始模型预测，排除其他轮次与日常报错。将下例中的 `R1` 替换为实际轮次。复核登记和按分支发布的后续操作见[训练快照说明](data.md)。

```bash
python -m scripts.queue_ops union --round R1
python -m scripts.queue_ops status
python -m scripts.ls_api_client export --round R1 --out scratch/R1-union.json
```
