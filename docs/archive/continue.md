# 单人续跑手册

从[交接首页](handoff.md)完成两端初始化、本机 R1 复核、签收、发布和合并后开始。**已完成的 R0 训练与验证、首轮联调、R1 两遍筛查都保留。** 不再执行 R0 训练、阈值校准、R1 抽样或首次反馈建单。

| 阶段 | 本机 | 课程端 |
|---|---|---|
| R1 | 已有 27 张草稿，签收后发送增量 | 每支 44 图、132 行。完成两支验证及部署决定后，准备 R2 |
| R2 | 接回 R1 结果和 R2 预测。两遍筛查，精标并集、发布 | 每支 64 图、192 行。完成验证及部署决定后，准备 R3 |
| R3 | 接回 R2 结果和 R3 预测。两遍筛查，精标并集、发布 | 每支 84 图、252 行。验证后回传 R3 结果 |
| 终局 | 独立标注并封存 48 图、144 行实拍真值 | 导出 ONNX，锁定版本，统一评测、历史重放、归档 |

**路径约定**　两端命令都用 Bash。每个命令块默认从 `NutriLoop` 仓库根目录开始，旁边有 `../nl-app` 和 `../nl-assets`。Windows 使用 WSL2 的 Linux 文件系统。不要把 Mac 的虚拟环境、工作树指针或账号文件复制到新机器。正式实验树必须保持干净并固定在 `35597ee727a8d4f9c8b42d99889b2c9c5bce4f83`。服务和交接工具从 `NutriLoop` 启动，正式训练脚本从 `nl-app` 启动。

**交接纪律**　每次只让一台机器写同一份进度。本机负责人工记录、选样冻结、快照和真值。课程端负责训练、验证、部署状态和下一轮推理。传输前暂停并行写入。将 ZIP 通过课程私有文件区传到对方的 `NutriLoop` 上一级，不要解压。收件时粘贴发件终端显示的 64 位 SHA-256。相同内容可重复导入，有冲突先保留原件。需要更新的旧模型账本会备份到接收端 `nl-app/scratch/transfer-history/`。

## 1　发送已发布的本轮材料

**本机**先设置当前轮次。在后两轮把 `RD=R1` 改成 `RD=R2` 或 `RD=R3`。每次新开终端都要设置。

```bash
RD=R1
.venv/bin/python tools/transfer_round.py pack --root ../nl-app --round "$RD" --direction up --file "../$RD-up.zip"
```

把生成的 `R1-up.zip` 等上传到自己的[课程 CloudStudio](https://cloudstudio.net/courses/36835559150264320) 私有工作空间。包内有本轮判断、裁定、行图、标签、工时和锁。整图在课程端从同一批脱敏 PNG 按摘要还原。首次使用先按交接首页在课程端建立独立工作树并恢复基线。

**课程端**设置相同轮次，接收本次增量。

```bash
RD=R1
read -r -p '输入本机输出的 SHA-256 ' UP_SHA
.venv/bin/python tools/transfer_round.py apply --root ../nl-app --round "$RD" --direction up --file "../$RD-up.zip" --sha256 "$UP_SHA"
```

## 2　在新课程空间安装环境

本项目的训练入口检查 CloudStudio 预置空间信息、Linux 和 CUDA。队员用自己的电脑登录课程账号即可操作。普通本地 Python 或家用显卡无法通过该入口。准备 Linux x86_64、glibc ≥ 2.28、Python 3.10、带 NVIDIA 显卡的实例，优先选单卡 T4。确认实例额度和磁盘余量。

以下只在首次建环境时执行。已有 `runtime/cloud310` 且准备成功可跳过。启动器检查显卡、安装依赖、复核已恢复的官方初始权重及字典、执行合成前向。安装依赖需要网络。

```bash
(
  set -e
  cd ../nl-app
  python3.10 -m scripts.cloud_bootstrap
  python3.10 -m scripts.cloud_bootstrap --prepare
  source scripts/activate_cloud.sh
  python -m pip check
  python -m scripts.cloud_prepare check
  python -m scripts.cloud_prepare probe
)
```

应有 `nl-app/reports/cloud/prepared_*.json`。若缺 Python、驱动、cuDNN 或 CUDA 会话，先看[云环境手册](../cloud.md#02-新空间使用当前仓库重建)。不要填造平台标识。不要重跑旧版试训。后面所有 GPU 命令都在同一个课程 Bash 会话执行，重开后先运行下方设置。

```bash
RD=R1
MAIN="$(pwd -P)"
APP="$(cd ../nl-app && pwd -P)"
unset NUTRILOOP_ALLOW_TRAIN PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
(cd "$APP" && git rev-parse HEAD && git status --porcelain)
```

预期只输出固定提交号，后面没有工作区变更。运行时环境和权重不提交到 Git。下面各块用子 shell 激活 GPU 环境，执行完仍回到 `NutriLoop`。

## 3　训练两支并验证

**课程端**在新一轮第一次开训前运行两项只读检查。检查会实际加载初始模型并做前向。核对输出中的提交、图数、行数、GPU 和 `manifest_sha256`。一个分支失败先排查，不要只训练另一支填表。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.train_baseline_and_round --round "${RD}_feedback" --check-only
  python -m scripts.train_baseline_and_round --round "${RD}_random" --check-only
)
```

两支都通过后才执行下块，**会消耗课程 GPU 机时**。每个分支都从已锁定的官方初始权重开始，各自继承前轮同名分支的数据。检测和识别各更新 300 步。始终保持原配置，不把 R0 的微调权重用作本轮初始权重。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  NUTRILOOP_ALLOW_TRAIN=cloudstudio python -u -m scripts.train_baseline_and_round --round "${RD}_feedback"
  NUTRILOOP_ALLOW_TRAIN=cloudstudio python -u -m scripts.train_baseline_and_round --round "${RD}_random"
)
```

**中断续接**　先核对 `registry/model_registry.json` 的版本及 `artifacts/models/<版本>/` 下的权重、训练配置、环境和日志。已登记版本会拒绝重复预检与训练。若只有一支完成，跳过其检查和训练，只运行另一支相应的两行命令。若仅有目录、尚未登记，先确认进程已结束，保留日志，将未完成的目录整体移到独立的 `reports/interrupted/` 时间戳子目录，排除故障后仅重跑未登记分支。

**验证**　两支都登记后执行一次。重启时只补缺少有效验证记录的分支。若反馈版被拒绝，命令会返回 2，仍须看接下来的账本检查。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.gatekeeper --version "${RD}_random"
  python -m scripts.gatekeeper --version "${RD}_feedback" || test "$?" -eq 2
  python - "$RD" <<'PY'
import sys
from pathlib import Path
from scripts.eval_io import read, run_identity
from scripts.train_baseline_and_round import verify_run
history = read(Path("registry/gate_history.json"))
for arm in ("random", "feedback"):
    name = sys.argv[1] + "_" + arm
    record = verify_run(Path.cwd(), name)
    latest = next(row for row in reversed(history) if row["version"] == name)
    result = latest.get("validation", {})
    print(name, latest["passed"], latest["reasons"], result)
    if result.get("total") != 18 or result.get("identity") != run_identity(record):
        raise SystemExit("未形成完整的固定验证记录，请排查后只补该项验证")
PY
)
```

- 随机版只记录离线结果，正常情况下 `passed` 为假。缺少 `validation` 或身份不符都说明本次验证没有完成。
- 反馈版只有在同环境、健康检查通过、正确行数不降、漏检数不增、预热 3 次后单图 P95 ≤ 500 ms 时才可能获准。正确和漏检都持平时，体积或 P95 还要至少下降 5%。保留 R0 的检测阈值 0.05 和识别阈值 0.90。
- 新空间 Python 补丁版本、系统、显卡、驱动、包版本等可能与 R0 不同。若账本说明环境变化，保留实际差异与本次验证，沿用上一个稳定版本。不要改部署环境字段来通过检查。后续所有模型在同一环境做终局比较。

## 4　处理上线决定

**反馈版未获准**或验证通过但切换失败，保留旧稳定版。若已批准且尚未生效，才运行下方切换。先停用同一工作树旧的工作台进程。示例只在课程端回环地址临时启动私有工作台，使用一次性管理密钥，载入候选、检查训练侧图片、更新指针后退出。不要直接写 `deployment_state.json`。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  cd "$MAIN"
  unset LS_URL LS_PROJECT_ID LS_TOKEN LS_AUTH
  python - "$APP" "${RD}_feedback" <<'PY'
import os, secrets, socket, subprocess, sys, time
from pathlib import Path
import requests
from scripts.eval_io import read
root, version = Path(sys.argv[1]), sys.argv[2]
state = root / "registry/deployment_state.json"
if read(state)["current"] == version:
    raise SystemExit("本轮反馈版已生效，跳过切换")
key = secrets.token_urlsafe(36)
session = requests.Session()
session.trust_env = False
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = f"http://127.0.0.1:{port}/api/"
with subprocess.Popen([sys.executable, "-m", "frontend.app", "--root", str(root),
                       "--host", "127.0.0.1", "--port", port],
                      env=dict(os.environ, NUTRILOOP_ADMIN_KEY=key)) as server:
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise SystemExit("服务启动失败，检查私有端口及当前权重")
            try:
                status = session.get(url+"status", timeout=3).json()
                break
            except requests.ConnectionError:
                time.sleep(1)
        else:
            raise SystemExit("等待服务超时")
        if status["demo"] or status["version"] != read(state)["current"]:
            raise SystemExit("服务身份异常")
        response = session.post(url+"models/switch", json={"version": version},
                                headers={"X-Admin-Key": key}, timeout=180)
        response.raise_for_status()
        if session.get(url+"status", timeout=10).json()["version"] != version or read(state)["current"] != version:
            raise SystemExit("请核对部署回执")
        print("已验证部署", version)
    finally:
        server.terminate()
PY
)
```

若 API 请求超时，先读回部署状态再做决定。需要恢复常驻工作台或执行回滚时见[服务手册](../service.md)。后续推理会重新加载实际生效的原生版本。每一轮记录实际部署版本、判定理由、GPU 型号和机时。

## 5　回传结果并准备下一轮

**课程端**的 `RD` 仍为刚完成的轮次。R1 后准备 R2，R2 后准备 R3。先从私有附件下载对应的 `NL-R2.zip` 或 `NL-R3.zip` 到两端的 `nl-assets`。R3 完成后跳过下一轮推理，先回传结果再导出 ONNX。

```bash
(
  set -e
  case "$RD" in
    R1) NEXT=R2 ;;
    R2) NEXT=R3 ;;
    R3) NEXT= ;;
    *) exit 1 ;;
  esac
  if test -n "$NEXT"; then
    .venv/bin/python tools/handoff.py restore --root "$APP" --assets ../nl-assets --part "$NEXT"
    (
      cd "$APP"
      source scripts/activate_cloud.sh
      python -m scripts.select_round --round "$NEXT" --mode prepare
    )
  fi
  .venv/bin/python tools/transfer_round.py pack --root "$APP" --round "$RD" --direction down --file "../$RD-down.zip"
)
```

`prepare` 先从每对封存一张随机样本，再由线上模型对当轮 40 张做推理。只看程序的数量与版本回执。不要提前展开预测文件、名单、置信度、规则或参考答案。回传包带本轮的模型文件、账本、部署决定，以及下一轮已有的随机名单与原预测。将 ZIP 下载到本机，核对摘要和课程端持久存储后停止闲置 GPU。

**本机**在 `NutriLoop` 内操作。设 `RD` 为刚完成的轮次，导入与它同名的回传包。

```bash
RD=R1
read -r -p '输入课程端输出的 SHA-256 ' DOWN_SHA
.venv/bin/python tools/transfer_round.py apply --root ../nl-app --round "$RD" --direction down --file "../$RD-down.zip" --sha256 "$DOWN_SHA"
```

R3 已回传时直接去第 6 节。R1 回传后设 `RD=R2`，R2 回传后设 `RD=R3`。本机必须先收到上一轮验证记录，才可恢复下一轮分区。

```bash
RD=R2
.venv/bin/python tools/handoff.py restore --root ../nl-app --assets ../nl-assets --part "$RD"
.venv/bin/python -m frontend.blind --root ../nl-app --round "$RD" --host 127.0.0.1 --port 8091
```

打开[本机盲审页](http://127.0.0.1:8091/)。单人依次完成 40 张初判和 40 张规则复看（**R2、R3 请全程纯人工独立盲审，勿再咨询外部 AI，以免影响人工反馈归因说服力**）。首遍看原图与预测，按实际表头选择计量基准，逐行登记主要错误。提交后初判锁定。第二遍只确认规则。计时从图片就绪开始，刷新或中断不消除已用时间。看到“本轮盲审完成”后在终端按 Ctrl+C。

```bash
.venv/bin/python -m scripts.select_round --root ../nl-app --round "$RD" --mode freeze
.venv/bin/python tools/review_round.py --root ../nl-app --round "$RD" --review-dir "../nl-review-$RD" --label-studio ../nl-ls/bin/label-studio --serve
```

核对回执中的并集张数，每轮范围为 20 至 40 张。精标页使用原模型输出作起点。多框取其中一个作为可编辑初稿，仍需切换查看全部原始框。漏框手工补画，行名、数值、单位、百分比逐项核对。只交一次并集，两个分支共享交集的人工标注。中断时用原代号、原目录和同一命令继续。全部签收后执行下列命令。核验未通过时先解决提示的问题，不要新建任务覆盖原项目。

```bash
(
  set -e
  .venv/bin/python tools/publish_round.py --root ../nl-app --round "$RD" --review-dir "../nl-review-$RD"
  .venv/bin/python tools/publish_round.py --root ../nl-app --round "$RD" --review-dir "../nl-review-$RD" --publish-to "../nl-ready-$RD"
  .venv/bin/python tools/handoff.py merge --root ../nl-app --source "../nl-ready-$RD"
)
```

发布后回到第 1 节，将两端的 `RD` 都改为当前新轮次。已有发布目录时先核对其中的 `publish.json`，直接恢复或合并原增量。R2 与 R3 分别完成一次。

## 6　轻量化、测试真值和终局

先确认已验证的七套原生模型为 R0、R1 至 R3 各两支，R3 回传完成。开始此阶段后不再根据测试图片或结果调整模型、规则、阈值或选择版本。

**课程端**在原环境导出稳定版 ONNX，并在固定验证集上比较。成功后核对 `reports/onnx/` 下的文件。FP32 是封存必需项，FP16 失败时保留 `fp16_error`，不要将失败的转换写成通过。保持线上指针指向稳定原生版。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.export_and_bench_onnx
)
```

**两端**将 `NL-locked_test.zip` 下载到各自的 `nl-assets`。在两端分别执行下列恢复命令，只核对文件和锁，不用图片试读。

```bash
.venv/bin/python tools/handoff.py restore --root ../nl-app --assets ../nl-assets --part locked_test
```

**本机**在独立目录标注 12 款商品、每款清晰/斜拍/反光/弱光各一张。页面不提供任何模型答案。照原图画三行、逐字转录，按真实复核人登记。若同一人兼任训练和测试标注，在报告说明。封存前确认 48 张已全部提交，封存后不再改动。

```bash
.venv/bin/python tools/review_round.py --root ../nl-app --round locked_test --review-dir ../nl-review-test --label-studio ../nl-ls/bin/label-studio --serve
```

完成后关闭页面和复核服务，再执行下块。只需封存一次。

```bash
(
  set -e
  .venv/bin/python tools/review_round.py --root ../nl-app --round locked_test --review-dir ../nl-review-test --seal-test
  .venv/bin/python tools/transfer_round.py pack --root ../nl-app --round locked_test --direction up --file ../test-up.zip
)
```

**课程端**接收刚上传的真值包，传输工具仅按摘要核对真值字节，正式评测脚本在终局封存后才解析测试真值。先冻结并核对输出中的版本列表。

```bash
read -r -p '输入本机真值包 SHA-256 ' TEST_SHA
(
  set -e
  .venv/bin/python tools/transfer_round.py apply --root "$APP" --round locked_test --direction up --file ../test-up.zip --sha256 "$TEST_SHA"
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.final_eval_and_reproduce --mode freeze
)
```

核对 `registry/final_freeze.json` 与摘要。七套原生加稳定版 FP32 共 8 套，若 FP16 已登记则为 9 套。封存只执行一次。之后在同一实例、同一环境统一评测。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.final_eval_and_reproduce --mode final_eval
)
```

- 已经有 `reports/final/started.json`、还没有 `ledger.json` 时，先排查中断原因。仅在同一环境、封存摘要未变时，用 `--mode final_eval --resume` 替换上一行模式。保留已评版本，禁止删账本重试。
- 已有 `ledger.json` 时评测完成。每套结果分母均为 144 行。按[评测手册](../eval.md)核对图表、配对差异、消融和输出身份。需要历史复核，运行下块加载已归档权重，不会训练。

```bash
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.final_eval_and_reproduce --version R2_feedback --mode replay_eval
)
```

重放写入 `reports/reproduction/`，核对原始预测、指标、耗时及环境差异。原方案中的 `full_retrain` 是单独耗费 GPU 的复现实验，接手和历史重放都不需要。若课程另要求实测，从[历史复现说明](../eval.md#4-历史重放与独立重训)执行独立版本，单列成本，不替换原记录。

## 7　收尾与交付

1. 以 `reports/final/ledger.json` 和逐版本文件为准。在 `NutriLoop` 根目录额外执行 `.venv/bin/python -m scripts.eval_report --root ../nl-app`，补充生成 `reports/final_supplement/tradeoff.svg`（精度—时延—体积权衡图）与 `source_audit.csv`（每轮物理来源与回流通道审计表）。用 `metrics.csv` 汇总检测 mAP、给定真值框的 OCR、整图端到端、主错因和 NRV% 消融。用 `comparisons.csv` 与 `groups.csv` 逐轮报告反馈减随机的行数、百分点及拍摄条件。结合 `product_sensitivity.csv` 说明对单个商品的敏感性。用 `lightweight.csv` 对比稳定组合和 ONNX 的体积、P95 与正确行数。没有增益也如实写。
2. 汇总 `data_assets/selections/R*_labor.json` 的 `screening_s` 和 `union_s`。两支分别列出各自耗时，总工时按并集去重。保留原 R0 单人计时对照、R1 首遍 7 张咨询记录和表头差异说明。若换人，注明各阶段操作人与日期。
3. 在私有空间备份固定提交、官方初始材料、各轮分区与快照、标注与选样锁、全部权重与日志、部署与验证记录、终局账本、图表、机时、历史重放回执。保留本机 `nl-review-*` 和各轮增量。先核验备份可读取，再停用 GPU。勿把令牌、实例数据库或测试图加入源码。
4. 参照[证据与 AI 协作清单](../evidence.md)完成方法、替代方案、实验、讨论、真实贡献与参考文献。以当前课程通知核对答题纸、学号、至少 2,000 字中文正文、最多 20 页、独立电子首页、完整电子和纸质报告、注释源码及可现场重放的私有材料。演示使用内置示例或独立练习图。
