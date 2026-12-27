# CloudStudio 双模型实验手册

> 12 月 24 日换机接手请先读[交接步骤](archive/handoff.md)和[训练与终局](archive/continue.md)。R0 已完成，R1 已筛查并选样。下文保留原流程供查阅。

> **配套 OFF 扩充版**请先读[新版分组与操作规程](off_matched.md)。采用数据包中的 198 行登记表，24 款单图冷启动，固定验证 6 张，三轮各 40 款同基准两两分组，每组每分支选一张，每支累计 24、44、64、84 张。锁定测试 12 款各 4 张。旧版 150 行采集表、同款三选一和每轮加 8 张仅供原方案使用。候选图不可提前试读。

## 0. 课程 T4 上的实际进度

### 12 月 23 日晚 · 公开图隔离试训

上海时间 22:24:31 至 22:26:40，课程 CloudStudio Tesla T4 完成 `AI_R0_PILOT`。训练代码来自 [`0fbda8c`](https://github.com/SuHonghao/NutriLoop/commit/0fbda8c3130cb6082bb5ef4fffa208ad701f5e6b)。输入仅含 24 张 R0 公开图的 72 行 AI 草稿。另用 6 张固定验证图做初测，未拟合阈值。三轮候选和实拍测试图均未使用。已取回权重与日志，实例已停止。

| 模型 | 步数 | 批量 | 训练耗时 | 前 20 步平均损失 | 末 20 步平均损失 |
|---|---:|---:|---:|---:|---:|
| YOLOv8n 检测 | 300 | 4 | 47.992 秒 | 7.4049 | 1.8416 |
| PP-OCRv4 识别 | 300 | 8 | 66.677 秒 | 1.0601 | 0.007332 |

[云端试训回执](../results/checks/cloud_pilot_20261223.json)保留输入、配置、日志和两个权重的摘要。两路均有非零参数变化，权重已在云端重载。已核对 600 条逐步损失。两图纵轴不同，分别查看各自的变化。

![检测和识别各 300 步的损失及最近 20 步均值](../results/checks/cloud_pilot_loss_20261223.svg)

**6 张公开验证图的诊断结果**仅与 AI 草稿比对，尚无独立人工裁定。检测 mAP@0.50 为 61.51%。以同类框交并比至少 0.5 为准，能量命中 5/6，蛋白质 4/6，钠 3/6。

- 用参考框裁行后，OCR 归一化匹配 18/18 行。此流程跳过了检测。
- 从整图开始，定位且含量、单位和百分比均匹配的有 **8/18 行（44.44%）**。其余 10 行按首要错误分为漏框 4、框错行 2、百分比错 2、数字错 1、单位错 1。检测另有 6 个误检框，与错误行分开计数。
- 建议人工裁定时优先检查钠行、相邻行边界和百分比列。正式 R0 须完成数据冻结和真值裁定，从原始预训练权重开始，另存训练、验证、准入与部署记录。试训不计入七套正式版本。

### 早期合成单步检查

**2026 年 12 月 23 日已在课程 CloudStudio 的同一台 T4 上完成两次合成单步验证。** [首份回执](../results/checks/cloud_smoke_20261223.json)对应应用提交 `0fbda8c3130cb6082bb5ef4fffa208ad701f5e6b`，由当时的独立脚本 `../smoke.py` 生成。首次完成于上海时间 20:13:48，第二次于 20:20:12 在新 Bash 进程中复验。原空间中两份回执均保存在 `app/reports/cloud/`，第二份为 `smoke_0751786b7050436aab1a955bc6064205.json`。仓库保留首份已核对的回执，SHA-256 为 `8d58ec77c5f9438dea94b731dd6eb44014862c2c9ebcc98d41520351b0aa77f8`。

| 检查 | YOLOv8n 检测 | PP-OCRv4 识别 |
|---|---:|---:|
| 合成批量 / 更新步数 | 4 / 1 | 8 / 1 |
| 单步损失 | 14.761522 | 1.095479 |
| 抽查骨干权重最大绝对变化 | 0.000500083 | 0.0000500083 |
| 重载后前向输出形状 | 1 × 7 × 8400 | 1 × 40 × 6625 |

- 当时的环境为 Tesla T4 15,360 MiB、Python 3.10.19、PyTorch 2.3.1+cu118、torchvision 0.18.1+cu118、PaddlePaddle GPU 2.6.2、PaddleOCR 2.8.1、ONNX Runtime GPU 1.18.0。已通过依赖检查、CUDA 会话、初始材料校验和双模型前向。
- 单步验证调用项目训练函数，在合成输入上各执行一次 AdamW 更新，检查损失和权重变化，再从临时权重推理及解码。只保留回执，不登记模型。正式图片未参与本次验证。正式 R0 与三轮对照的指标仍待实测。
- **版本差异**。本次整合将单步验证移入 `scripts/cloud_smoke.py`，并让仓库的自动安装与激活脚本共用动态库处理逻辑。原云端回执只证明上表中的实测版本。整合版已做离线测试，尚未在全新 GPU 实例上复跑。

### 0.1 优先使用现有课程空间

从[课程主页](https://cloudstudio.net/courses/36835559150264320)进入「模型训练可视化 · SwanLab」应用，启动 GPU 后在 Bash 终端执行。原空间的虚拟环境位于 `off20/runtime310`，项目同级的 `gpu-libs` 中已配置无版本后缀的 cuDNN 库别名。

```bash
cd /workspace/NutriLoop-prep1223/off20/app
source ../activate.sh
git rev-parse HEAD
python -m pip check
python -m scripts.cloud_prepare check
python -m scripts.cloud_prepare probe
```

这些命令不启动训练。如确需复验原部署的合成单步，在上面的目录与已激活的终端单独执行下列命令。原空间的 `../verify.sh` 也会启动单步训练。

```bash
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -u ../smoke.py
```

### 0.2 新空间使用当前仓库重建

仅在课程 CloudStudio 的 Linux x86_64 GPU 工作空间执行。使用带 Python 3.10 的镜像或准备独立解释器。从干净 Git 仓库根目录运行，保留 Git 元数据。若已持有 `NutriLoop_SEED.zip`，先将其放在仓库的上一级。没有材料包时，省略 `--bundle ../NutriLoop_SEED.zip`，脚本将从上游联网获取初始材料。两种方式首次安装 Python 依赖都需要联网。

```bash
python3.10 -m scripts.cloud_bootstrap
python3.10 -m scripts.cloud_bootstrap --prepare --bundle ../NutriLoop_SEED.zip
source scripts/activate_cloud.sh
git rev-parse HEAD
```

第一条检查预置空间标识、Python、驱动、显卡、glibc 和磁盘。第二条创建项目独立环境 `runtime/cloud310`，分开安装 CUDA 轮包与普通依赖，检查 pip、两套框架及 ONNX Runtime 的实际 CUDA 会话，校验材料并执行双模型前向。成功后生成 `reports/cloud/prepared_*.json`。已完成自动准备时跳过第 1 节的手动安装。

Paddle 曾因只有 `libcudnn.so.8` 而无法加载 `libcudnn.so`。本版在首次 GPU 检查前以及每次激活时，在仓库内 `runtime/gpu-libs/` 为 NVIDIA 轮包生成相对软链接，当前进程优先使用该目录和虚拟环境内的配套库。不会修改系统 CUDA。若已有不同链接或不兼容的主版本，换用空目录建立干净环境。后续打开终端只需回到仓库根目录并执行 `source scripts/activate_cloud.sh`。

### 0.3 可选的合成单步验证（当前仓库）

在新环境完成第 0.2 节后，如需验证权重更新与回读，单独授权本次命令。禁止在本机运行训练或伪造云端标识。

```bash
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.cloud_smoke
```

仅当两个模型的损失有限、抽查权重均改变且重载后前向与解码成功时，才写入 `reports/cloud/smoke_*.json`，状态为 `SYNTHETIC_GPU_STEP_OK`。合成验证不需要正式图片或 R0 快照。完成后留存实际提交号、回执和机时记录，停止闲置算力。正式实验按第 2 节的前置条件单独启动。

源码固定到 [PaddleOCR 2172c14](https://github.com/PaddlePaddle/PaddleOCR/tree/2172c14bf65ceacf37a839ebbe61117a6339a865)。在线模式校验上游 Git 提交，携带模式按 `configs/cloud_assets.json` 校验相同提交的 291 个源文件、字典和配置。权重保留官方原始字节。摘要和许可见材料包内的 `ORIGINS.json`、`ULTRALYTICS_LICENSE` 和 `vendor/PaddleOCR/LICENSE`。源码与模型请在课程团队内按上游授权使用。

## 1. 手动安装与检查环境

参考组合为 Linux x86_64、glibc ≥ 2.28、Python 3.10、CUDA 11.8 和 cuDNN 8。先核实驱动、容器内 CUDA 运行库和显存。

[PyTorch 配套表](https://pytorch.org/get-started/previous-versions/) 对应 torch 2.3.1 与 torchvision 0.18.1。[Paddle GPU 包索引](https://www.paddlepaddle.org.cn/packages/stable/cu118/paddlepaddle-gpu/) 提供 2.6.2 的 cp310 Linux 版，[Paddle 安装说明](https://www.paddlepaddle.org.cn/documentation/docs/zh/2.6/install/pip/linux-pip.html) 对应 CUDA 11.8 与 cuDNN 8.6。[ONNX Runtime 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) 中 1.18.x 的 PyPI 包支持 CUDA 11.8 和 cuDNN 8，[1.18.0 轮包](https://pypi.org/project/onnxruntime-gpu/1.18.0/#files) 要求 glibc 2.28 或以上。如果镜像不同，应根据实际设备调整 GPU 包，在 R0 前固化版本。不要在已用于其他课程的 Python 环境直接升级依赖。

```bash
nvidia-smi
getconf GNU_LIBC_VERSION
python3.10 -m venv runtime/cloud310
source runtime/cloud310/bin/activate
python -m pip install "pip>=24,<26" "setuptools<81" wheel
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1+cu118 torchvision==0.18.1+cu118
python -m pip install --no-deps https://paddle-whl.cdn.bcebos.com/stable/cu118/paddlepaddle-gpu/paddlepaddle_gpu-2.6.2-cp310-cp310-linux_x86_64.whl
python -m pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 paddlepaddle-gpu==2.6.2 -r requirements.txt -r requirements-cloud.txt
source scripts/activate_cloud.sh
python -m pip check
python -m scripts.cloud_prepare check
python -m scripts.cloud_prepare fetch
```

- 启动检查读取 [CloudStudio 预置空间变量](https://cloud.tencent.com/document/product/1039/131933) 和两套 GPU 框架报告的设备。官方示例中 `X_IDE_SPACE_HOST` 为裸域名 `cloudstudio.club`，区域变量 `X_IDE_SPACE_REGION` 与空间标识 `X_IDE_SPACE_KEY` 分开提供。遇到本机、标识缺失、无 CUDA 或训练开关关闭会停止。不要手工填造平台变量。该检查旨在防止误启动，无法提供硬件身份认证。
- 下载阶段从 [Ultralytics 官方发布页](https://github.com/ultralytics/assets/releases/tag/v8.3.0) 获取 YOLOv8n，从 [PaddleOCR 官方列表](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.8/doc/doc_ch/models_list.md) 获取中文 PP-OCRv4 训练参数，并检出 [PaddleOCR 2.8 源码](https://github.com/PaddlePaddle/PaddleOCR/tree/release/2.8)。从 `ch_PP-OCRv4_rec_train.tar` 提取 [学生模型 student.pdparams](https://github.com/PaddlePaddle/PaddleOCR/discussions/12419)。只提取该文件，找不到唯一匹配项就停止。网络受限时可在云端按 `configs/training.json` 的路径备好对应官方材料。
- 首次下载时检查来源、权重文件、字典与控制台摘要，保留上游 Git 提交。只加载可信模型。随后执行下方锁定命令。首次登记的 SHA-256 只用于检查后续文件是否变化。锁定后保留 `vendor/PaddleOCR` 的已核实版本，禁止后续分支自行更换权重或字典。

```bash
python -m scripts.cloud_prepare lock
python -m scripts.cloud_prepare probe
git status --short
git rev-parse HEAD
```

项目须有可追溯的 Git 提交。若通过 ZIP 导入，请先在云端为源码建立本地 Git 仓库并提交代码。检查忽略规则覆盖 `runtime/`、`pretrained/`、`vendor/`、`data_assets/`、`registry/`、`artifacts/` 和 `reports/`。提交前确认未包含密钥、照片或模型文件。训练时项目工作树须干净，上游 PaddleOCR 须通过提交或逐文件摘要核验。

## 2. R0

完成图片隔离、外部标注、两人首稿计时、人工复核和快照导出后再开始。R0 应有 24 张训练图和 72 张行图，固定验证真值与锁定测试真值分开保存。以下预检校验环境、配额、锁和词典，并用一张训练图和一张行图分别做前向检查，全程不更新权重。

```bash
python -m scripts.train_baseline_and_round --round R0 --check-only
```

在 R0 前写定 `configs/training.json` 的预算。初始配置给 YOLO 和 OCR 各 300 次更新，批量分别为 4、8。这是建议超参数，未根据实测效果调优。两套训练都使用恒定学习率的 AdamW、独立固定随机种子和小幅透视及亮度扰动，不做翻转。检测按三类重新建头并迁移形状兼容的参数。识别使用 [PP-OCRv4 结构](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.8/configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml) 的骨干、CTC 编码器与 CTC 识别头，训练和部署共用这一路径。初始权重要逐项匹配 [骨干网络](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.8/ppocr/modeling/architectures/base_model.py) 的 `backbone.*` 与 [多头模块](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.8/ppocr/modeling/heads/rec_multi_head.py) 的 `head.ctc_encoder.*`、`head.ctc_head.*`。参数名或维度不匹配时在前向检查阶段停止。辅助 NRTR 头不参与训练或推理。[上游 SVTR 的 use_guide](https://github.com/PaddlePaddle/PaddleOCR/blob/2172c14bf65ceacf37a839ebbe61117a6339a865/ppocr/modeling/necks/rnn.py#L215-L224) 会截断 CTC 路径到骨干的梯度，因此单头训练统一关闭该开关，并在第一次反传后核对骨干确有梯度。每个批次恰做一次优化器更新。每个分支均重新加载官方初始权重。

在首次验证前，根据产品需求约定 P95 上限，单位为毫秒。下列 `P95_LIMIT_MS` 是环境变量，先填写约定上限。训练许可仅在单条命令的进程内生效。

```bash
read -r -p '预先约定的 P95 上限（毫秒） ' P95_LIMIT_MS
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.train_baseline_and_round --round R0
python -m scripts.gatekeeper --mode calibrate --p95-limit-ms "$P95_LIMIT_MS"
python -m scripts.gatekeeper --version R0
```

R0 权重登记后仍需通过门禁并在服务端切换。校准只用 R0 训练侧开发样本，校准阈值不能替代独立测试结果。完成一次“上传、报错、建单、人工核实、导出”联调，再进入首轮选样。

## 3. R1、R2、R3 各自执行

每轮先盲抽并封存随机名单，再收集真实反馈，冻结反馈名单后人工复核并集。分别导出当轮两份快照。下例仅执行 R1，另外两轮按同样流程，在各自完成选样和复核后替换轮次。

```bash
python -m scripts.train_baseline_and_round --round R1_feedback --check-only
python -m scripts.train_baseline_and_round --round R1_random --check-only
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.train_baseline_and_round --round R1_feedback
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.train_baseline_and_round --round R1_random
python -m scripts.gatekeeper --version R1_random
python -m scripts.gatekeeper --version R1_feedback
```

随机分支只入评测账本。反馈分支若未通过验证，保留当前稳定版用于下一轮。通过验证的分支仍须服务端完成加载、健康检查与切换。未完成的训练目录留存原始日志，查明失败原因并另行归档后再重试，避免覆盖证据。若 R0 后修改了训练代码或配置，则须按新实验重新建组，不能把不同条件的结果直接归于选样策略。

## 4. 导出、封存与历史复现

```bash
python -m scripts.export_and_bench_onnx
python -m scripts.final_eval_and_reproduce --mode freeze
python -m scripts.final_eval_and_reproduce --mode final_eval
python -m scripts.final_eval_and_reproduce --version R2_feedback --mode replay_eval
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.final_eval_and_reproduce --version R2_feedback --mode full_retrain
```

逐条检查结果后再前进。导出取当前已获批准的稳定原生版。默认导出 ONNX FP32 并尝试 FP16，统一使用验证图与真实裁图检查两个网络，同机比较文件体积、正确行数、漏检、中位耗时和 P95。低精度转换失败时在 `reports/onnx/` 保存错误原因，检查后决定是否继续。导出版本自动调用门禁，未主动替换线上模型。项目采用 FP16，不执行 INT8 校准。

终局封存要求完整的七套原生模型以及稳定版的 FP32 对照，所有版本都需有验证记录。权重、实际环境、损失和训练配置在 `artifacts/models/<版本>/`，版本映射在 `registry/model_registry.json`。历史复现需保留对应数据快照、名单和分区锁、初始权重、原始 Git 提交、部署及评测记录。重训会消耗额外云端机时，独立保存输出和实测环境，保留原历史版本。
