# CloudStudio 双模型实验手册

> **配套 OFF 扩充版**请先读[新版分组与操作规程](off_matched.md)。采用数据包中的 198 行登记表，24 款单图冷启动，固定验证 6 张，三轮各 40 款同基准两两分组，每组每分支选一张，每支累计 24、44、64、84 张。锁定测试 12 款各 4 张。旧版 150 行采集表、同款三选一和每轮加 8 张仅供原方案使用。候选图不可提前试读。

以下命令都在课程的 **CloudStudio GPU 工作空间** 中、从项目根目录执行。实验机时按平台实际扣费核对。默认不启动任何训练。已在 SwanLab 章节读到 Tesla T4、15,360 MiB、glibc 2.39、系统 CUDA 12.2 和 Python 3.11.1，并在独立目录建立 Python 3.10.19 环境。首次尝试仅使用 CUDA 索引安装时缺少 flit_core。现将专用轮包与通用依赖分开安装，并在当前虚拟环境优先查找 torch 的配套动态库。修订后的完整安装、GPU 前向、训练与精度仍待验证。课程默认终端是 zsh，下文含 read -p 的命令请在 bash 中执行。

## 0. 本次课程启动入口

从项目根目录运行。先切到课程的 GPU 实例，选带 Python 3.10 的 Linux x86_64 镜像。把与这份项目代码配套的 `NutriLoop_SEED.zip` 放在项目目录外的上一级，无须解压。已有项目仓库应保留 Git 元数据。直接上传解压版时，在录入首批数据前用仅含项目源文件的干净目录建立本地 Git 提交，避免误收入权重、照片与身份信息。准备步骤本身无需提交。

```bash
python3.10 -m scripts.cloud_bootstrap
python3.10 -m scripts.cloud_bootstrap --prepare --bundle ../NutriLoop_SEED.zip
source scripts/activate_cloud.sh
```

第一条用标准库检查平台预置标识、Python、驱动、显卡、glibc 和磁盘，省略 `--prepare` 不安装任何包。第二条在本项目 `runtime/cloud310` 创建隔离环境，使用 [PyTorch 官方 CUDA 11.8 源](https://pytorch.org/get-started/previous-versions/) 和 [Paddle CUDA 11.8 轮包](https://www.paddlepaddle.org.cn/packages/stable/cu118/paddlepaddle-gpu/) 安装固定版本，检查 pip 依赖、两套框架的 GPU 可见性及 [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 的实际会话。随后验证并恢复初始材料、写版本锁，用两张纯色输入分别进行一次检测与识别前向检查。全程不调用优化器，也不接触训练、验证或测试照片。通过后在 `reports/cloud/` 生成时间戳记录。

材料包解决了代码、字典与权重来源问题。首次安装 Python 依赖仍需联网。重试同一命令会复用已有虚拟环境和摘要一致的材料，原锁不匹配时停止。若已完成安装仅需重测，激活环境后执行 `python -m scripts.cloud_prepare check` 和 `python -m scripts.cloud_prepare probe`。有完整网络且未携带材料包时，省略 `--bundle ../NutriLoop_SEED.zip` 可从上游取回材料。自动入口已经完成下方第 1 节的初始化，无需再创建第二套环境。

源码固定到 [PaddleOCR 2172c14](https://github.com/PaddlePaddle/PaddleOCR/tree/2172c14bf65ceacf37a839ebbe61117a6339a865)。在线模式校验上游 Git 提交，携带模式按 `configs/cloud_assets.json` 校验相同提交的 291 个源文件、字典和配置。权重保留官方原始字节。摘要和许可见材料包内的 `ORIGINS.json`、`ULTRALYTICS_LICENSE` 和 `vendor/PaddleOCR/LICENSE`。源码与模型请在课程团队内按上游授权使用。

## 1. 手动安装与检查环境

参考组合为 Linux x86_64、glibc ≥ 2.28、Python 3.10、CUDA 11.8 和 cuDNN 8。先核实驱动、容器内 CUDA 运行库和显存。

[PyTorch 配套表](https://pytorch.org/get-started/previous-versions/) 对应 torch 2.3.1 与 torchvision 0.18.1。[Paddle GPU 包索引](https://www.paddlepaddle.org.cn/packages/stable/cu118/paddlepaddle-gpu/) 提供 2.6.2 的 cp310 Linux 版，[Paddle 安装说明](https://www.paddlepaddle.org.cn/documentation/docs/zh/2.6/install/pip/linux-pip.html) 对应 CUDA 11.8 与 cuDNN 8.6。[ONNX Runtime 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) 中 1.18.x 的 PyPI 包支持 CUDA 11.8 和 cuDNN 8，[1.18.0 轮包](https://pypi.org/project/onnxruntime-gpu/1.18.0/#files) 要求 glibc 2.28 或以上。如果镜像不同，应根据实际设备调整 GPU 包，在 R0 前固化版本。不要在已用于其他课程的 Python 环境直接升级依赖。

```bash
nvidia-smi
getconf GNU_LIBC_VERSION
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1+cu118 torchvision==0.18.1+cu118
python -m pip install --no-deps https://paddle-whl.cdn.bcebos.com/stable/cu118/paddlepaddle-gpu/paddlepaddle_gpu-2.6.2-cp310-cp310-linux_x86_64.whl
python -m pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 paddlepaddle-gpu==2.6.2 -r requirements.txt -r requirements-cloud.txt
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip check
python -m scripts.cloud_prepare check
python -m scripts.cloud_prepare fetch
```

- 启动检查读取 [CloudStudio 预置空间变量](https://cloud.tencent.com/document/product/1039/131933) 和两套 GPU 框架报告的设备。官方示例中 `X_IDE_SPACE_HOST` 为裸域名 `cloudstudio.club`，区域变量 `X_IDE_SPACE_REGION` 与空间标识 `X_IDE_SPACE_KEY` 分开提供。遇到本机、标识缺失、无 CUDA 或训练开关关闭会停止。不要手工填造平台变量。该检查旨在防止误启动，无法提供硬件身份认证。
- 下载阶段从 [Ultralytics 官方发布页](https://github.com/ultralytics/assets/releases/tag/v8.3.0) 获取 YOLOv8n，从 [PaddleOCR 官方列表](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.8/doc/doc_ch/models_list.md) 获取中文 PP-OCRv4 训练参数，并检出 [PaddleOCR 2.8 源码](https://github.com/PaddlePaddle/PaddleOCR/tree/release/2.8)。从 `ch_PP-OCRv4_rec_train.tar` 提取 [学生模型 student.pdparams](https://github.com/PaddlePaddle/PaddleOCR/discussions/12419)。只提取该文件，找不到唯一匹配项就停止。网络受限时可在云端按 `configs/training.json` 的路径备好对应官方材料。
- 首次下载时检查来源、权重文件、字典与控制台摘要，保留上游 Git 提交。只加载可信模型。随后执行下方锁定命令。首次登记的 SHA-256 只用于检查后续文件是否变化。锁定后保留 `vendor/PaddleOCR` 的已核实版本，禁止后续分支自行更换权重或字典。

```bash
python -m scripts.cloud_prepare lock
git status --short
git rev-parse HEAD
```

项目须有可追溯的 Git 提交。若通过 ZIP 导入，请先在云端为源码建立本地 Git 仓库并提交代码。检查忽略规则覆盖 `.venv/`、`pretrained/`、`vendor/`、`data_assets/`、`registry/`、`artifacts/` 和 `reports/`。提交前确认未包含密钥、照片或模型文件。训练时项目工作树须干净，上游 PaddleOCR 须通过提交或逐文件摘要核验。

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
