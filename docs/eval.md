# 上线准入、锁定评测和历史核对

以下命令在 NutriLoop 根目录、已安装模型推理环境的 CloudStudio 实例上运行。真实训练只允许使用课程 CloudStudio。代码测试只在临时目录使用虚构真值、预测和推理替身。

## 1. 用 R0 训练集校准提醒阈值

先在团队内约定用户可接受的单图 P95 毫秒上限，将该数值填入环境变量 `P95_LIMIT_MS`。确认 R0 已登记且尚未启动 R1 选样。命令只读取已复核的 24 张训练图及其真值。

```bash
python -m scripts.gatekeeper --mode calibrate --p95-limit-ms "${P95_LIMIT_MS:?请先设定时延上限}"
python -m scripts.gatekeeper --version R0
```

在定位正确且检测与识别置信度齐备的行上，按两个阈值各 0.05 至 0.95、步长 0.05 搜索。低置信度视为要求复核，以对读错行的 F1 为目标，并列时优先减少误报。若所有匹配行都读对或都读错，无法从开发数据估计分类界限，改用各自第 10 百分位并记录 `p10_one_class`。零匹配则终止，先排查基线。训练侧校准可能偏乐观，终局消融需在独立测试商品上报告。

`registry/thresholds.json` 和 `registry/eval_policy.json` 固定阈值、规则摘要、预热次数、P95 上限及校准方法。两份文件都有同名 `.sha256` 旁证。摘要用于核对误改，不能代替平台权限管理。R0 审核通过后，在服务端执行版本切换并验收反馈闭环，之后才启动 R1。

## 2. 每轮训练后登记验证指标

```bash
python -m scripts.gatekeeper --version R1_random
python -m scripts.gatekeeper --version R1_feedback
```

后续轮次按实际进度换为 R2 或 R3。随机分支只记离线结果。所有审核都保留在 `registry/gate_history.json`，包括未达标和加载错误。每轮查看新的 `passed` 与 `reasons`。若未批准，保持当前版本，用当前线上模型生成下一轮预测。已批准的模型经服务端加载与健康检查成功后才切换。不能直接修改 `deployment_state.json` 让版本生效。

门禁只比较 `val_fixed` 的 6 张图、18 行，同设备同环境，正确行数不降、漏检不增、健康检查通过、P95 不超过预设上限。正确及漏检持平时，额外要求 P95 或总体积至少降低 5%。这是本实现为“明确收益”选择的决策界限。六张图的 P95 按最近秩计算，数值等于最慢一张，应同时查看中位数和单图记录。

## 3. 封存与一次性开封

检查 7 套原生组合全部完成验证，当前稳定版已导出并验证 ONNX FP32。若已生成 FP16，也一同纳入。先停止修改模型、配置、分区和代码，再运行以下命令。

```bash
python -m scripts.final_eval_and_reproduce --mode freeze
python -m scripts.final_eval_and_reproduce --mode final_eval
```

首条命令只读取测试分区锁和真值摘要文件，封存版本、三元组、后端、权重、规则、输入尺寸、阈值与评测代码摘要。终局命令复验后才打开 12 款商品的 48 张图和真值。正常完成后拒绝再次执行。若中途异常，在原设备、原环境与原封存条件下使用 `--mode final_eval --resume`，保留已归档版本并复查摘要。测试集不参与选样、准入和校准。

| 目录 `reports/final/` 内的结果 | 读取方式 |
|---|---|
| `ledger.json`、各版本 JSON 与独立摘要 | 版本间差异、逐图预测、真值框 OCR、主错因及所有错因、实测时延和环境 |
| `metrics.csv`、`accuracy.svg`、`errors.svg` | 端到端、分项指标、NRV% 消融和主错因分布 |
| `groups.csv`、`comparisons.csv`、`paired.svg` | 分商品与条件的结果、同轮反馈组减随机组、同分支每新增 8 张的变化 |
| `lightweight.csv` | 同一稳定组合的原生、FP32 及已成功导出的 FP16 对比 |

每张图在 RGB 输入后开始计时，覆盖模型预处理、推理、裁行、识别、字段解析与规则检查。批量为 1，每个模型使用相同的预热次数。排除读盘、模型加载和真值框单独识别。文件体积采用两个权重文件的字节总数除以 1,000,000。云端解读请求的耗时、超时和回退在服务侧单独统计。

检测在统一置信度底线及 NMS 后评测。同图同类按照检测置信度从高到低贪心匹配，IoU 至少 0.5。重复命中计入误检并单列。每类 AP 为全点插值 P-R 曲线积分，mAP 是三类 AP 的平均值，均按 0 至 1 保存。独立 OCR 使用人工真值框裁图，按 Unicode NFKC 归一化后去空白，保留大小写、小数位及单位写法。端到端统计要求定位通过、统一单位后的含量相等、单位合法且印制 NRV% 一致。未匹配行计失败。主错因按漏框、框错行、数字错、单位错、百分比错依次取第一个。

消融沿用同一批原始预测，只开关差值核验。零值冲突、低置信度、缺项等保持不变。`review_off/on` 是关闭和开启时提醒的行数，`extra_true/extra_false` 是新增的真错误和误报，`missed` 是开启全部提醒后仍未发现的错误行。这里不能据此断言某一种选样规则导致训练提升。

## 4. 历史重放与独立重训

```bash
python -m scripts.final_eval_and_reproduce --version R2_feedback --mode replay_eval
```

重放核验三元组及真值锁，加载归档权重，逐图比对预测和分项指标，保留新的计时。只有正式评测完成后才允许重放。以下命令涉及实际训练耗费，只在课程 CloudStudio 的 GPU 工作空间内执行，并须具备同一历史 Git 提交、原始配置、初始权重、训练快照和额外机时。

```bash
NUTRILOOP_ALLOW_TRAIN=cloudstudio python -m scripts.final_eval_and_reproduce --version R2_feedback --mode full_retrain
```

重训入口先检查 CloudStudio 环境，再调用与基线相同的受限训练函数，独立注册新版本。两种核对均写入 `reports/reproduction/` 下带唯一标识的 JSON，保留本次实测总耗时、设备环境、正确行数差、端到端百分点差、mAP 差、整行识别差及 P95 差。历史测试结果不随重放更新。
