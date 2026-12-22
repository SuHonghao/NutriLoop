# 试用、正式上线与首次回流

## 两种运行方式

- 采集前使用 `python -m frontend.app --demo --trial-ocr --port 8765`。示例误读和通用 OCR 试读是两个独立入口。切换试读后会对同一张示例图重新执行前向推理。用户照片不会被拿去训练。演示库只在本机。默认保存在本项目的 runtime/demo/ 目录，已加入 Git 忽略清单。
- 正式服务在 CloudStudio 私有工作空间运行，用 `python -m frontend.app --port 8080`。预先在该终端配置已建立的反馈项目及管理密钥。使用单个服务进程，固定访问地址与目录。请保留私有访问控制，避免暴露管理端口、图片链接和任务号。

| 环境变量 | 用途 |
|---|---|
| `NUTRILOOP_ADMIN_KEY` | 在密钥管理器中配置随机值。管理端提交到 `X-Admin-Key`，没有配置则关闭切换和重试 |
| `NUTRILOOP_PUBLIC_URL` | 标注员浏览器可访问的工作台根地址，确保与负责补单的进程一致。默认 http://127.0.0.1:8080 |
| `LS_URL`、`LS_PROJECT_ID`、`LS_TOKEN`、`LS_AUTH` | 正式反馈项目。参阅 [标注服务](ls.md)，勿复用评测或纯人工计时项目 |
| `NUTRILOOP_CLOUD_PROVIDER`、`NUTRILOOP_CLOUD_MODEL` | 可选的正式解读服务。提供商填 `deepseek` 或 `qwen`，模型名填已开通的兼容模型，分别配置 `DEEPSEEK_API_KEY` 或 `DASHSCOPE_API_KEY` |

解读请求先通过后端重新核验。只把本地算出的三项数字、表头口径、份量和可选关注项发送给已配置的文字服务。服务不接收照片或用户报错原文。超时、异常、数字对应错误或超出允许句式时回退本地说明。试用库始终采用本地说明。正式模式通过 `analysis_timings` 表记录来源、时间和回退原因，不记录关注项。

## R0 首次联调

1. 运行 [云端训练步骤](cloud.md) 与 [验证门禁](eval.md)，查看 `registry/approvals/R0.json`。没有通过则分析训练和验证记录，不手填准入文件。
2. 在正式工作台右上角打开“队列与模型”，输入仅本次使用的管理员密钥，选择 R0，点击切换版本。新模型完成载入与训练侧样本试推理后才会更新线上指针。
3. 从 `data_assets/desensitized/` 取一张 R0 训练 PNG 原文件，上传时选择真实表头且不再二次裁剪或遮盖。找到误读行并提交报错，检查外部标注项目的脱敏图、原始框与转录。测试重试可重发同一事件号。首次联调和正式候选筛查使用不同流程。
4. 对账按同图摘要和模型版本合并。未配置标注项目时只保留本地待同步任务。导入响应丢失或任务还未可见时，在管理面板点击“重新对账”，或执行 `python -m scripts.queue_ops retry`。同一轮对账只在核实历史预测后计入待复核数。异步结果未确定时先查外部编号，短时间内不再发起导入。操作前先确认上次导入状态，避免同时运行多个补单进程。
5. 完成人工复核。导出和复核登记见 [首次联调命令](ls.md#按首次联调和当轮并集筛选)。执行 `python -m scripts.queue_ops loop --task scratch/loop.json`，检查 `reports/loop_check/` 下的检测标签、三张行图及对应文字。它只写出独立的联调材料和证据，R0 原快照保持不变。
6. 进入 [每轮筛查流程](selection.md)。正式候选从独立的盲审界面进入，只给已选并集补单。试用者不可查看随机名单或标准答案。

## 接口小抄

| 方法与路径 | 请求要点 |
|---|---|
| GET /api/status | 当前部署、演示标识、待复核与待同步计数 |
| POST /api/predict | multipart，含 file、basis、masks；按份时填写 serving_size 和 serving_unit。遮罩按归正后的像素坐标，表头不明时先补充或重拍 |
| POST /api/feedback | JSON，含 feedback_event_id、prediction_id、row_label、user_verdict、reasons、correction、confirmed。相同事件号配不同内容被拒绝 |
| POST /api/analyze | 只接收 prediction_id、portion、可选 focus，未核实返回 409 与受阻类别 |
| GET /api/replay/{feedback_id} | 同一张图上的原始预测、追加反馈、当前重跑结果和是否入训 |
| GET /api/models | 查看已登记批准文件的版本列表。切换前重新验锁 |
| POST /api/models/switch | 管理密钥与版本字段 version，拒绝随机分支、未获批准或加载失败的版本 |
| POST /api/models/rollback、POST /api/queue/retry | 管理密钥，分别恢复上一稳定组合、重新发起对账 |
