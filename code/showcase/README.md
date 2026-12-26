# NutriLoop 极简应用入口工作台（`code/showcase/`）

为 `NutriLoop` 仓库提供的极简一屏多入口 Web 前端。无需安装任何前端或第三方 Web 框架依赖，直连本仓库 `code/core/`（`desensitizer.py`、`nrv_validator.py`、`nutrition_explainer.py`）与 `code/backend/store.py`（SQLite 队列）。

完整实验结论见[R1–R3 终局评测报告](../../docs/results_r1_r3.md)与[结果索引](../../results/README.md)。工作台的采集助手和 150 张模板供原方案复跑，正式扩充版请使用[198 行登记表及配套工具](../../docs/off_matched.md)。

## 启动方式

双击 [`启动展示页.command`](启动展示页.command)，或在仓库根目录执行：

```bash
python3 code/showcase/server.py --port 8788
```

然后在浏览器打开 `http://127.0.0.1:8788/showcase/`。

## 首屏 8 大功能入口

1. **标签上传与核对**：上传包装照片或载入示例，逐行核对能量、蛋白质、钠并保存修正事件与回放。
2. **快速数值核验与换算**：免传图输入三行读数，秒验 `GB 28050 NRV%` 冲突并按食用量折算摄入。
3. **照片隐私脱敏导出**：调用 `core/desensitizer.py` 归正 EXIF 方向、框选涂黑条码并下载零元数据 PNG。
4. **实拍采集与 CSV 预检**：打开离线采集助手、下载 150 图模板，在线校验 `photos.csv` 同款跨区污染。
5. **候选池两遍盲审**：连接 `:8091` 盲审服务与查看 `R1–R3` 选样状态。
6. **历史记录与反馈队列**：查看 `runtime/demo/registry/feedback_queue.db` 快照历史与报错归并队列。
7. **标注配置与模型资产**：下载 `Label Studio` 无旋转 XML 模板、复核表模板，查看快照与准入模型。
8. **终局评测报告查看**：自动读取仓库 `results/final/ledger.json` 或选择评测 JSON 查看指标表。
