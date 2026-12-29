# NutriLoop · CloudStudio 云端 Web 演示指南

本指南说明如何在腾讯云 **CloudStudio 课程工作空间** 中用一条命令启动 NutriLoop Web 演示界面，获取 HTTPS 预览地址，并完成答辩现场的端到端演示。

---

## 1. CloudStudio 课程空间入口

- **课程主页**：<https://cloudstudio.net/courses/36835559150264320>
- **课程学习空间**：<https://cloudstudio.net/a/39421925908107264/learn>

进入工作空间并打开底部 Bash 终端后，切换到仓库根目录（例如 `/workspace/NutriLoop` 或已有课程目录 `/workspace/NutriLoop-prep1223/off20/app`）。

> 说明：Web 演示界面**不依赖 GPU**，无论开启 CPU 空间还是课程 Tesla T4 空间均可直接启动；训练与冻结评测证据位于 `results/`，演示服务仅做轻量推理与结果读取，不会触发云端重训。

---

## 2. 一条命令启动演示界面

在仓库根目录执行：

```bash
bash code/showcase/start_cloudstudio.sh
```

脚本会自动完成以下工作：

1. 自动定位仓库根目录与可用 Python 解释器（优先级：`.venv-trial/bin/python` → `off20/runtime310/bin/python` → `runtime/cloud310/bin/python` → `.venv/bin/python` → `python3`）；
2. 默认监听 `0.0.0.0:8788` 并启用端口自动顺延（`--auto-port`），确保 CloudStudio 反向代理可正常转发；
3. 自动读取预置环境变量 `X_IDE_SPACE_KEY`、`X_IDE_SPACE_REGION`、`X_IDE_SPACE_HOST` 并打印可直接点击的 **CloudStudio HTTPS 预览地址**。

### 常用参数

| 参数 | 说明 |
|---|---|
| `--port 8788` | 指定监听端口（默认 `8788`） |
| `--host 0.0.0.0` | 指定绑定网卡（默认 `0.0.0.0`，供 CloudStudio 反代访问） |
| `--auto-port` / `--no-auto-port` | 端口被占用时是否自动顺延最多 20 个端口（默认开启） |
| `--install-ocr` | 若当前环境缺少 `rapidocr-onnxruntime` 或 `Pillow`，自动安装轻量 CPU OCR 依赖 |
| `--dry-run` / `--check` | 仅做环境自检并打印预览地址与启动命令，不占用端口 |

也可直接调用服务端入口：

```bash
python3 code/showcase/server.py --cloudstudio --port 8788
```

---

## 3. CloudStudio 预览地址与端口转发说明

腾讯云 CloudStudio 工作空间会预置以下三个环境变量（详见 [docs/cloud.md](cloud.md)）：

- `X_IDE_SPACE_KEY`：工作空间唯一标识
- `X_IDE_SPACE_REGION`：空间所在地域（如 `ap-shanghai2`）
- `X_IDE_SPACE_HOST`：平台主域名（如 `cloudstudio.club` 或 `cloudstudio.net`）

### 标准演示地址格式

```text
https://<X_IDE_SPACE_KEY>--8788.<X_IDE_SPACE_REGION>.<X_IDE_SPACE_HOST>/showcase/
```

- 启动后，`start_cloudstudio.sh` 终端横幅与服务接口 `GET /api/status` 返回的 `cloudstudio.preview_url` 字段都会自动拼接并展示当前空间的真实演示地址；
- 访问根路径 `/` 会自动 `302` 重定向至 `/showcase/`；
- 若处于某些特殊内嵌预览场景未注入上述变量，请点击 CloudStudio 界面右侧边栏 **「预览 / Preview」** 或底部面板 **「端口 (Ports)」**，选择 `8788` 端口打开浏览器窗口即可。

---

## 4. 阿里云百炼 Key 环境变量注入（可选增强）

如需在现场演示 **通义千问 Qwen-VL 外援复核 / 帮填** 与 **4-Agent 云端大模型精评**，请在启动前通过环境变量注入阿里云百炼（DashScope）Key（**严禁写入代码或提交至 Git**）：

```bash
export DASHSCOPE_API_KEY="sk-你的阿里云百炼Key"
bash code/showcase/start_cloudstudio.sh --port 8788
```

也可以在浏览器打开演示页后，点击页面右上角 **「API 设置」** 临时填入 Key 并测试连通性；未配置 Key 时系统自动运行本地免 API 离线模式。

---

## 5. 三大演示模块与答辩推荐动线

建议按以下 3 步顺序进行现场演示（全程约 3–5 分钟）：

1. **模块一 · 标签核对与回流（升级核心亮点）**
   - **上传图片与检测框叠加**：上传任意零食营养标签照片（或一键加载内置示例图），系统自动完成 EXIF 归正、脱敏与 360° 透视校准，在原图画布上实时绘制 **能量 / 蛋白质 / 钠** 三行彩色检测框（`bbox`）与 `GB 28050 NRV%` 红/黄/绿状态灯。
   - **人类 / VLM 双源反馈控件**：展开逐行反馈面板，人工标记 **「正确 / 有误」**、勾选主错因（`漏框 / 框错行 / 数字错 / 单位错 / 百分比错`）并按需填写改正文本（**改正文本可留空**，未核实也能先入队）；或一键调用 **「VLM 复核 / 帮填」**，自动对比本地 OCR 与 VLM 读数并生成逐行纠错建议。
   - **回流建单与去重队列**：提交后即时持久化至 `runtime/demo/registry/feedback_queue.db`，按 `(image_sha256, model_version)` 精确去重并写入 `ls_tasks` 待同步队列，页面顶部计数器实时递增。
2. **模块二 · AI 营养顾问（4-Agent + 68 条国标知识库）**
   - 设置个人饮食目标与致敏原，上传包装图先执行本地代码识表（`mode="local_only"`），按需一键 `VLM Check` 补全配料与冲突行，由 4-Agent 输出综合评分、配料风险拆解、两款零食 PK 与当日摄入账本。
3. **模块三 · 进化效果对比（V1 R0→R3 · V2 · V2.5）**
   - 直读仓库冻结的 `results/final/`、`results/v2_scale/` 与 `results/v2_upgrade/` 评测产物，展示 48 张未见实拍锁定测试集上的同图跨版本检测框对比、`R0 → R3_feedback → V2` 精度跃升、ONNX FP32/FP16 轻量化权衡、热切换/一键回滚与历史重放凭证。

---

## 6. 离线 / 无 GPU / 极简环境降级兜底

| 异常或受限场景 | 自动兜底策略 | 现场处理建议 |
|---|---|---|
| **无 GPU 实例** | Web 演示全程纯 CPU 运行（RapidOCR ONNX CPU + 冻结指标读取） | 直接使用 CloudStudio 免费 CPU 空间即可流畅演示 |
| **缺少 `rapidocr-onnxruntime`** | `start_cloudstudio.sh` 自动降级为基础模式（示例图、AI 顾问、进化对比与反馈回流全部可用） | 如需现场上传实拍图自动识字，执行 `bash code/showcase/start_cloudstudio.sh --install-ocr` |
| **无外网或未配 `DASHSCOPE_API_KEY`** | 自动切换为本地 RapidOCR + 规则 4-Agent 离线模式，不阻断页面交互 | 现场答辩零外网依赖；点击「加载示例」即可完整演示检测框与人工纠错入队闭环 |
| **默认端口 `8788` 被占用** | 自动启用 `--auto-port` 顺延至 `8789–8808` 并打印实际预览 URL | 按终端输出的最新端口号打开 CloudStudio 预览 |
