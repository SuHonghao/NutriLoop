# CloudStudio T4 云端自动化执行脚本

本目录归档了 NutriLoop 在课程 CloudStudio（NVIDIA Tesla T4）上完成 R1–R3 双分支对照训练、门禁校验、ONNX 导出与 48 图终局统一评测的全套自动化脚本：

- `run_r1_cloud.sh`：初始化云端双环境、导入 `R1-up.zip`、训练 `R1_feedback`/`R1_random`（各 44 图 / 132 行）、固定验证集门禁评估、准备 `R2` 候选推理并打包 `R1-down.zip`。
- `run_r2_cloud.sh`：导入 `R2-up.zip`、训练 `R2_feedback`/`R2_random`（各 64 图 / 192 行）、固定验证集门禁评估、准备 `R3` 候选推理并打包 `R2-down.zip`。
- `run_r3_cloud.sh`：导入 `R3-up.zip`、训练 `R3_feedback`/`R3_random`（各 84 图 / 252 行）、固定验证集门禁评估、打包 `R3-down.zip` 并导出稳定版 ONNX（FP32/FP16）。
- `run_final_cloud.sh`：恢复 `locked_test` 分区、导入本机独立封存真值 `test-up.zip`、冻结全部 9 套版本（`final_freeze.json`）、执行 48 图 / 144 行统一终局评测、历史重放（`R2_feedback` & `R3_feedback`）与补充图表审计打包（`final-down.tar.gz`）。
