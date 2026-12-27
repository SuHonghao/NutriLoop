# 从试拍到训练快照

> 12 月 24 日换机接手请先读[交接步骤](archive/handoff.md)和[训练与终局](archive/continue.md)。R0 已完成，R1 已筛查并选样。下文保留原流程供查阅。

> **配套 OFF 扩充版**请先读[新版分组与操作规程](off_matched.md)。采用数据包中的 198 行登记表，24 款单图冷启动，固定验证 6 张，三轮各 40 款同基准两两分组，每组每分支选一张，每支累计 24、44、64、84 张。锁定测试 12 款各 4 张。旧版 150 行采集表、同款三选一和每轮加 8 张仅供原方案使用。候选图不可提前试读。

在项目根目录执行以下命令。采集脚本只处理图片和清单，不调用模型训练。正式照片、导出 JSON、标注员身份与训练数据均保存在团队私有目录。

## 离线登记工具（仅原方案）

双击 [采集助手.html](../code/tools/采集助手.html) 即可在浏览器离线使用。页面既不联网，也不保存照片，刷新或关闭前务必导出 CSV。

1. 两人先约定商品编号范围，可选单号和双号各 25 款，或手填如 `1-8,12,15`。同一商品的全部照片由同一人登记，跨组先核实有无撞款。
2. 批量选择 JPG、PNG 或 WebP。工具优先按已有文件名与图片编号配对，未编号的照片经确认后按文件名顺序填入空位。逐张对照原图，填写材质、光照、角度，确认信息后勾选核实。点图可查看原尺寸。遮罩只登记坐标，仍须运行下面的脱敏预览。
3. 选择“导出当前范围”交给队友。汇总时依次用“合并 CSV”导入两份表，冲突时先核对商品编号和文件名。选择“导出登记表”生成含 150 个位置的 UTF-8 BOM 文件 `photos.csv`。把它和原始图片放入同一个目录，再执行预检。
4. 原有 CSV 仍可手工填写。助手支持默认模板的编号与分区，条码请用文本格式。重新打开时先载入表格，再选原图。浏览器无法确认两份文件是否为同一实物，以全量预检和人工核对为准。

## 1. 先试两张，再统一分区（扩充版按新版规程第 2、3 节运行，随后转本页第 2 节）

`configs/collection_template.csv` 预留了 150 个位置，没有真实采集记录。可用以下命令在原图所在目录生成同样的空表。

```bash
python -m scripts.ingest_and_split --csv data_assets/raw_incoming/photos.csv --init
```

先用一款食品拍清晰照、斜拍照。将两张原图放入 `data_assets/raw_incoming/`，登记文件名，核对表头、能量、蛋白质和钠都能看清，遮住需要保护的区域，再把这两行的 `verified` 填为 `yes`。在图像查看器检查方向与遮罩。

```bash
python -m scripts.ingest_and_split --csv data_assets/raw_incoming/photos.csv --preview scratch/trial-01
```

| 字段 | 如何填写 |
|---|---|
| `image_id`、`product_id` | 可沿用模板。先归并实物身份，营养表高度相近的同款、同包装不同净含量、连拍与裁剪共用同一个商品编号。条码以文本格式录入，保留前导零 |
| `round` | `R0` 8 款各 3 张，`val_fixed` 6 款各 1 张，`R1` 至 `R3` 各 8 款各 3 张，`locked_test` 12 款各 4 张。各款只属于一个分区和轮次 |
| `condition` | 清晰 `clear`、斜拍 `tilt`、反光 `glare`、阴影 `shadow`、弱光 `low_light`。R0 第三张可用反光或阴影。锁定测试按清晰、斜拍、反光、弱光各一张 |
| `material`、`lighting`、`angle_deg` | 记录实物材质、实际光照和估计角度数值，R0 斜拍取 15 到 30 度。整批覆盖纸盒、曲面容器和反光软袋，验证集覆盖多种材质、光照、角度 |
| `basis`、`serving_size`、`serving_unit` | 按包装填写 `100g`、`100mL` 或 `serving`。仅按份标示时补充每份大小和单位（g 或 mL），同款照片须一致 |
| `file`、`masks` | 图像路径相对于 CSV 所在目录。遮罩为归正后的整数像素坐标，例如 `[[5,8,180,72]]`，依次为左、上、右、下，右下边界不包含在内。无敏感区域填 `[]` |
| `source`、`source_url`、`license` | 自拍填 `self`。公开图填 `public`，注明独立图片来源网址与许可，并保留原始来源记录 |
| `verified`、`note` | 仅在确认单列对应、文字清楚、实拍条件独立、归组正确并完成隐私审查后填 `yes`。不合格图保留 `no`，在备注写明原因并补拍 |

遮罩由人工登记。脚本会归正 EXIF、遮盖指定范围、用 RGB 像素重建 PNG 并复核像素与元数据。程序能核查条码、分区和相同文件，包装相似程度及公开图是否为同款仍需看实物判定。不要复用一张图或用人工变换充数。

以下命令仅适用于原方案的 50 款、150 图。OFF 扩充版请在[新版规程](off_matched.md)中完成 198 张预检与冻结，之后从本页第 2 节继续。若样本规模变化，须在 R1 前记录新设计并同步修改分区、选样、快照和评测的数量校验。

```bash
python -m scripts.ingest_and_split --csv data_assets/raw_incoming/photos.csv
python -m scripts.ingest_and_split --csv data_assets/raw_incoming/photos.csv --freeze
```

冻结后 `data_assets/partitions/` 保存四区清单，`registry/locked_test_lock.json` 记录测试商品、图像及分区摘要。原图按团队保留约定另行处理，脚本不会删除。只读标记和摘要能发现误改，访问控制仍由工作空间负责。标注时分开导入训练、验证、测试与计时任务。评测真值制作结束后，锁定测试图片与真值仅交终局评测脚本读取。

## 2. 本批采用单人对照

见[单人标注说明](ls.md)。同一操作者在不同的图上先手工 10 张、再纠错 10 张，各 30 行。独立验证与正式复核完成后由单人入口打包。下方交叉计时命令仅供复跑原双人方案。

### 原双人设计

本批 21 列登记表保留名单拟定后的 R0 预标注轨迹。正式计时只用独立首稿及指定的通用 OCR 后端，事后修订的 AI 参考不能导入计时项目。两人完成全部计时、验证独立首稿并保存导出和摘要后，再按[标注手册](ls.md)使用组内对照材料。

```bash
python -m scripts.annotation_study --study scratch/study
```

**OFF 扩充版**从 24 款单图中按种子 20261222 选取 20 款，分成 A、B 两批，每批 10 款各一张。另 4 张仅参加正式标注。仅在原版的 8 款多图设计中，每批才抽取四款各 3、3、2、2 张。

两人均先 A 后 B，标注员 1 先手工后纠错，标注员 2 顺序相反。按两个 `worker_*.csv` 的顺序，使用相互隔离的首稿任务。纯手工项目关闭预标注，预标注项目保留原始预测。首稿在双方提交前互不可见，计时项目与最终裁定项目独立。任务数据保留 `data.image_id`，首稿另填 `data.study=true`、`data.worker` 和 `data.mode`。

- 图片加载就绪开始计时，首次点击提交即停止。填入 `elapsed_seconds`，预标注等待单独填 `wait_seconds`，纯手工等待填 0。
- 记录任务和首次人工标注编号 `task_id`、`annotation_id`，立刻保存原始 JSON。共同复核时在独立任务里裁定，保留原始首稿。
- R0 训练快照冻结后，运行以下命令。每种模式均报告单图中位耗时、单独等待中位数、漏框数及整行转录完全匹配数，分母均为 60 行。匹配按行类别并去除空白、统一全半角。重复框不计正确。

```bash
python -m scripts.annotation_study --study scratch/study --drafts scratch/A1-first.json scratch/A2-first.json scratch/B1-first.json scratch/B2-first.json
```

## 3. 登记裁定结果并发布

导出 Label Studio 完整 JSON 数组，保留 `id`、`data.image_id`、`data.external_id` 和 `annotations`。其中 `external_id` 为脱敏 PNG 的 SHA-256、下划线及模型版本。每份任务文件中一张图片对应一个任务，评测与训练任务分文件。每个目标行用同一 id 关联一个水平矩形和一条单行转录。

复核人复制 `configs/approval_template.csv`，逐行填入 `image_id,task_id,annotation_id,reviewer,main_error`。主因按漏框、框错行、数字错、单位错、百分比错顺序选首个命中项，也可标记“无错误”或“未判定”。仅复核人指定、未取消、摘要一致的正式人工标注能入组。

```bash
python -m scripts.export_snapshot approve --tasks scratch/R0.json --decisions scratch/R0.csv
python -m scripts.export_snapshot publish --tasks scratch/R0.json --version R0
python -m scripts.export_snapshot preview --version R0 --out scratch/check-R0 --limit 6

python -m scripts.export_snapshot approve --tasks scratch/val_fixed.json --decisions scratch/val_fixed.csv
python -m scripts.export_snapshot publish --tasks scratch/val_fixed.json --version val_fixed
python -m scripts.export_snapshot approve --tasks scratch/locked_test.json --decisions scratch/locked_test.csv
python -m scripts.export_snapshot publish --tasks scratch/locked_test.json --version locked_test
```

打开 `scratch/check-R0/index.html` 对照框、行图和文字。两份评测结果分别冻结在 `data_assets/ground_truth_eval/`，不会生成训练格式。训练快照包含 `yolo/images/`、`yolo/labels/`、`paddle_rec/images/`、`paddle_rec/rec_gt.txt` 与 `manifest.json`。该项目单独执行固定验证集评测，YOLO 配置中的 `val` 留空。每次训练前核验版本、名单、文件集合及摘要。

## 4. 两组各自继承，每张交集图只复核一次

先按轮封存随机和反馈名单，再为入选并集建立并复核任务。示例把首轮新增并集保存在 `R1-union.json`。若用不同目录，可在 `scripts.export_snapshot` 后加 `--root 目录`。

```bash
python -m scripts.export_snapshot approve --tasks scratch/R1-union.json --decisions scratch/R1-union.csv
python -m scripts.export_snapshot publish --version R1_feedback --tasks scratch/R0.json scratch/R1-union.json --filter-union
python -m scripts.export_snapshot publish --version R1_random --tasks scratch/R0.json scratch/R1-union.json --filter-union
```

默认要求任务集合与该分支累计名单严格相等。显式使用 `--filter-union` 才允许从已冻结的双分支并集中筛出当前分支。两种模式均拒绝名单之外的图。第二、三轮分别追加本轮并集文件，保留前面所有批次。当前分支若改写了父版本标注，发布会被阻止。

## 5. 可选公开补充源（独立试读实验，禁止对三轮候选或测试图运行）

已取得候选图和验证集草稿时，可直接在采集助手“合并 CSV”中打开草稿的 `photos.csv`，选择 P09–P14 与同目录六张图。已有采集记录时先另存副本，核对同款与编号冲突。打开来源清单时将条码列按文本导入。

独立采集新一批照片时先安装 `requirements-trial.txt`。使用新目录，避免覆盖已保存照片。只查清单用 `--download 0`，小批核验可使用 `--mode selected --download 3`，批量下载使用以下命令。可加 `--contact "$OFF_CONTACT"` 传入项目联系邮箱。

```bash
python -m scripts.fetch_openfoodfacts_cn --out scratch/off --pages 10 --download 60 --mode aws --min-side 450 --skip-water
python -m scripts.screen_off scratch/off
python -m scripts.build_off_review scratch/off
```

也可用 `python -m scripts.fetch_off_cn_hd` 直接下载至当前目录下的 `off_cn_nutrition_hd`。不要把图片目录提交到 Git。首次使用前查看 [OFF API 说明](https://openfoodfacts.github.io/openfoodfacts-server/api/)并按官方要求登记用途。遇到限流时保留已完成的清单，等待后再试。重跑查询时商品排序和版本可能变化。

双击生成的 `打开查看.html`，可查阅原图、来源并导出标记。图集的标记和备注不会直接改写采集表。初筛仅供排序，提交审核前仍需逐张核对。若存在 `off_visual.csv`，程序校验照片摘要，再将对应的 AI 看图提示与 OCR 结果汇总。自行下载的新批次默认只有 OCR 提示。

按自选条码顺序生成全新草稿，示例使用本批次前两款。若切换批次，需替换条码。

```bash
python -m scripts.prepare_off_val scratch/off --out scratch/val-draft --barcodes 6907992507095 6921351120305
```

更多细节见 [实施指南 Stage 1](NutriLoop_实施指南与全流程方案.md)。务必保留图片来源与署名。已提前试读的公开图不能再用于盲审或终局测试。
