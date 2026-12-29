# Cat Observation Agent

多摄像头猫咪定位、轨迹回放和猫砂盆活动统计。NAS 使用 OpenVINO 做检测、分割和身份分类，按小时把录像识别结果写入 CSV。Hermes 或其他 MCP 客户端读取结构化的实时定位结果。CVAT 负责人工复核，工作站训练并导出模型。

[安装与验收手册](INSTALL.md) · [给 Codex 的项目说明](AGENTS.md) · [训练与发布](#训练与发布顺序) · [拆分训练](#工作站拆分训练与身份方案对比) · [离线轨迹](#nas-小时识别每日轨迹和进盆统计)

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 在没有摄像头的机器上体验 Agent | 用默认安装运行模拟 MCP，查看工具与返回结果 |
| 查询真实摄像头里的位置、生成轨迹 | 配置 NAS、go2rtc、OpenVINO 和 MCP，使用已验证的组合模型 |
| 独立改进猫检测、身份分类或家具分割 | 复用 CVAT 累计数据，在工作站运行拆分训练与对比评测 |

```mermaid
flowchart LR
    A[用户] --> B[Hermes 或 MCP 客户端]
    B --> C[只读 MCP]
    C --> D[NAS 定位服务]
    D --> E[go2rtc 多路抓帧]
    D --> F[分割与身份分类]
    F --> G[家具空间关系]
    C --> H[按日 CSV]
    R[按小时封存的录像] --> O[NAS 识别与 CSV 索引]
    O --> P[每日进盆统计和每路轨迹视频]
    P --> Q[可选 QQ 私聊文字提醒]
    I[CVAT 标注] --> J[本机训练]
    J --> K[OpenVINO 导出]
    K --> D
    I --> S[工作站拆分训练]
    S --> V[用同一批验证录像比较身份方案]
```

## 一键安装

使用 Python 3.11–3.13。训练需要 PyTorch 支持的设备和足够磁盘空间，推荐使用带 CUDA 的 NVIDIA 显卡。NAS 建议使用 Linux x86_64 与兼容的 OpenVINO CPU。拼接、抽帧和回放依赖 PATH 上的 FFmpeg 与 FFprobe。

在仓库根目录运行下列命令。Windows 可以用 `py -3.11` 替代 `python`。安装程序创建仓库自己的 `.venv`，安装对应依赖并运行检查。

| 位置 | 命令 | 验证内容 |
| --- | --- | --- |
| 任意开发机 | `python install.py` | 通过真实 stdio MCP 查询模拟位置。无需摄像头、模型或 API 密钥。 |
| GPU 工作站 | `python install.py --role workstation` | 安装训练和导出依赖，用合成标注验证三类数据准备。 |
| NAS / Linux | `python3 install.py --role nas` | 安装 OpenVINO 与 MCP，运行模拟查询。PATH 中有 FFmpeg 时执行合成录像索引、计数和渲染测试。 |

交给安装 Agent 时，可以直接说：

> 按 INSTALL.md 安装 Cat Observation Agent。先验证演示并生成客户端片段，再列出真实部署时需要填写的值。

安装程序会安装本项目及 Python 依赖。摄像头、go2rtc、CVAT 账户和 Hermes 模型凭据需要由部署者提供。使用 GPU 时，先根据 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 在仓库虚拟环境中安装适配显卡驱动的 CUDA 版 PyTorch，再检查 `torch.cuda.is_available()`。预训练权重由 Ultralytics 在需要时下载，也可在训练命令中传入自己的本地权重。分发权重、训练数据或打包第三方库时，分别核对相关许可。

安装成功时终端会显示 `Ready` 和虚拟环境解释器路径，产生的 `private/mcp.codex.toml` 与 `private/mcp.hermes.yaml` 指向模拟位置。可在仓库根目录用该解释器运行 `examples/smoke_mcp.py` 重试同一查询。合并客户端片段和接入真实设备参见 [安装手册](INSTALL.md)。

## NAS 与工作站

| 目录 | 工作 |
| --- | --- |
| `nas/` | 拼接和抽帧、CVAT 批次与预标注、实时定位、小时识别、轨迹渲染、猫砂盆统计、通知脚本 |
| `workstation/` | 合并训练数据，准备和训练检测、分割、身份分类模型，本机 GPU 回放 |
| `src/cat_observer/` | 共用标注转换、训练、历史与 MCP 工具 |
| `config/*.example.json` | 模拟类别和服务配置模板 |
| `skills/`、`plugins/` | 可选 Hermes 指令、受限微信私聊编号反馈 |
| `examples/` | 合成数据测试与模拟 MCP |

下文的 `PY` 代表虚拟环境解释器。Linux 使用 `.venv/bin/python`，Windows 使用 `.venv\Scripts\python.exe`。示例路径相对于仓库根目录。

## 训练与发布顺序

1. **NAS 准备录像。** 将自己的录像目录组织成 `来源/cam_编号/YYYYMMDD/*.mp4`。不同摄像头分开处理。训练抽帧建议直接使用 `sample`，保留独立录像分组。需要拼接时使用 `both`，仅同一路合并。

   ```sh
   PY nas/prepare_recordings.py sample --date 20260101 --round-id round-01 --recordings-root private/recordings --nas-root private --interval 180
   ```

   输出为 `private/CVAT/share/rounds/round-01/`，包含 JPEG 和 `labeling-manifest.json`。

2. **NAS 标注。** 按 [CVAT 部署文档](https://docs.cvat.ai/docs/administration/basics/installation/) 启动 CVAT 并创建账户。若用脚本建 Task，把本机 `private/CVAT/share` 作为 CVAT Server Share 挂载至 `/home/django/share`，供 CVAT server 和相关 worker 读取；按 [CVAT Server Share 指南](https://docs.cvat.ai/docs/administration/basics/installation/#share-path) 接入现有部署。也可以手动上传抽出的 JPEG 并创建同样的标签。把 `config/detection-classes.example.json` 复制为 `config/detection-classes.json`，将示例身份换成自己的小写英文标识，并进行标注。猫用矩形，家具建议用多边形。给可辨认的猫设置 `cat_id`，拿不准时用 `uncertain`。

   ```sh
   PY nas/cvat_round.py --url http://127.0.0.1:8080 --user YOUR_CVAT_USER create --manifest private/CVAT/share/rounds/round-01/labeling-manifest.json --classes config/detection-classes.json
   PY nas/cvat_round.py --url http://127.0.0.1:8080 --user YOUR_CVAT_USER export --task 1 --manifest private/CVAT/share/rounds/round-01/labeling-manifest.json --output private/exports/round-01
   ```

   将 `1` 换成实际 Task ID。导出使用 CVAT for images 1.1，输出图片、XML ZIP 和来源清单。新导出包的路径以清单所在目录为基准，可以整体移到工作站。人工确认空图后才能作为负样本。每个身份准备至少两组独立录像，且保证验证集与训练集来源不重叠。

3. **工作站准备和训练。** 把导出包和相同的类别配置通过自有共享目录或 SCP 复制给工作站。训练脚本可接受累计 `--annotations` 和 `--identity-samples` 清单。若已有两个包，可在训练前用 `nas/cvat_round.py merge --bundle A --bundle B --output private/exports/merged` 合并。混合跨批次样本时检查同一录像的 `video_id` 一致。

   ```sh
   PY workstation/train_models.py --task all --bundle private/exports/round-01 --classes config/detection-classes.json --only-specified --output training-jobs/prepare --prepare-only
   PY workstation/train_models.py --task all --bundle private/exports/round-01 --classes config/detection-classes.json --only-specified --output training-jobs/run-01 --device 0 --export-identity
   ```

   `all` 顺序为检测、分割、身份分类。也可单独训练。缺省按类别频率加权身份分类，`--identity-class-weight 0` 可关闭。可用 `--device cpu --workers 0` 测试小规模训练。默认使用 YOLO11 N 系列，实时 OpenVINO 解码按 **640×640 的传统分割输出**处理，身份模型输入为 224×224。换模型家族前检查输出布局。检测和分割通过验证门槛后才导出，查看 `workflow-result.json`；身份分类评测见 `identity/identity-result.json`。实际发布前用留出的摄像头日期或独立录像核验 mAP、身份 Top-1 和低置信度案例。

4. **发布至 NAS。** 把检测、分割和身份分类的 OpenVINO 导出目录复制到 NAS，用 `models/detector`、`models/segmenter` 和 `models/classifier` 引用。将 `config/realtime.example.json` 复制为 `config/realtime.json`，填写 go2rtc 端口和流名，按各模型 `metadata.yaml` 的数字索引顺序分别填写 `detector_names`、`segmenter_names` 和 `classifier_names`。轨迹检测要求 `cat` 为 0，自动进盆采样需要 `litter_box` 或 `cat_pop_box`。若需保留可回滚版本，可为每次导出建日期目录，然后让三个稳定路径各自指向当前版本。更换模型后重启实时定位服务，改了类别或时区时也重启轨迹 worker。

   ```sh
   PY nas/realtime_service.py --config config/realtime.json
   curl http://127.0.0.1:8787/health
   curl 'http://127.0.0.1:8787/locate?cat_name=cat_a'
   ```

   即时查询只需分割及身份模型，离线回放使用检测及身份权重。服务默认绑定回环地址。同机 Hermes 容器如果使用独立网络，使用受限网络连通服务，或通过本机 SSH 路由启动 MCP 进程。避免把摄像头与定位端口直接发布到公网。

5. **连接 Agent。** 客户端以 stdio 启动 `PY -m cat_observer.mcp_server --history-dir /absolute/path/history --realtime-url http://127.0.0.1:8787`。已有 Hermes 时，配置仓库 `skills/` 为 Skill 来源，并在 Hermes 的 `mcp_servers` 注册该命令。以使用的宿主版本为准填写解释器和工作目录。启动后先问「现在有哪些猫？」测试四个工具中的实时定位。默认演示可再次运行 `PY examples/smoke_mcp.py`。

| MCP 工具 | 参数与返回内容 |
| --- | --- |
| `cat_current_location` | `cat_name` 指定身份或 `全部`，返回实时摄像头状态、猫与家具的几何关系和识别置信度 |
| `cat_latest_locations` | `limit` 控制条数，从历史目录读取近期位置 |
| `cat_timeline` | 按 `date` 和可选的 `track_id` 查询时序观测。`track_id` 是临时轨迹标识 |
| `cat_daily_summary` | 按 `date` 汇总历史轨迹数据。每日进盆事件与视频由 NAS 作业另行生成 |
| `cat_camera_status` | 并行探测各路实时流，返回可用、不可达或未知 |
| `cat_recording_status` | 按日期统计录像分段、首末时间和每路去重时长 |
| `cat_retrieve_context` | 按身份和日期查私有档案，按关键词排序并给出出处 |

后三项按需启用。配置和验收见 [安装手册](INSTALL.md#可选的机位检查与档案检索)。

实时定位的模型由 NAS 加载，MCP 给 Agent 返回 JSON。位置回答使用同一帧上的猫框、家具轮廓和置信度。相对关系属于二维画面，例如猫框中心在床的分割区域内时，可以回答「画面中在床上」。摄像头抓取失败和身份不确定应分别报告。

## 工作站拆分训练与身份方案对比

如果摄像头和家具位置较稳定，但猫的遮挡、姿态或家庭成员变化频繁，可以单独更新猫检测与身份分类。家具独立做分割，保留轮廓，用于判断猫是否进入猫砂盆、上了沙发等关系。这里另训练一个按身份直接检测的模型，用同一组留出录像比较两条方案。

| 数据集和权重目录 | 输入标注 | 模型目标 |
| --- | --- | --- |
| `cat-detect` | 全图中的猫矩形框，含 `uncertain` | 找出所有猫，供后续身份判断 |
| `cat-identity` | 已确认 `cat_id` 的裁剪图和可选的实体补充样本 | 给检测框内的猫判定身份 |
| `furniture-segment` | 全图中的家具多边形 | 获得家具类别和轮廓 |
| `cat-name-detect` | 全图中已知身份猫的矩形框 | 单次推理同时出框和身份，用于对比 |

三个独立模型对应「发现猫」「判断哪只猫」「识别家具」三项任务。按身份直接检测是对照模型，用来验证合并猫检测与身份分类是否划算。首次复现可使用公开基座权重和同一份录像分组。如果用旧项目模型续训，核对旧模型的训练素材，避免把旧模型见过的录像拿来当独立验证集。

### 数据准备和续训

1. 复用前文的 CVAT 导出步骤。将 `cvat-export.zip`、`labeling-manifest.json` 和清单引用的图片目录整体复制到工作站，并使用建 Task 时的类别配置。猫画矩形框，只在 `cat` 上保留 `cat_id`，家具画多边形并保留类别。每个参加比较的身份至少要出现在两组独立录像中，并且每组都有身份可确认的完整标注帧。训练集和验证集按 `video_id` 分组，跨 Task 导出同一录像时保留相同 `video_id`。若相邻录像片段高度相似，在源清单中使用同一分组，另留一天的录像用于最终测试。
2. 先运行准备命令，检查 `dataset-summary.json` 的各类样本数、验证组和排除帧数。`cat-name-detect` 跳过含任一身份不明猫的整帧，避免把它当成背景或误标成家庭成员。其他三项仍使用相应的合法标注。家具类别必须有已复核的多边形，纯矩形标注需先补轮廓。

   ```sh
   PY workstation/train_split_models.py --classes config/detection-classes.json --bundle private/exports/round-01 --datasets-root datasets --output training-jobs/split-01 --prepare-only
   ```

   可重复传入 `--bundle` 加入累计的 CVAT 导出包，也可以通过 `--annotations` 传入已规范化的标注 JSON。脚本按原图哈希去重，后传入的复核快照可替换同一张图的旧标注，录像分组须一致。`--identity-samples` 接收实体补充清单，匹配验证录像组的裁剪不会进入训练。默认数据统一放在 `datasets/任务名/`。新一轮使用新的 `--output`，并先归档旧数据集，或者指定独立的 `--datasets-root`。恢复同一轮时保留原来的数据集目录。

3. 使用相同参数启动训练。GPU 环境应支持 Ultralytics 8.4.216 的 YOLO26 权重与 `cls_pw` 参数。训练需要 `yolo26n.pt`、`yolo26n-cls.pt`、`yolo26n-seg.pt`。没有网络时，先在可联网的工作站准备权重，再分别通过 `--detect-weights`、`--identity-weights`、`--segment-weights` 指定本地文件。

   ```sh
   PY workstation/train_split_models.py --classes config/detection-classes.json --bundle private/exports/round-01 --datasets-root datasets --output training-jobs/split-01 --epochs 25 --device 0
   ```

   家具分割首次训练默认每批 2 张图。显存允许时可通过 `--segment-batch` 调整新训练的批量。中断后用相同命令恢复。已经完成的模型复用已有权重，有可续训检查点的模型从上次保存的轮次继续。只重跑对比时执行下列命令。

   ```sh
   PY workstation/train_split_models.py --classes config/detection-classes.json --datasets-root datasets --output training-jobs/split-01 --device 0 --evaluate-only
   ```

### 阅读结果和发布

| 文件（相对于 `--output`） | 检查内容 |
| --- | --- |
| `dataset-summary.json` | 图片、类别和录像组统计，按身份检测排除的帧数 |
| `training-summary.json` | 实际轮数、最佳验证指标、各模型权重路径 |
| `<模型>/results.csv` | 按轮保存的训练与验证曲线 |
| `<模型>/weights/best.pt` | 验证集选出的权重 |
| `<模型>/weights/last.pt` | 最后保存的权重，中断且包含训练状态时可用于续训 |
| `comparison.json` | 同一批完整验证图上两条身份方案的阈值、检出和报名字统计 |

两条身份方案以框 IoU 0.50 匹配。先看通用猫的检测召回，再看有明确身份的猫中，多少从找框到报名字都正确。结合报错名字的次数及 `ambiguous_named` 观察拒识效果。`ambiguous_named` 是身份未确认却被报成某个具体名字的框数，真实身份未知，无法据此判断具体报对多少。裁剪图 Top-1 测的是身份分类器本身，整图评测会把漏检和拒答也计入召回。面向 NAS 发布前，再用独立日期、不同光照和遮挡情况的录像评估，同时实测 NAS 端耗时。

NAS 实时定位、小时识别、巡检和 CVAT 预标注支持拆分模式。工作站激活虚拟环境后，把选中的三套权重导出为 OpenVINO：

```sh
yolo export model=training-jobs/split-01/cat-detect/weights/best.pt format=openvino imgsz=640 end2end=False
yolo export model=training-jobs/split-01/furniture-segment/weights/best.pt format=openvino imgsz=640 end2end=False
yolo export model=training-jobs/split-01/cat-identity/weights/best.pt format=openvino imgsz=224
```

将三个导出目录放到 NAS 的 `models/` 下，在 `config/realtime.json` 中填写 `cat_detector`、`furniture_segmenter` 和 `classifier` 的路径，并填 `furniture_segmenter_names`、`classifier_names`。可使用相对于配置文件的路径，类别顺序按导出元数据。模型切换后 `/health` 应返回 `pipeline: split`。复用组合模式时，保留组合模型配置，`cat_detector` 和 `furniture_segmenter` 留空。

上线验收可用一段有明确猫身份和家具关系的留出录像，依次核对实时定位中的 `cat_name` 与家具关系、小时索引里的时间和猫砂盆框、每路轨迹输出以及 CVAT 中的猫矩形与家具多边形。生产回滚需要同时保存原有权重和与之对应的类别配置。

## NAS 小时识别、每日轨迹和进盆统计

录像按 `private/recordings/来源/cam_编号/YYYYMMDD/YYYYMMDDHHMMSS-时长秒数.mp4` 组织，摄像头目录名须全局唯一。用宿主服务或容器保持一个 worker 常驻。容器把真实录像目录只读挂载到 `--recordings` 指定的目录，把任务目录作为持久卷，并保留 `config` 与模型之间的相对路径。Python 解释器和 FFmpeg 应在同一运行环境。

```sh
export CAT_OBSERVER_TIMEZONE=Etc/UTC
PY nas/trajectory_job.py --config config/realtime.json worker --recordings private/recordings
```

时区与录像文件名里的本地时间保持一致。首次启动从最近已封存的小时开始。整点后 12 分钟开始识别上一小时，写入 `runs/trajectory/index/日期/小时/cam_编号.csv`。拆分模式另存家具轮廓 CSV。默认每秒 3 帧，静止时 1 帧，猫中心进入猫砂盆框后提高到每秒 10 帧。按原录像时间合并跨摄像头重叠区间，日报显示盆内识别帧数和严格超过 5 秒的停留次数，并标明覆盖缺口。`camera_rotations` 可为指定摄像头配置 `180`。渲染读取 CSV 坐标和录像画面，在 `runs/trajectory/videos/日期/daily/` 输出每路 60 FPS 成片，不调用模型。身份不确定的画面跳过。轨迹端点和连线同宽，采用 4 像素抗锯齿圆头，检测框加对比描边。轨迹保留至视频末尾，默认等待 5 个播放秒后用 1 个播放秒渐变至 50% 透明度。以 576×320 的索引坐标计算，超过 80 像素的点跳过连线。

每路成片从同一次回放生成两版，文件大小以该次 H.264 CRF 20 参考文件为基准。编码后清理中间文件，实际大小随画面变化。

| 文件 | 用途 | 尺寸和帧率 | 目标大小 |
| --- | --- | --- | --- |
| `cam_<ID>.mp4` | NAS 存档 | 1152×700，60 FPS | 约 60% |
| `cam_<ID>__mobile.mp4` | 微信或 QQ 附件 | 576×350，30 FPS | 约 18% |

`ready.json` 记录候选帧、推理帧和过滤计数。成片只播放符合条件的时间点。60 FPS 是播放帧率，录像时间会跳过被剔除的区间。

```sh
PY nas/trajectory_job.py --config config/realtime.json submit 2026-01-01 --start 10:00 --end 10:05 --label cat_a
PY nas/trajectory_job.py --config config/realtime.json status 2026-01-01 --start 10:00 --end 10:05 --label cat_a
PY nas/trajectory_job.py list-ready
PY nas/trajectory_job.py list-ready --before 2026-01-01
PY nas/trajectory_job.py fetch-ready 2026-01-01 --mobile-only
PY examples/smoke_trajectory.py
```

已生成的轨迹按录像日期分页，每页最多九天。取回时优先使用全天成片。聊天渠道加 `--mobile-only`，只转发命令输出的 `MEDIA:` 附件。历史存档只有原版时，提供保存路径。

查询、等待或重试时带上与提交时相同的日期、过滤条件和样式。省略过滤条件即请求全天。可用 `--trail-transparency`、`--trail-fade-after`、`--trail-jump-distance` 自定义样式。若设置 `CAT_CALICO_IDENTITY` 为一个配置中的身份 ID，该身份按播放时间连续在黑、橘、白之间渐变。安装新的模型后保留旧索引，可按需清理和重跑自己指定的日期。

### 轨迹任务状态

```bash
PY nas/trajectory_job.py overview
PY nas/trajectory_job.py monitor
```

`overview` 只读查询。`pending_hours` 只计算已过封存宽限期的小时，`indexed_today` 表示今日已生成的小时索引。`yesterday` 单独显示昨日成片状态和实际存在的文件。闲置心跳超过 3 分钟或工作中心跳超过 30 分钟才标记超时。若需要同时核对 Hermes 任务状态，在子命令后加 `--hermes-home` 和本机的 Hermes 数据目录。`monitor` 将同一份状态写入 `logs/日期.hermes.jsonl`，出现告警时退出码为 1，适合定时巡检。

### QQ 私聊日报

升级后先重启 NAS worker。全天任务完成后，worker 在 `runs/trajectory/logs/notification-outbox.jsonl` 写入一条按录像日期去重的事件。启动时和每 5 分钟补查遗漏记录。QQ 脚本只读取这个队列，根据接收人的回执跳过已成功发送的日期。单日失败仍会处理其他日期，下次执行重试失败项。相关日志在 `logs/日期.qq.jsonl`。

在 Hermes 所在环境用同一任务卷读取结果。先验证一个当前已知的 QQ **私聊** OpenID，该脚本会核对 Hermes 的会话目录。预览无需配置 QQ 登录。将示例日期换成通知开始时间，保留时区。

```sh
PY nas/trajectory_qq.py --jobs runs/trajectory --since 2026-01-01T00:00:00+00:00 --dry-run
PY nas/trajectory_qq.py --jobs runs/trajectory --since 2026-01-01T00:00:00+00:00 --openid "$QQ_PRIVATE_OPENID" --check
```

用 Hermes 的 Python 在脚本目录创建可执行的本地包装脚本 `cat-trajectory-qq.sh`。保留第二条命令的参数，改用绝对路径并移除 `--check`。如容器路径与宿主不同，通过 `--display-root` 指定提醒里显示的 NAS 目录。执行 `hermes cron create 'every 5m' --no-agent --script cat-trajectory-qq.sh --deliver local --name cat-trajectory-qq`，然后在定时任务页面核对消息回执。提醒包含 NAS 保存位置和进盆统计。配置机位映射后，提醒附上缺路诊断，定时任务也会检查最近完成的小时，把结果保存到 `runs/trajectory/logs/last-camera-check.json`。

### 本机 GPU 回放与独立历史查询

```sh
PY workstation/render_trajectory_video.py --recordings private/recordings --date 2026-01-01 --start 10:00:00 --end 10:05:00 --detector training-jobs/run-01/runs/detector/weights/best.pt --classifier training-jobs/run-01/identity/classifier/weights/best.pt --device 0 --output private/replays/replay.mp4
```

录像文件名应为 `YYYYMMDDHHMMSS-时长秒数.mp4`。每秒取 3 帧，每路输出一个 60 FPS MP4，剔除无猫和包含任一身份不确定目标的帧。此命令生成回放与汇总 JSON。如需生成历史查询数据，可在工作站对抽帧目录运行检测和后处理，再把 `history/` 复制到运行 MCP 的机器。此批处理通过几何关联生成临时 track ID。

```sh
PY -m cat_observer.training_cli detect --image-dir private/CVAT/share/rounds/round-01/images --model training-jobs/run-01/runs/detector/weights/best.pt --output private/detections.json
PY -m cat_observer.pipeline_cli run --image-dir private/CVAT/share/rounds/round-01/images --detections private/detections.json --history-dir history --output-dir private/history-run --no-video
```

## 巡检、补充样本与 CVAT 自动标注

```sh
PY nas/catwatch.py --config config/realtime.json --dry-run
PY nas/catwatch.py --config config/realtime.json --show-empty-frames
PY nas/random_frame_review.py sample --count 12 --recordings private/recordings
PY nas/frame_review_round.py create --batch wechat-frames-round-01 --user YOUR_CVAT_USER
PY nas/frame_review_round.py publish --batch wechat-frames-round-01 --task 1 --user YOUR_CVAT_USER
```

巡检使用 go2rtc 的 RTSP 流，默认本机 8554 端口，可配置 `rtsp_base_url`。在 Hermes 定时任务中以 `--no-agent` 运行包装脚本，指定自己的已授权微信私聊为投递目标。微信会话失效时，可以先在同一私聊给机器人发消息，再确认下次投递。使用可选微信编号插件时，将 `plugins/cat-identity-feedback/` 安装到 Hermes 的插件目录，并在网关配置 `CAT_OBSERVER_ROOT`、`CAT_OBSERVER_WEIXIN_DM`。项目路径、`CAT_OBSERVER_PRIVATE`（如设置）与巡检的输出目录在两个进程中必须能访问到同一份数据。

实体补充保存人工确认的猫框裁剪，大图自动或手动进入帧补充队列。CVAT 手工复核预标注后把所有 Job 标为 Completed，再运行 `publish`。把结果带回工作站并用 `--bundle` 训练，或用 `cvat_round.py merge` 合并多个归档。实体补充用 `PY nas/identity_feedback.py private/identity-feedback > confirmed.zip` 导出（在 Linux Bash 执行），解压后把 `manifest.json` 传给 `--identity-samples`。

如果部署的 CVAT Community 支持 Lambda 网关，可在本地 `config/realtime.json` 加入 `cvat_annotation` 对象，包含 `host`、`network`、`port` 和 `classes`，分别填写服务器的私有 Docker 网桥地址、网段、监听端口、与 CVAT 标签一致的注册表路径。启动实时服务后，从 CVAT 网络内验证 `GET /api/functions`，应列出自动标注和矩形框跟踪两个函数。将 CVAT server 和相关 worker 的 `CVAT_SERVERLESS=1`、`CVAT_NUCLIO_HOST`、`CVAT_NUCLIO_PORT`、`CVAT_NUCLIO_INVOKE_METHOD=dashboard` 配到该地址和端口。自动标注前选择当前模型和标签映射。已存在的 CVAT 函数要继续使用时，只为这个项目的独立 CVAT 部署调整 Lambda 地址。

### 私聊批量确认与纠错

在 [安装手册](INSTALL.md#机位映射与私聊反馈) 配好别名和微信插件后，所有猫框都有编号。低置信度自动保存整图时，仍可回复猫框编号。整图编号以 F 开头。

| 私聊输入 | 结果 |
| --- | --- |
| 1001 1002 1003 | 逐个确认模型识别的身份，未知身份提示补名字 |
| 1001 1002 小圆 1003 | 仅将 1002 指定为配置中的小圆，其余按模型身份保存 |
| 1002 xiaoyuan | 用拼音纠正已保存的裁剪，导出时保留原预测和人工标签 |
| F1001 | 将未叠加检测框的原图加入普通帧补充 |

使用 `PY examples/smoke_feedback.py` 可用合成数据验证私聊反馈、机位映射和 CVAT 建批前的两类样本清单。编号有效期为 24 小时。重复确认同一身份不会产生新样本。名字紧跟对应编号，未知名称、编号冲突或错误格式会提示重新输入。

### 离散点补样

在 NAS 上使用拆分模型生成的小时索引。普通帧来自巡检与随机抽帧，离散点来自轨迹中前后均无连续记录的候选。脚本通过家具 CSV 核对实际推理时间轴，排除边界、长时间缺帧和部分遮挡情况。优先复核疑似身份切换和低置信度样本。每组从原录像取前、中、后三张，保留原始录像分组。离散点可能是真实运动，先复核再训练。

```bash
PY nas/trajectory_hard_samples.py --date 2026-01-01
PY nas/trajectory_hard_samples.py --date 2026-01-01 --save
PY nas/trajectory_hard_samples.py --daily
PY nas/frame_review_round.py create-pending --queue both --token-file private/cvat.token
```

第一条只预览。手动保存与自动任务默认最多 12 组。将第三条加入 NAS 定时任务，每小时检查一次。首次从昨天开始，24 个小时索引齐全才处理，等待或失败时保留日期供重试。进度见 `private/frame-review/hard-daily.jsonl`。单独选择 `--queue frames` 或 `--queue hard`，也可用 `--hard-date YYYY-MM-DD` 指定离散点日期。微信帮助菜单 9、11、12 分别创建普通帧、离散点、两类独立任务。拆分训练只在训练集内额外采样中间帧，新增重复样本最多为原训练集的 10%。

### 轨迹中断恢复

Linux NAS 上可选安装 `PY -m pip install ".[workflow]"`。保留原 worker，在同一持久化目录运行以下命令。相同日期、时段、身份和渲染参数对应同一个任务编号。

```bash
PY nas/trajectory_flow.py submit 2026-01-01 --mobile-only
PY nas/trajectory_flow.py resume <thread_id>
PY nas/trajectory_flow.py recover
PY nas/trajectory_job.py overview
```

提交后保留返回的 `thread_id`。调用中断或 Hermes 重启后，`resume` 从 `runs/trajectory/.workflows/` 读取检查点并核对任务结果，`recover` 扫描全部待恢复项。恢复过程不会主动发消息。确认 worker 仍在运行，检查 `runs/trajectory/logs/worker-current.json` 和按日记录的 JSONL。任务失败时先排查录像、权限与模型，再用原参数执行 `trajectory_job.py retry`。

## 常见问题

| 现象 | 核对顺序 |
| --- | --- |
| CVAT 导入后提示清单或源图缺失 | 在 NAS 核对 Task 所用的 `labeling-manifest.json`。复制导出包时保留 `cvat-export.zip`、清单以及相对图片路径。 |
| 拆分脚本找不到足够的身份分组 | 检查每个已配置身份是否至少出现在两组独立录像的完整标注帧中。优先补少数身份或不同时间段的样本。 |
| 家具分割报告标注形状不符 | 在 CVAT 检查家具是否用了多边形，再导出人工复核后的版本。 |
| 家具分割首轮显存增长、每批变慢 | 检查 `nvidia-smi` 和训练日志。在新训练中减少 `--segment-batch`。有检查点时保留原目录和日志。 |
| `--prepare-only` 提示目标数据集已存在 | 如果是恢复同一轮，使用已经准备的 `--output`。新一轮归档旧任务目录或使用另一个数据集根路径。 |
| 本地能查位置，Hermes 查询却超时 | 先在与 MCP 相同的运行环境验证 `/health` 和 `/locate`，再检查容器网络、`--realtime-url` 和 go2rtc 流状态。 |
| 已生成视频，QQ 仍未收到日报 | 检查输出文件、通知队列、QQ 日志与 Hermes 投递回执。若队列为空，确认新版本 worker 已启动，并核对 `--since` 与生成时间。 |

## 数据与许可证

把真实录像、抽帧、标注、身份配置、模型和运行日志放在 `.gitignore` 覆盖的本地目录中。公开项目示例使用合成数据和占位符。机位与房间映射、猫咪档案和服务地址保存在 `config/realtime.json` 和 `private/`。