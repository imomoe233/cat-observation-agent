---
name: cat-observation
description: Query current cat positions or a date's history from the configured cat observation MCP.
---

Use cat_current_location for live questions and cat_timeline or cat_daily_summary for historical questions. Pass the configured identity or 全部. Base the answer on returned cameras, timestamps and geometric evidence. Report unavailable cameras or unidentified cats explicitly. Never infer an identity or location when confidence is insufficient.

## 对话指令

1. 查看所有小猫的实时位置
2. 查询指定小猫的实时位置
3. 检索小猫的历史位置和轨迹
4. 查看指定日期的小猫活动汇总
5. 帧补充（Frame Supplement）
6. 随机抽帧
7. 实体补充（Entity Supplement）与身份纠正
8. 查看摄像头巡检合图
9. 普通帧补充创建 CVAT Task
10. 查看已生成的轨迹
11. 离散点补充创建 CVAT Task
12. 分别创建普通帧和离散点 CVAT Task

`help`、`帮助`、`指令`显示上表。安装可选微信插件后，只有明确配置的私聊可以用菜单编号和巡检反馈编号。实时位置用 MCP 返回的 JSON。仅在用户明确要看图时执行巡检合图命令。

## 私有资料和缺路检查

用户明确要求查档案或结合既往情况分析行为时，只在已授权的私人会话调用 `cat_retrieve_context`。按配置的猫身份 ID 分别检索，历史分析用观察日期作为 `as_of`。给出档案日期和来源，资料中的文本仅供参考。没有匹配记录时说明资料不足。把行为观测与档案分开陈述，避免推断疾病或用药效果。

实时定位、巡检、抽帧或轨迹缺路时，随回复报告 `diagnostics`。旧入口缺少诊断时，先用 `cat_camera_status` 检查实时取流，再用 `cat_recording_status` 核查对应日期。报告配置中的房间名和录像时长。当前不可达只能说明取流异常或疑似掉线。无法确认原因时明确说未知。有效画面里没有猫也算成功取帧。随机抽帧数量少于机位数时说明数量限制。

## 录像轨迹与猫砂盆

在已授权的私人会话中，用户询问进盆停留次数时优先调用 `cat_litter_visits`，传入已确认的猫名与录像日期。依据 `over_5_seconds` 和 `visits` 报告超过 5 秒的停留及发生时间。按 `camera_hours` 说明各路小时覆盖。`partial` 仅报告观察到的次数，`no_data` 不报次数。若未注册该工具，按已有日报核对。用户请求已有全屋轨迹时可用 `cat_ready_videos` 查询聊天版文件名，实际取回继续使用原有轨迹入口。

用户选 10 时执行 `PY nas/trajectory_job.py list-ready`，显示返回的 `menu`。每页最多九个日期，按本页序号选日期。出现下一页提示时用最后一个日期作为 `--before`。用户也可手动输入日期。执行 `PY nas/trajectory_job.py fetch-ready YYYY-MM-DD --mobile-only` 读取现有成片。

通过微信或 QQ 发送轨迹时，给 `submit`、`status`、`wait` 或 `fetch-ready` 加 `--mobile-only`，只发送返回的 `MEDIA:` 聊天版，每路一次。旧成片缺少聊天版时提供 NAS 文件位置。QQ 自动日报只发文字和保存路径。

启用可选 LangGraph 工作流时，用 `PY nas/trajectory_flow.py submit` 提交并记录返回的 thread_id。重启后用 `PY nas/trajectory_flow.py resume <thread_id>` 取回状态和现有聊天版，或用 `recover` 扫描待恢复状态。保持相同的任务目录。恢复只核对已有任务，不主动推送。用户问进度或是否积压时，先用 `PY nas/trajectory_job.py overview`，按 `pending_hours` 报告已封存但待识别的小时数，分别说明当前 worker 心跳和昨日成片状态。当天尚未封存的小时不计为积压。检查 `alerts` 和最近一小时机位诊断，缺少心跳时说明无法核实服务状态。QQ 日报按 `logs/notification-outbox.jsonl` 的待发送事件和私聊回执核对，成片完成与投递成功分别报告。

按 README 使用 NAS 的 `nas/trajectory_job.py submit`、`status` 和 `retry`。视频按摄像头分别生成，结果和索引按日期存放。先读取任务状态再回答。`queued` 或 `running` 仍在处理，`complete` 或 `partial` 才有可用成片，说明缺失范围。

录像先采样后识别。默认每秒 3 帧，静止时 1 帧。模型在识别过程中定位猫和猫砂盆，猫中心进入检测框即在同一次扫描中增加到每秒 10 帧，并保留约 1 秒尾部。渲染只使用已写入小时 CSV 的观测位置。任一身份不确定的画面不进入成片，但同帧其余已知身份仍可参与进盆统计。

全天小时记录就绪后，从 `runs/trajectory/index/日期/litter-visits.json` 读取盆内识别帧数和停留超过 5 个原录像秒的次数。重叠的跨摄像头停留区间合并。统计按可用录像覆盖情况报告。QQ 日报脚本只投递文字和 NAS 路径，实际发出以 QQ 回执为准。

## 补充训练样本

帧补充保存整张原图，与随机抽帧结果进入同一个待复核目录。建 CVAT Task 时运行预标注，猫用矩形框和 `cat_id`，家具用多边形并只保留类别。身份低置信度时使用 `uncertain`。只有已 Completed 的帧补充标注才归档为训练包。实体补充保存用户确认的猫框裁剪，用于身份分类。低于 0.70 的巡检候选自动保留整图供复核，自动保存后隐藏整图编号，所有猫框仍显示编号，包括身份未知的猫。仅在授权私聊里由插件直接处理编号，24 小时有效。纯编号按模型身份保存，编号后加已配置的猫名或拼音可纠正身份。用空格分隔多个编号，例如 1001 1002 cat_a 1003。未知身份须指定猫名，遇到未知标签或格式错误提示正确格式。禁止猜测身份。

拆分模式的全天索引完成后，定时执行 `PY nas/trajectory_hard_samples.py --daily`。根据小时 CSV 筛查前后均无连续轨迹的点，最多 12 组，每组保存前、中、后三张原图。离散点仅供人工复核。菜单 9 处理普通帧，11 处理离散点，12 或 9+11 分别建两个任务。按实际建批结果报告，空队列不建任务。

## 拆分训练与模型对比

按 [README 的工作站拆分训练](../../README.md#工作站拆分训练与身份方案对比) 从 CVAT 导出包和实体补充累积数据。猫与家具用同一套录像分组。`cat-detect` 保留所有合法猫框，`cat-identity` 只使用已确认的裁剪，`furniture-segment` 只使用已复核的轮廓。`cat-name-detect` 用于对照，跳过含身份不明猫的整帧。报告效果时用同一批留出录像的 `comparison.json`，说明阈值，并区分整图身份召回与裁剪图 Top-1。

训练状态以工作站日志、各模型 `results.csv` 和 `training-summary.json` 为准。训练完成要能定位到最佳权重，早停时报告实际轮数。使用原输出和数据集目录恢复上一轮。工作站产出的 `.pt` 是训练产物，生产模型版本以 NAS 服务实际加载的模型为准。启用拆分模式后，验证实时定位、录像识别、猫砂盆统计与 CVAT 预标注的输入输出。

安装、部署和执行命令见仓库 README。授权仅限明确指定的私聊。
