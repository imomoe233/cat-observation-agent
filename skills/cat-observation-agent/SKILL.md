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
7. 实体补充（Entity Supplement）
8. 查看摄像头巡检合图
9. 将待补帧样本创建成带预标注的 CVAT Task

`help`、`帮助`、`指令`显示上表。安装可选微信插件后，只有明确配置的私聊可以用菜单编号和巡检反馈编号。实时位置用 MCP 返回的 JSON。仅在用户明确要看图时执行巡检合图命令。

## 录像轨迹与猫砂盆

按 README 使用 NAS 的 `nas/trajectory_job.py submit`、`status` 和 `retry`。视频按摄像头分别生成，结果和索引按日期存放。先读取任务状态再回答。`queued` 或 `running` 仍在处理，`complete` 或 `partial` 才有可用成片，说明缺失范围。

录像先采样后识别。默认每秒 3 帧，静止时 1 帧。模型在识别过程中定位猫和猫砂盆，猫中心进入检测框即在同一次扫描中增加到每秒 10 帧，并保留约 1 秒尾部。渲染只使用已写入小时 CSV 的观测位置。任一身份不确定的画面不进入成片，但同帧其余已知身份仍可参与进盆统计。

全天小时记录就绪后，从 `runs/trajectory/index/日期/litter-visits.json` 读取盆内识别帧数和停留超过 5 个原录像秒的次数。重叠的跨摄像头停留区间合并。统计按可用录像覆盖情况报告。QQ 日报脚本只投递文字和 NAS 路径，实际发出以 QQ 回执为准。

## 补充训练样本

帧补充保存整张原图，与随机抽帧结果进入同一个待复核目录。建 CVAT Task 时运行预标注，猫用矩形框和 `cat_id`，家具用多边形并只保留类别。身份低置信度时使用 `uncertain`。只有已 Completed 的帧补充标注才归档为训练包。实体补充保存用户确认的猫框裁剪，用于身份分类。低于 0.70 的巡检候选自动保留整图供复核，保存成功后不显示该图的反馈编号。

## 拆分训练与模型对比

按 [README 的工作站拆分训练](../../README.md#工作站拆分训练与身份方案对比) 从 CVAT 导出包和实体补充累积数据。猫与家具用同一套录像分组。`cat-detect` 保留所有合法猫框，`cat-identity` 只使用已确认的裁剪，`furniture-segment` 只使用已复核的轮廓。`cat-name-detect` 用于对照，跳过含身份不明猫的整帧。报告效果时用同一批留出录像的 `comparison.json`，说明阈值，并区分整图身份召回与裁剪图 Top-1。

训练状态以工作站日志、各模型 `results.csv` 和 `training-summary.json` 为准。训练完成要能定位到最佳权重，早停时报告实际轮数。使用原输出和数据集目录恢复上一轮。工作站产出的 `.pt` 是训练产物，生产模型版本以 NAS 服务实际加载的模型为准。启用拆分模式后，验证实时定位、录像识别、猫砂盆统计与 CVAT 预标注的输入输出。

安装、部署和执行命令见仓库 README。授权仅限明确指定的私聊。
