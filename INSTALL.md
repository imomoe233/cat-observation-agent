# 安装 Cat Observation Agent

在 Codex 中打开仓库根目录，可以输入「按 INSTALL.md 安装小猫观察 Agent，先用合成数据验证，给我列出连接真实设备所需的空白配置」。默认演示只启动只读 MCP 进程，使用 `cat_a` 和 `camera_1` 两个示例标识。

## 1. 先跑通演示

准备 Python 3.11–3.13。在仓库根目录执行 `python install.py`，Windows 也可用已安装的 `py -3.11 install.py`。成功时会打印 `Ready`，并在真实 MCP stdio 查询结果中显示 `quality: synthetic_demo`。安装只使用仓库里的 `.venv`。演示无需摄像头、模型权重或 API 密钥。

本文的 `PY` 表示 `.venv/bin/python` 或 Windows 的 `.venv\Scripts\python.exe`。

## 2. 连接 Codex 或 Hermes

| 客户端 | 安装器生成的本机片段 | 验收 |
| --- | --- | --- |
| Codex | `private/mcp.codex.toml`，把 `cat-observation` 段合并进当前工作区可信的 `.codex/config.toml` 或用户的 `~/.codex/config.toml` | 重新载入会话，确认看到 `cat_current_location` |
| Hermes | `private/mcp.hermes.yaml`，把 `cat-observation` 条目合并进当前配置的 `mcp_servers` | 重新载入 MCP 或启动新的 Hermes 会话 |

初次可以问「用小猫定位工具查演示猫 cat_a 现在在哪」。正常返回模拟的沙发位置。演示历史资料为空，工具可以返回暂无历史。换机器时重新生成片段。客户端连接方式见 [Codex MCP 文档](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) 与 [Hermes MCP 文档](https://hermesagent.com/docs/user-guide/features/mcp)。

## 3. 准备真实设备和权重

在 NAS 运行 `python3 install.py --role nas`，准备 FFmpeg、FFprobe 和可访问摄像头的 go2rtc。需要自己标注时按 README 部署 CVAT。在 GPU 工作站运行 `python install.py --role workstation`，随后按「训练与发布顺序」抽帧、标注、准备数据、训练、导出 OpenVINO，再把自己的模型部署到 NAS。

| 位置 | 安装后填写的内容 |
| --- | --- |
| `config/detection-classes.json` | 把示例 `cat_a`、`cat_b` 换为自己的 `cat_id`。确认家具类别与 CVAT 对应 |
| `config/realtime.json` | 填 `snapshot_base_url`、`streams`、时区，以及当前模型的路径和类别顺序。`camera_rotations` 可按流名与录像摄像头编号填 `180` |
| 模型路径 | 组合模式填 `segmenter`、`detector`、`classifier`，并分别填 `segmenter_names`、`detector_names`、`classifier_names`。拆分模式填 `cat_detector`、`furniture_segmenter`、`classifier`，并填 `furniture_segmenter_names`、`classifier_names`。类别顺序与各自的 OpenVINO `metadata.yaml` 一致 |
| 录像与输出 | 通过 `--recordings` 指定实际录像根目录，按 README 设置时区。工作器需要对结果目录的写入权限 |
| 可选私聊和标注 | CVAT 地址与账户、微信私聊标识、QQ 私聊 OpenID 按对应功能填写。渠道凭据使用安装者自己的运行环境 |

上表里的配置由安装者填写。生成的空白配置文件和模型保存在 Git 忽略路径。没有权重时继续使用演示即可。

## 4. 验证真实连接

1. 在 NAS 从仓库根目录执行 `PY nas/realtime_service.py --config config/realtime.json`。在运行服务的机器访问 `http://127.0.0.1:8787/health` 与 `/locate`，分别核对模型成功加载、各路摄像头抓帧和位置输出。
2. 更新客户端的 MCP 条目。移除演示参数 `--demo`，填入 `--realtime-url` 和真实的 `--history-dir`。地址与路径以 **运行 MCP 子进程的环境** 为准。只做实时查询时可以给历史目录留一个空的本地路径。
3. 有录像时按 README 启动 NAS worker，并用几分钟的短窗口验证采样、CSV、成片。设备、权重和命令故障优先按 [README 的常见问题](README.md#常见问题)排查。

## 机位映射与私聊反馈

把以下示例字段合并到自己的 `config/realtime.json`。用真实的配置替换示例值，保留模型类别与模型元数据中一致的顺序。机位、身份、路径和私聊信息只保存在本地。

```json
{
  "streams": {"camera_1": "示例房间"},
  "source_streams": {"camera_1": "live_1"},
  "recording_ids": {"camera_1": "cam_demo"},
  "recording_aliases": {"dev_demo/cam_new": "cam_demo"},
  "camera_rotations": {"camera_1": 180, "cam_demo": 180},
  "font_path": "",
  "classifier_names": ["cat_a", "cat_b"],
  "identity_aliases": {"小圆": "cat_a"}
}
```

`streams` 的键是固定机位，值是显示名。`source_streams` 指向实际 go2rtc 流，缺省沿用机位键。`recording_ids` 关联历史 CSV 和视频里的稳定摄像头 ID。更换录像目录时，在 `recording_aliases` 用 `dev_demo/cam_new`、`cam_new` 或直接存放日期目录的 `dev_demo` 映射到历史 ID。设备与摄像头组合优先。中文标题需在 `font_path` 填本机可读的中文字体路径。配置改动后重启相关服务和 worker。

疑似实时流故障时，执行 `PY nas/restart_go2rtc.py --check` 验证每路 JPEG。确需重启时，使用 `PY nas/restart_go2rtc.py --restart`。重启会短暂中断全部实时流，脚本会等待 go2rtc 恢复并逐路验证。若需要定时维护，请由 NAS 按实际使用时间安排该命令。

使用微信反馈时，给巡检和 Hermes 插件所用的 Python 环境安装 `PY -m pip install ".[feedback]"`。中文别名自动生成无声调拼音，重名或多音字可显式配置拼音别名。按 README 安装插件并配置授权私聊。要从菜单建 CVAT 任务，配置 `CAT_OBSERVER_CVAT_TOKEN_FILE` 为仅服务账号可读的登录令牌文件，并设置 `CAT_OBSERVER_CVAT_URL`、`CAT_OBSERVER_CVAT_USER`。网关解释器需能运行 NAS 预标注脚本。启动后用 `help` 核对 12 项菜单。按 [README](README.md#离散点补样) 安排离散点定时任务。

启用 [轨迹中断恢复](README.md#轨迹中断恢复) 时，Hermes 和 worker 需共享同一持久化任务目录，确保两方都能读写新建目录、检查点及成片。建议使用同一服务账号，或使用共享组并给任务根目录设定组继承权限。新建成片和任务状态文件在 Linux 下使用 0660。使用独立账号时也需为检查点、日志和临时文件配置共享组的默认访问权限。

## 可选的机位检查与档案检索

在 `config/realtime.json` 中为每个实时流填一个显示名和录像目录名。按实际配置替换以下示例，保留原有模型字段。所有进程使用同一 `CAT_OBSERVER_TIMEZONE`，与录像文件名的时区一致。默认 UTC。

```json
{
  "streams": {"camera_1": "room_a", "camera_2": "room_b", "camera_3": "room_c"},
  "recording_ids": {"camera_1": "cam_a", "camera_2": "cam_b", "camera_3": "cam_c"},
  "rtsp_base_url": "rtsp://127.0.0.1:8554"
}
```

在真实部署的 MCP 客户端配置中添加 `--camera-config` 和配置文件绝对路径，再选择一种录像访问方式。

- MCP 能直接读录像目录时，添加 `--recordings-dir` 和只读目录绝对路径。
- 使用 Linux 抽帧服务时，添加 `--review-dir` 和共享套接字目录绝对路径。以下示例使用默认目录供巡检和轨迹查询检查录像。

```sh
PY nas/random_frame_review.py serve --recordings private/recordings --review private/frame-review
```

运行 MCP 的账号需要读取私有配置，使用套接字时还需有权连接该套接字。重载客户端后调用 `cat_camera_status` 和 `cat_recording_status`，核对流名、录像编号和时长。后者使用 `date=YYYY-MM-DD`，按非空且已结束的 MP4 文件名统计。跨午夜片段只计当天部分，同一路重叠时段只算一次。各路合计可以超过 24 小时。取帧缺路时查看 `diagnostics`。

仅在授权的私人部署中加 `--knowledge-dir` 和 `private/knowledge` 的绝对路径。每只猫一个 UTF-8 JSONL 文件，文件名使用配置里的小写英文身份 ID，例如 `cat_a.jsonl`。每行一条事实，类别为特点、疫苗、绝育、健康、用药或其他。下面是虚构记录。

```jsonl
{"date":"2026-01-01","category":"特点","text":"习惯在午后休息。"}
{"date":"2026-01-02","category":"健康","text":"当日观察到打喷嚏。"}
```

用 `cat_retrieve_context` 传入 `cat_name`、可选 `category`、`query`、`start_date` 和 `as_of`。按猫和日期过滤后，用本地 TF-IDF 排序，空查询按日期倒序。结果包含来源文件名和行号。档案修改后下次查询即生效。执行 `PY examples/smoke_mcp.py` 可验证工具发现和合成数据检索。

撤销时使用客户端自己的方式移除该 MCP 条目并重载。训练、录像及模型数据保留在安装者自己的目录。
