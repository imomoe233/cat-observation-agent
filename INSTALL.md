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

撤销时使用客户端自己的方式移除该 MCP 条目并重载。训练、录像及模型数据保留在安装者自己的目录。
