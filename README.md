# Cat Observation Agent

多摄像头猫咪定位、轨迹回放和猫砂盆活动统计。NAS 使用 OpenVINO 做检测、分割和身份分类，按小时把录像识别结果写入 CSV。Hermes 或其他 MCP 客户端读取结构化的实时定位结果。CVAT 负责人工复核，工作站训练并导出模型。

[完整伪代码](#小猫-agent-完整伪代码) · [安装与验收手册](INSTALL.md) · [给 Codex 的项目说明](AGENTS.md) · [训练与发布](#训练与发布顺序) · [拆分训练](#工作站拆分训练与身份方案对比) · [离线轨迹](#nas-小时识别每日轨迹和进盆统计)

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

## 小猫 Agent 完整伪代码

从 `接收消息` 开始读。下面把对话、工具、后台服务和训练写在同一段伪代码里，中文函数名表示职责，英文名称对应源码或数据字段，实际入口见文末。各入口由不同事件触发。用户提问只走匹配的分支，后台识别、通知和人工训练各自有独立的启动条件。

第一次阅读可以直接搜索 `例 A()`，沿着 `call_0` 找到进盆查询，再反向追踪日报和小时索引。第二次搜索 `例 B()`，观察同一个任务编号在暂停、重启和取回时对应哪些文件。

以「查某只猫昨天的进盆记录，结合档案，再给我轨迹」为例。LangChain 可通过 MCP 查统计、档案和已有成片。若要生成视频，由 Hermes 按用户请求走轨迹任务入口。LangChain 的 `create_agent` 内部有模型与工具循环，项目另写的 LangGraph 轨迹图负责长任务恢复。两条路径通过同一份录像产物衔接。

~~~text
# 入口由外部事件选择，下面的函数是同一个系统中的不同执行路径。
# 例 A 从「接收消息」追踪到「每日问答」及三个 MCP 工具。
# 例 B 从「轨迹任务」追踪到「状态图推进」和「NAS worker」。
# 两个例子在末尾使用同一天的合成数据，便于核对同名字段。

# 共享配置与数据约定
配置 = 读取部署者提供的时区、机位映射、旋转角度、模型路径、类别顺序、阈值和授权范围
机位 = 用稳定的录像 ID 关联实时流名、录像目录别名与房间显示名
任务根 = runs/trajectory
小时目录(日, 时) = 任务根/index/日/时
进盆日报(日) = 任务根/index/日/litter-visits.json
全天成片(日) = 任务根/videos/日/daily
录像刻度 = 从本地午夜起算，每秒 30 刻度
播放帧率 = 存档版 60 FPS，聊天版 30 FPS
# 普通历史记录、录像小时索引、档案、工作流检查点、通知回执分别持久化。

# 部署端绑定的参数和请求中可变的参数
# streams[stream] → 房间显示名，source_streams[stream] → go2rtc 实际流名
# recording_ids[stream] → 稳定机位 ID，recording_aliases[设备/源目录] → 稳定机位 ID
# camera_rotations[stream 或机位 ID] → 旋转角度，classifier_names → 分类器输出顺序
# allow_profile 与 allow_video 由可信宿主设置，模型不能把它们改成 true。

启动():
    读取 realtime.json，检查 streams 与 recording_ids 的键一致、各机位独立
    若配置 cat_detector:
        加载 cat_detector、furniture_segmenter、classifier
        检查家具标签中没有 cat，分割输出通道数量与类别表一致
    否则:
        实时服务加载 segmenter 和 classifier，离线 worker 使用 detector 和 classifier
    验证 classifier 输出维度等于 classifier_names 的长度，失败则停止启动
    NAS 定位服务公开 /health 和 /locate，worker 按需加载 OpenVINO 模型
    MCP 服务注册实时定位、最近位置、历史时间线、历史汇总
    若配置机位检查: 注册 cat_camera_status 和 cat_recording_status
    若配置私有档案: 注册档案检索，默认 TF-IDF，可选本地 BGE
    若配置轨迹目录及预期机位: 注册进盆查询、已有成片查询
    Hermes 连接 MCP，加载项目指令和可选微信插件
    NAS worker 独立运行，读取只读录像源，写入持久化任务目录
    若启用 LangGraph 恢复: 启动时可执行 recover，核对未结束任务
    按部署配置安排巡检、离散点补样、轨迹监测和 QQ 私聊提醒

# 运行时入口
# 消息 → 接收消息；定时轮询 → NAS worker / 定时通知与监控 / 每日离散点补样
# 人工审核结束 → 导出训练包；工作站收到训练命令 → 工作站训练与发布

接收消息(会话, 原文):
    # 会话包含渠道、私聊或群聊、会话标识。原文是用户消息，不能充当授权依据。
    若使用微信插件: 按会话核对允许的私聊标识，过期菜单编号不作为菜单选择
    若来自已授权微信私聊:
        若为 help / 帮助 / 指令: 返回 12 项菜单，开启 10 分钟菜单窗口
        若窗口内选 9 / 11 / 12 或 9+11: 返回 创建 CVAT 任务(普通帧 / 离散点 / 两类)
        若选 7: 处理实体补充，缺编号则提示输入
        若为 F 编号: 保存对应无框原图，进入普通帧队列，返回保存状态
        若为猫框编号或编号加猫名: 返回 处理身份反馈(原文)
        若为其他有效菜单项: 将选项和参数转换为任务说明
        # 1/2 对应全部或单猫定位，3/4 对应历史查询，5 对应整图，6 对应抽帧。
        # 8 对应合图，10 对应已生成轨迹。没有匹配到反馈格式时交给正常对话。
    若涉及私有档案、样本或视频: 先核对授权范围，未获授权则拒绝
    # 私聊权限由宿主或插件控制。MCP 工具本身只接收业务参数，未传入聊天账号。
    若日期、猫名或必要参数有歧义: 先追问，按录像时区解析“今天”和“昨天”
    若使用独立 LangChain 每日问答客户端:
        宿主构造 Scope(cat, day, allowed_cats, allow_profile, allow_video)
        返回 每日问答(Scope, 原文)
    # 现有 Hermes 和独立 LangChain 客户端是两种入口，下面是 Hermes 路径。
    否则: 由 Hermes 根据项目指令选择已注册的 MCP 工具或相应脚本
        实时位置       → cat_current_location(猫名或全部)
        最近历史位置   → cat_latest_locations(条数)
        历史轨迹事件   → cat_timeline(日期, 可选临时轨迹 ID, 条数)
        历史活动汇总   → cat_daily_summary(日期)
        进盆次数与时间 → cat_litter_visits(猫名, 日期)，缺少工具时核对已有日报
        档案背景       → cat_retrieve_context(猫名, 检索词, as_of=观察日)
        查看合图       → 巡检(显示空画面参数)
        随机抽帧       → 随机补帧(数量)
        查询轨迹进度   → overview() 或按任务参数查 status
        查看已有轨迹   → 查询已有轨迹菜单(日期游标) → fetch-ready(日, 仅聊天版)
        请求生成轨迹   → 轨迹任务(日期, 时间段, 筛选身份, 绘制参数)
    若请求涉及多个问题: 分别获得需要的证据，再合并结果
    若当天只有部分机位有记录: 说明哪些时段或机位缺失
    若用户询问身体状况: 区分观察事实和历史背景，说明数据无法支持诊断
    根据工具结果组织答复，说明时间、机位、未知身份、缺失区间与证据来源
    明确要求视频时，按实际 MEDIA 附件每路发送一次，缺少聊天版时说明保存位置

每日问答(授权范围, 问题):
    # 对应 daily_agent.py。身份与日期由宿主在进入函数前确定。
    若 Scope.cat 不属于 Scope.allowed_cats: 抛出 PermissionError，结束请求
    固定猫名 = Scope.cat，固定日期 = Scope.day.isoformat()
    evidence = {}，trace = []                    # 只存活于本次请求
    # 名称相同的工具在两个层面有不同参数。模型只看到左侧，MCP 收到右侧。
    工具集 = {cat_litter_visits() → MCP 调用(固定猫名, 固定日期)}
    若允许读取档案: 加入 cat_retrieve_context(query) → MCP 调用(固定猫名, 截止日, query, limit=3)
    若允许查看视频: 加入 cat_ready_videos() → MCP 调用(固定日期)
    每个工具用 StructuredTool.from_function(coroutine=异步函数, name, description, args_schema) 封装
    NoArguments = 空参数结构，extra="forbid"
    ProfileQuery = 仅允许 query，1 至 200 个字符，extra="forbid"
    schemas = {工具.name: 工具.args_schema}
    # 没有档案或视频授权时，对应工具不进入 tools 和 schemas。
    Agent = create_agent(模型, 工具集, 系统提示词, 校验与审计中间件, 工具调用上限=4)
    # 以下循环由 Agent.ainvoke 执行，框架内部使用 LangGraph。
    调用 Agent.ainvoke({"messages": [{"role": "user", "content": 问题}]}, {"recursion_limit": 12})
    # 下面展开这一次调用的内部循环。实际代码只调用一次 ainvoke。
    消息 = [HumanMessage(问题)]
    重复直到模型结束或到达调用上限:
        回复 = 模型(消息, 工具名称、说明和参数结构)
        消息追加 AIMessage(回复)
        若无 tool_calls: 结束循环
        对回复中的各个工具请求，允许并行执行:
            # 例如 call_0 = {name: "cat_litter_visits", args: {}, id: "call_0"}
            调用结果 = 审计并执行(工具请求, schemas, evidence, trace, Scope)
            消息追加 ToolMessage(content=调用结果, tool_call_id=工具请求.id)
        # 下一轮模型能看到本轮工具返回值，按需继续调用或输出最终消息。
    若 evidence 中无 cat_litter_visits: trace 追加该工具的 not_called 标记
    # 模型最后的自由文本不参与计数。程序读取 evidence 生成最终报告。
    报告 = 格式化报告(Scope, evidence)
    返回 {answer: 报告, trace: trace, evidence: evidence}

格式化报告(Scope, evidence):
    首行写入观察日期与猫名
    若进盆工具状态为 ok 或 partial:
        写入 over_5_seconds 和各机位的 camera_hours / 24
        若 partial: 追加“录像覆盖不完整，无法确认全天总次数”
        对每条 visit: 将 start_seconds 换算为 HH:MM:SS，显示 duration_seconds
    否则: 写入“没有可核实的进盆统计，无法确定次数”
    若 Scope.allow_profile:
        只在档案状态为 ok 时引用 date、text 和 source，缺少记录则说明暂无可引用背景
    若 Scope.allow_video:
        只列已取得的全屋聊天版文件名，缺少文件则说明暂无可取回的轨迹
    返回拼接后的文本

审计并执行(工具请求, schemas, evidence, trace, Scope):
    开始计时，name = 工具请求.name，调用结果 = 空
    尝试:
        若 name 不在 schemas: 拒绝调用
        用 schemas[name].model_validate(工具请求.args) 校验原始参数
        若 name 是进盆或成片查询且 evidence 中已有同名结果: 调用结果 = evidence[name]
        否则:
            将 Scope 中的猫名、日期注入参数，调用 MCP，限时 15 秒
            若超时或工具不可用: 生成错误结果，跳至审计记录
            若不是字典或状态不在允许集合: 生成格式错误，跳至审计记录
            若为进盆查询且状态为 ok / partial:
                验证 visits 是列表、camera_hours 是字典、over_5_seconds 等于事件数
            若为档案查询且状态为 ok:
                验证 cat_name 和 as_of 与 Scope 匹配，每条记录的 date 不晚于观察日
            若为录像查询且状态非 error: 验证 date 与固定日期一致
            若校验失败: 生成错误结果，跳至审计记录，不覆盖已核实证据
            调用结果 = 本次校验后的结果，evidence[name] = 调用结果
        # 档案查询按检索词重新执行，同名工具在证据表中保留最近一次通过校验的结果。
    捕获参数、权限或执行异常: 生成带原调用 ID 的错误 ToolMessage
    审计记录: 追加 {tool: name, status: 调用状态, elapsed_ms: 已用毫秒数}，返回调用结果
    # 校验失败时给模型错误信息，报告只读取通过校验的 evidence。
    # 并行调用的 trace 顺序取决于实际完成时间，消息靠 tool_call_id 对应。

MCP 调用(工具名, 参数):
    客户端连接时用 tools/list 发现可用工具，调用时用 tools/call 传入校验后的参数
    服务端执行对应函数，返回结构化结果或错误状态
    # 开源演示通过 stdio 子进程建立 ClientSession，读取 isError 和 structuredContent。
    # 私有学习版使用 MCP 2 客户端，对应字段为 is_error 和 structured_content。
    # 模型的 tool_call_id 用于关联消息，MCP 请求 ID 由协议客户端管理。

cat_current_location(猫名):
    调用 NAS 定位服务 /locate，限时 45 秒
    若猫名不是“全部”且不在模型类别表: 拒绝未知身份
    # 公开示例使用 cat_a 等身份 ID。私有部署会将本地别名映射到录像标签。
    并行抓取各路 go2rtc 最新帧，按配置旋转，每路最多尝试两次
    抓帧时按 source_streams 查实际流名，取 JPEG 后解码，失败记录 capture=error
    取帧成功时记录 capture=ok、width_px、height_px 和 aspect_ratio
    对推理调用加锁，避免并发访问同一模型实例
    对每个成功机位:
        猫框, 家具轮廓 = 识别物体(画面)
        对每个猫框:
            身份, 分数 = 裁剪猫框并分类(画面, 猫框)
            分数低于配置阈值时标记未知，指定猫查询只保留已确认的匹配
            计算猫框中心、归一化坐标及中心到家具轮廓的有符号距离
            轮廓内或边界上时距离记为 0，轮廓外取到边界的最短距离
            选最近轮廓，按包含关系、距离和方向生成二维位置描述
            若中心在轮廓内且家具支持内部描述: 标记 inside_or_on
            若轮廓外距离不超过画面对角线的 12%: 标记 near，按主轴给出方向
            若更远: 标记 nearest；没有家具时标记 furniture_not_detected
            保存时间、房间、框坐标、置信度和位置证据
    记录每路抓帧状态和画面尺寸，按检测分数 × 身份分数排序
    若缺路且已启用诊断: 检查实时取流和当日录像，报告失败原因或未知
    返回 {status: found 或 not_found, captured_at, observations, camera_status, quality}
    每条 observation 含 cat_name、identity_status、camera、bbox_px、center_ratio、
        cat_confidence、identity_confidence、location
    有效画面未命中、身份未知和抓帧失败分别说明，服务异常返回 error

cat_camera_status():
    并行探测各路实时取流，返回成功、不可达或未知及对应原因

cat_recording_status(日期):
    直接读取授权的录像根目录，或通过 .random-frame.sock 请求抽帧服务
    按时区筛选已结束的录像片段，按机位合并重叠时段，返回首末时间、片段数和去重时长
    跨午夜片段只计当天部分，各机位时长相加可能超过 24 小时
    若实时可取帧但没有录像: 报告该日期未保存录像
    若实时可取帧且有录像但本次缺路: 报告原因未知
    若实时流不可达: 报告取流异常或疑似掉线，另列已保存时长

识别物体(画面):
    若为拆分模式: 在同一画面分别运行猫检测和家具分割
    若为组合模式: 按入口使用联合分割或离线检测，按类别拆出猫和家具
    返回猫框、家具框或轮廓及各自置信度

裁剪猫框并分类(画面, 猫框):
    拆分模式将框四边各向外扩展原宽高的 12%，裁剪到图像边界
    若裁剪为空: 返回未知和分数 0
    按分类器输入尺寸预处理，执行分类，按 classifier_names 取最高分身份
    返回身份与置信度，调用方按各自阈值决定是否接受

历史查询与历史数据准备(日期, 临时轨迹 ID):
    离线导入时，独立历史流水线将检测结果按录像分组，关联临时轨迹并生成区域事件
    导入时将运行记录、观测、轨迹和事件写入按日历史 CSV，查询只读这些记录
    cat_latest_locations 读取最近观测，cat_timeline 读取指定日事件
    cat_daily_summary 聚合历史记录，缺少运行记录时说明无数据
    # 进盆统计走下方的录像小时索引，临时轨迹 ID 不能直接当作猫名。

cat_retrieve_context(猫名, 检索词, as_of, 可选类别和起始日):
    校验身份 ID、日期范围和查询长度，读取该猫的 JSONL 档案
    每行读取 {date, category, text}，检查 JSON 格式、类别和正文长度
    先按日期和类别筛选，保留原文、日期和来源行号
    source = 猫名.jsonl:行号，起止日期均包含当天
    若没有符合条件的记录: 返回 no_data，records=[]
    若检索词为空: 按日期倒序
    否则若用 TF-IDF: 对中文双字词和英文词计算稀疏向量余弦相似度
    否则若用 BGE: 本地 ONNX 编码候选文本和带检索前缀的查询，取 CLS 并归一化
        文档输入 = 类别 + 空格 + 正文，查询输入 = 检索前缀 + 用户检索词
        每批最多 16 条，每条最多 512 token，按批填充并传入注意力掩码
        从 last_hidden_state[:, 0, :] 提取 CLS，按 L2 范数归一化
        缓存文档向量，按文档向量与查询向量点积降序排列
        缓存键为候选文本元组，最多保留 16 组，文本变化时重新编码
    返回 {cat_name, as_of, status, records: 前 limit 条}，档案文本仅作资料
    # TF-IDF 无词项重叠会跳过该条，BGE 按相似度排序，二者可能返回不同记录。

cat_litter_visits(猫名, 日期):
    读取进盆日报(日期)，校验版本和录像时间轴
    若没有报告或对应身份: 返回 no_data
    要求 schema_version=2、duration_basis=recording_timeline、timeline_fps=30
    camera_hours = {每个预期机位: 0}，covered_hours = 0
    对小时 00 到 23:
        读取 ready.json，若不存在或 litter_observations 为假: 跳过
        本小时有效 = false
        对每个预期机位:
            stats = ready.cameras[机位]，缺失时按空记录处理
            若 analyzed_frames > 0 且没有 decode_failed_clips，且机位 CSV 非空、非符号链接:
                camera_hours[机位] += 1
                本小时有效 = true
        若本小时有效: covered_hours += 1
    # 两路同时有效的 1 小时，只给 covered_hours 加 1，各自的 camera_hours 都加 1。
    若没有有效小时: 返回 no_data
    visits = []
    对 report.cats[猫名].visits 中的每个区间:
        校验 0 <= first_slot <= last_slot < 86400 × 30
        若 last_slot - first_slot > 150:
            visits 追加 {start_seconds: first_slot / 30, end_seconds: last_slot / 30,
                        duration_seconds: (last_slot - first_slot) / 30}
    若 visits 长度与 report.cats[猫名].over_5_seconds 不一致: 返回 error
    # 有覆盖但 visits 为空时才可报告已观察到 0 次。缺报告时不返回次数。
    若日报不完整或任一机位不足 24 个有效小时: 返回 partial、各路覆盖和已观察事件
    否则: 返回 ok、各路覆盖、次数与事件起止时间
    # 24 个有效小时只说明每小时有记录，不能保证每秒都有录像。

cat_ready_videos(日期):
    读取全天成片(日期)/state.json，文件缺失时返回 no_data
    若还在排队或运行: 返回当前状态
    若状态为 failed / no_video / no_recordings: 原样返回该状态
    若已完成或部分完成:
        对每个预期机位，检查 state.completed[机位].mobile_file
        只接受与机位 ID 对应的文件名，例如 cam_a__mobile.mp4
        文件存在、非空且不是符号链接时加入 files
        无文件返回 no_data，缺路或部分完成返回 partial，否则返回 ok
    返回 {status, date, files}
    # 该工具不触发渲染。实际附件由 fetch-ready 或轨迹任务输出。

查询已有轨迹菜单(日期游标):
    扫描 complete / partial 的任务，保留有实际存档文件的日期
    按日期倒序去重，每页最多 9 个日期，显示相对日期和星期
    若有下一页: 序号 10 使用本页末尾日期作为 before 再查询
    用户选择本页序号或输入日期后执行 fetch-ready
    优先选择完整的全天任务，再按布局和更新时间选择，缺少全天任务时列出已有片段
    核验聊天版对应的存档文件和文件名，输出 MEDIA 路径及机位诊断

轨迹任务(请求):
    校验日期、时间范围和猫名，统一排序身份列表，补齐默认绘制参数
    请求 = {date, start: 起始秒, end: 结束秒, labels: 排序去重后的身份,
            trail: {transparency: 50, fade_after: 5, jump_distance: 80}}
    # 以上为样式默认值，可以覆盖。时间段按 [start, end) 取样。
    若全天、全猫、默认样式: 任务目录 = videos/日期/daily
    否则: 任务目录 = videos/日期/起止时间__身份筛选，非默认样式再附加样式摘要
    若新目录不存在且可匹配旧布局: 复用旧目录
    若只查询 status 或 wait 且任务不存在: 返回 not_requested
    若启用 LangGraph: 使用下方的轨迹状态图
    否则: 直接调用 trajectory_job 的 submit / status / wait
    只有明确 retry 且上次失败时才重新排队，保留已完成机位
    返回状态、缺路诊断、可用附件，启用状态图时附带 thread_id

轨迹状态图(请求):
    FlowState = {request, job: 相对任务路径, status, attachments: 聊天版文件名列表}
    节点关系 = START → submit → inspect → (pause → inspect 或 prepare → END)
    thread_id = 规范化请求 JSON 的 SHA-256 前 24 位十六进制字符
    在任务根/.workflows 下加同任务文件锁，打开对应 SQLite 检查点
    saved = graph.get_state(configurable.thread_id=thread_id)
    若尚无检查点:
        登记请求，先原子写入 thread_id.pending，再 graph.invoke({request}, durability="sync")
        若在写入首个检查点之前中断: 从 .pending 恢复请求并核对 thread_id
    若有未执行节点且没有中断标记: graph.invoke(None) 继续
    若存在 interrupt: 先读后台状态，仍排队或运行时直接返回已有状态
    若图已结束但后台状态因重试发生变化: 按原请求重进状态图
    # 下面是 graph.invoke 的节点行为，恢复时沿保存的节点继续。
    submit  → 原子发布 request.json，已有目录直接复用
    inspect → 读取 worker 写入的真实任务状态
    若 queued 或 running:
        pause → interrupt({job, status}) 保存状态，释放本次执行
        # worker 自己推进任务。暂停中的图不会占用模型持续轮询。
        wait 每 15 秒复查，空闲心跳超过 3 分钟或工作心跳超过 30 分钟时提示异常
        后台结束后用 Command(resume=True) 回到 inspect
    否则:
        prepare → complete / partial 时核验聊天版附件，其他状态返回原因
        清理待处理标记，返回任务状态
    resume(thread_id) 取回单个任务，recover 扫描所有待恢复任务
    若已保存的失败任务重新排队: 重新核对请求和状态
    若发现权限不足: 返回 blocked 和任务编号，提示检查目录权限
    批量恢复只核对状态，通知由独立任务处理
    # 检查点在 .workflows/编号.sqlite，任务真实进度在任务目录/state.json。
    # 前者记录图走到哪里，后者记录后台已经处理了哪些机位。

NAS worker():
    首次启动时从最近封存的小时开始，恢复时读取已有游标
    持续循环:
        启动时及每 5 分钟补查遗漏的日报通知，更新心跳和日志
        从 .next-hour 读取下一小时，整点后 12 分钟才认为上一小时已封存
        若该小时已封存: 生成小时索引，成功才推进游标，失败延迟 180 秒重试
        若模型路径版本发生变化: 在下一次需要推理时重新加载模型
        若检测到预期机位没有采样帧: 记录具体缺失机位
        若上一录像日最后一小时已封存: 提交全天任务并推进 .next-date
        从 queued / running 任务中优先处理较短请求
        若所需小时尚未就绪: 优先补齐已封存的缺失小时，未封存部分继续等待
        若索引齐全:
            写入 state.json，包含 date、request、source、status、phase、
                indexed_hours、total_hours、completed 和 updated_at
            若与旧任务的来源和样式一致: 恢复 completed，否则从空进度开始
            全天默认任务先生成进盆日报
            按机位渲染，保存每路进度，重启时复用已有成片
            所有预期机位有成片且无缺帧或解码失败 → complete
            有成片但机位或画面不完整 → partial
            有机位结果但无可用画面 → no_video，没有机位结果 → no_recordings
            渲染异常 → failed，保存错误和已完成机位，等待明确重试
            全天成片可用时同步通知队列
        空闲时定期写心跳，等待下一轮

生成小时索引(日, 时):
    若已有 ready.json: 复用该小时
    # 小时索引和渲染都使用同一机位映射、相同旋转角和原片签名。
    # 签名记录文件名、字节数、修改时间，用来发现原片变化。
    按机位读取对应时间段录像，记录片段签名、旋转和模型版本
    对每个机位:
        previous = {}，stable_since = 空，dense_until = -1
        对 FFmpeg 读取的 10 Hz 候选画面逐个处理:
            sampled_frames += 1
            若候选序号不连续: 清空上次中心、稳定计时和高频窗口
            dense = 候选序号 <= dense_until，position = 候选序号 % 10
            若非高频且 position 不在 {0, 3, 7}: 跳过推理
            scene = 将当前画面缩为 144×80 灰度图
            若非高频且 position 非零且中心已稳定至少 1 秒:
                变化像素数 = 与上次可渲染画面灰度差至少 12 的像素数
                若变化像素数 <= 8: 计入 stationary_skipped_frames，跳过推理
                否则: 清除稳定计时，继续本次推理
            analyzed_frames += 1，slot = 候选序号 × 3
            猫框, 家具 = 识别物体(画面)，离线猫框阈值为 0.42
            拆分模式把本次家具结果写入 furniture/机位.csv，包含空场景
            盆框 = 类别为 litter_box 或 cat_pop_box 且置信度至少 0.30 的框
            若任一猫框中心在盆框内: dense_until = 候选序号 + 10
            # 高频判断可使用未知身份的猫框，后续识别在同一次扫描中加密。
            hits = {}，uncertain = false
            对每个猫框:
                若宽或高小于 8 像素: 跳过
                身份, 分数 = 裁剪猫框并分类(画面, 猫框)
                若分数 < 0.70: uncertain = true，跳过该身份
                同一身份多框时，hits 只保留检测分数 × 身份分数最高的框
            eligible = hits 非空 且 uncertain 为 false
            对 hits 中每个身份:
                若 eligible 且上帧同身份可连线: previous_slot = 上次可渲染刻度
                否则: previous_slot = 空
                若没有盆框: in_litter_box = 空
                否则: in_litter_box = 该猫中心是否在任一盆框内，取 0 或 1
                追加机位 CSV 行，render_eligible = 1 或 0
            若 eligible 为 false: 清空 previous 和稳定计时，轨迹断开
            否则:
                若身份集合变化或任一中心位移超过 8 像素: 从当前候选序号重新计时
                保存本帧身份中心、灰度图和刻度，供下次采样和连线
    # 同帧有未知猫时，已知猫仍有进盆记录，但整帧不会被画进视频。
    # 机位 CSV 的完整列顺序
    # slot,time,camera,label,center_x,center_y,x1,y1,x2,y2,det_conf,identity_conf,
    # previous_slot,in_litter_box,render_eligible
    # 家具 CSV 列为 slot,time,camera,objects。每个实际推理点一行。
    # ready.json 含 timeline_fps、litter_observations、models、cameras。
    # 每路记录 clips、rotation、sampled_frames、analyzed_frames、解码失败及家具文件名。
    核对录像签名，逐路原子替换 CSV，最后发布 ready.json 并记录各路覆盖和异常

生成进盆日报(日):
    若现有报告版本和时间基准有效且人工复核未更新: 默认复用，显式刷新时重算
    active = {}，events = {}，in_litter_frames = {}
    按录像时间顺序读取小时 CSV，用猫名和机位分别维护停留区间
    普通索引缺少进盆观测时，按可用的 litter-recheck 旧记录补查
    进盆标记为 1 时累计帧数并延长区间，标记为 0 时结束区间
    标记为空时跳过，相邻有效进盆点相隔超过 1 秒则另起区间
    每次结束区间时保存 (首刻度, 末刻度, 机位)，日末关闭所有剩余区间
    合并人工复核的旧记录，并按同一身份合并跨机位重叠时间段
    若新区间首刻度 <= 上一区间末刻度: 取较大末刻度并合并机位列表
    否则: 新建一次停留
    # 例如同一只猫两路分别记录 08:00:00–08:00:07 和 08:00:04–08:00:09。
    # 合并为一次 9 秒停留，盆内帧数仍按观测行累计。
    时长 = (末刻度 - 首刻度) / 30
    写入每只猫的盆内帧数、进入次数、严格超过 5 秒的次数、事件列表与缺失小时
    日报 = {date, schema_version: 2, timeline_fps: 30, duration_basis: recording_timeline,
           covered_hours, uncovered_hours, incomplete,
           cats: {身份: {in_litter_frames, entries, over_5_seconds,
                         visits: [{first_slot, last_slot, cameras, duration_seconds}]}}}
    将临时文件原子替换为 litter-visits.json，供 MCP 查询和 QQ 日报使用

渲染轨迹(请求):
    每路单独读取已缓存的 CSV，筛选时段、身份和 render_eligible=1 的观测
    按 slot 分组，同一刻度的多只猫共享一张待绘制的画面
    若片段签名已变化: 标记变化的小时并跳过其画面
    核对片段签名，按选中刻度回读原画面，无需再次推理
    从 576×320 推理坐标映射至 2 倍渲染画布，另加标题栏
    按身份绘制中心点，上一刻度连续且距离不超过默认 80 像素时连线
    轨迹保留到片尾，按成片播放时长计时，默认 5 秒后用 1 秒渐变到 50% 透明
    叠加框、房间、时间和身份颜色，三色身份按播放时间每 5 秒渐变至下一颜色
    输出存档版与聊天版，目标体积约为参考视频的 60% 和 18%
    存档版 = 机位.mp4，1152×700，60 FPS
    聊天版 = 机位__mobile.mp4，576×350，30 FPS
    每路完成后更新 state.json，记录缺帧、解码失败及输出文件
    completed[机位] = {file, mobile_file, kept_frames, duration_seconds, identities,
                      indexed_frames, eligible_frames, missing_selected_frames, index_decode_failed_clips}
    missing_selected_frames = eligible_frames - kept_frames

定时通知与监控():
    worker 将有可用成片的全天任务按日期去重写入 notification-outbox.jsonl
    事件 = {id: "daily-trajectory/日期", kind: "daily_trajectory_ready",
           recording_date, completed_at, status, directory, files, litter}
    在文件锁内合并新事件并原子替换队列，跳过已有 ID
    只收录已调度的全天任务，临时片段和失败任务不生成日报通知
    QQ 脚本每 5 分钟检查队列，核对已绑定的私聊、发送起始时间与历史回执
    检查最近小时的机位缺失，保存 last-camera-check.json
    逐项确认成片仍可访问，优先读取当前有效日报，否则用事件中的统计快照
    若已存在对应日期的回执: 跳过该条
    发送文字、保存位置和进盆统计，缺路时附上诊断
    成功后保存消息 ID，失败日期保留到下轮重试，继续处理其他日期
    overview 读取心跳、已封存小时积压、昨日成片和最近机位检查
    monitor 将状态写入日志，有告警时返回失败状态
    # pending_hours 只统计已经过封存宽限期的小时，未到时的录像不计入积压。
    # worker、通知、QQ 和监控分别写按日期划分的 JSONL 日志。

巡检(是否显示空画面):
    按机位抓帧并识别，按设置跳过无猫画面
    保存原图、时间、猫框坐标和预测身份，给每个框编号，未知身份也编号
    frames 表保存 id、camera、captured_at、video_id、expires_at、jpeg
    detections 表保存 id、frame_id、identity、id_conf、det_conf、box、crop
    整图编号 = "F" + (frames.id + 1000)，猫框编号 = detections.id + 1000
    # 整图和猫框属于两张表，F1001 与 1001 可能指向不同对象。
    任一检测或身份分数低于 0.70 时自动保存原图到普通帧队列
    自动保存成功后隐藏整图编号，保留猫框编号
    输出带编号、置信度和位置的合图，供授权用户复核
    到期清除临时原图，已经确认的训练样本继续保留

处理身份反馈(文本):
    按编号解析，支持多个编号和紧随编号的猫名或拼音
    # 例如 “1001 1002 cat_a 1003” → {1001: 空, 1002: cat_a, 1003: 空}
    将配置中的中文别名转为拼音，映射到统一分类 ID，拒绝名称冲突
    每条消息最多处理 20 个编号，名字只修正紧邻的前一个编号
    校验格式、身份别名和 24 小时有效期
    纯编号采用模型身份，未知身份要求用户指定名称
    显式猫名覆盖预测，已保存的错误分类移动到正确目录
    从原图裁剪实体，保存样本来源、预测身份和人工标签
    样本路径 = confirmed/身份/identity__wechat__编号.jpg
    若编号不存在、过期、无可用身份或裁剪过小: 返回对应状态，逐项反馈
    若已确认且身份一致: 返回 duplicate
    若更正已有样本: 更新路径并移动文件，数据库提交失败时移回原处
    导出 manifest.json，保留 image、identity、model_identity、video_id、
        sample_source、camera、captured_at、number 和两种置信度

随机补帧(数量):
    若数量不是正整数: 拒绝操作
    从最近已封存录像的末尾向前取 1 小时，均分为指定数量的时间段
    每段优先选抽样较少的机位，再随机取一帧，缺少录像则取消本批
    保存原图和清单到普通帧队列

每日离散点补样():
    等待 24 个小时索引齐备，读取拆分模式的家具 CSV 作为实际推理时间轴
    找出同一身份前后都无法连线的点，排除边界、缺帧和部分遮挡
    若家具时间轴行数与 analyzed_frames 不符: 停止并记录异常
    若前后推理点相隔当前点超过 1 秒，或中心离画面边缘不足 16 像素: 跳过
    若前后相邻帧仍有该身份的观测: 跳过
    若前后帧都有其他同一身份与当前框大面积重叠: 标记 identity_switch
    否则: 标记 isolated_detection
    优先挑选疑似身份切换和低置信度事件，按身份轮流选择，最多 12 组
    同一路已选择的事件之间至少相隔 10 秒
    从原片提取前、中、后三张无框图，写入离散点队列，失败保留游标
    每张图附 JSON 清单，记录 camera、video_id、captured_at、source_video 和 sha256
    # 离散点属于待验证样本，是否误检、漏检或身份切换由复核者判断。

创建 CVAT 任务(队列):
    获取建批锁，按队列分别处理，空队列返回暂无待分批样本
    普通帧与离散点分别建批，跳过已分批样本，校验原图哈希
    若有未完成导入的同类批次: 复用清单，检查同名 Task 和预标注回执
    若同批次出现多个 Task: 停止并提示人工核对
    生成 labeling-manifest.json，记录原图来源、导出名、数量和哈希
    运行当前模型预标注，按 CVAT 实际帧顺序匹配文件
    猫用矩形框和 cat_id，身份不确定时填 uncertain，家具用无属性多边形
    若 CVAT 帧名或数量与清单不匹配: 停止写入，避免标签错位
    写入 prelabels-imported.json，记录 Task ID、标注数及模型版本
    人工复核并修正，全部 Job 完成后导出训练包
    可选网页自动标注和矩形跟踪，跟踪按类别、身份和框重叠程度匹配候选
    初始化框要求 IoU >= 0.25，后续匹配要求 IoU >= 0.22
    若已知身份与候选身份冲突: 排除该候选
    若已知身份遇到未知候选: 要求 IoU >= 0.45
    已知身份一致时给 IoU 加 0.25，前两名分差小于 0.08 时放弃匹配

导出训练包(Task):
    检查全部 Job 的 state 是否为 completed，未完成时停止导出
    保存 CVAT 导出压缩包、原始图片和 labeling-manifest.json，供工作站导入
    # 原始帧与人工标签通过导出名和录像分组关联。

工作站训练与发布(已复核训练包, 实体样本):
    读取累计目录、标注 JSON 或 CVAT 压缩包，统一转换为 annotations.json
    合并多轮标注，按原图去重，按录像分组划分训练集和验证集
    按 video_id 分组，同组图像及其裁剪不能跨训练集和验证集
    后传入的复核快照可更新同一张图的旧标注，录像分组需一致
    通用猫检测保留合法猫框，家具分割使用已复核轮廓
    身份分类使用已确认裁剪和实体补充样本，排除验证录像组
    在训练集内对离散点中心帧限量重复采样，新增量不超过原训练集的 10%
    训练三个模型，保存验证曲线、最佳权重和可续训检查点
    # cat-detect 和 furniture-segment 用 640 输入，cat-identity 用 224 输入。
    # 训练入口还会准备 cat-name-detect 对照任务，生产拆分推理使用前三个模型。
    若已有 last.pt 且优化器状态可用、尚未完成计划轮次: 核对轮次后续训
    若已产出 best.pt: 读取现有结果，缺少 best.pt 时不得发布
    汇总 dataset-summary.json、training-summary.json、results.csv、comparison.json
    可选按身份直接检测作为对照，跳过含未知身份猫的整帧
    在同一批留出录像比较整图身份召回、误报和裁剪图 Top-1
    导出 OpenVINO，核对类别顺序，保留上一版模型及配置
    人工发布后验证实时定位、小时索引、进盆统计、渲染和 CVAT 预标注
    新样本继续进入复核队列，下一轮由工作站重新训练

# 例 A · 开源演示脚本的合成问答
# 这里的工具选择由脚本模拟，LangChain 调用循环和 MCP stdio 通信实际运行。
# 先看输入，再对照上面的工具实现和格式化报告。

例 A():
    Scope = {cat: cat_a, day: 2026-01-01, allowed_cats: [cat_a],
             allow_profile: true, allow_video: true}
    预期机位 = [cam_a, cam_b]
    小时目录(2026-01-01, 08)/cam_a.csv 中有 7 行，label=cat_a，in_litter_box=1
    slot = [864000, 864030, 864060, 864090, 864120, 864150, 864180]
    生成进盆日报(2026-01-01)
    # 864000 / 30 = 28800 秒，对应 08:00:00。
    # 相邻点间隔 1 秒，连续区间跨度为 (864180 - 864000) / 30 = 6 秒。
    # in_litter_frames=7，entries=1，over_5_seconds=1，covered_hours=1。

    用户问题 = "查进盆记录，结合档案并找当天的轨迹视频"
    第一次 AIMessage.tool_calls = [
        {id: call_0, name: cat_litter_visits, args: {}},
        {id: call_1, name: cat_retrieve_context, args: {query: "窗边"}},
        {id: call_2, name: cat_ready_videos, args: {}}
    ]
    宿主补全参数后，MCP 收到三项查询:
        cat_litter_visits({cat_name: cat_a, date: 2026-01-01})
        cat_retrieve_context({cat_name: cat_a, as_of: 2026-01-01, query: "窗边", limit: 3})
        cat_ready_videos({date: 2026-01-01})
    各自返回 ToolMessage，按调用 ID 对应:
        call_0 → {status: partial, covered_hours: 1, camera_hours: {cam_a: 1, cam_b: 0},
                  over_5_seconds: 1, visits: [{start_seconds: 28800, end_seconds: 28806,
                                               duration_seconds: 6}]}
        call_1 → {status: ok, records: [{date: 2026-01-01, text: "平时喜欢在窗边休息",
                                       source: "cat_a.jsonl:1"}]}
        call_2 → {status: partial, files: ["cam_a__mobile.mp4"]}
    # 2026-01-02 的档案被日期过滤，视频是演示用的文件占位。
    第二次 AIMessage.content = "测试故意返回错误次数 99 次"
    最终报告 = format_report(Scope, evidence)
    # 实际输出的关键内容
    # 已观察到 1 次超过 5 秒的进盆停留。cam_a 1/24小时、cam_b 0/24小时。
    # 录像覆盖不完整，无法确认全天总次数。
    # 08:00:00 · 6 秒
    # 2026-01-01 平时喜欢在窗边休息 [cat_a.jsonl:1]
    # 全屋轨迹聊天版 cam_a__mobile.mp4

# 例 B · 同一日期的独立 LangGraph 恢复测试
# 使用临时目录和实际 SQLite 检查点，Windows 测试模拟 Linux 文件锁与后台完成状态。

例 B():
    请求 = {date: 2026-01-01, start: 0, end: 86400, labels: [],
            trail: {transparency: 50.0, fade_after: 5.0, jump_distance: 80.0}}
    thread_id = "cc0eb770c2b552eaaea2a977"
    第一次 advance(任务根, thread_id, 请求) → submit → inspect → pause
    保存状态 = {request: 请求, job: "videos/2026-01-01/daily", status: queued}
    再次提交相同请求 → 返回相同状态，目录数仍为 1
    假设会话中断，后台完成一个机位并写入 state.json:
        {status: partial, completed: {cam_a: {file: "cam_a.mp4",
                                              mobile_file: "cam_a__mobile.mp4"}}}
    recover(任务根) → 读取 .pending → 加载 SQLite → 核对后台状态
    Command(resume=True) → inspect → prepare → END
    恢复后状态 = {request: 请求, job: "videos/2026-01-01/daily", status: partial,
                  attachments: ["cam_a__mobile.mp4"]}
    确认 .pending 已清理，只有显式取回时才交付可用附件
~~~

**源码入口**

- 对话与问答：[微信插件](plugins/cat-identity-feedback/__init__.py) · [LangChain 调用循环](src/cat_observer/daily_agent.py) · [MCP 工具注册](src/cat_observer/mcp_server.py)
- 证据与检索：[历史查询](src/cat_observer/query_tools.py) · [日报及成片查询](src/cat_observer/evidence.py) · [档案检索](src/cat_observer/knowledge.py) · [BGE 编码](src/cat_observer/bge.py)
- 录像与恢复：[实时定位](nas/realtime_locator.py) · [轨迹状态图](nas/trajectory_flow.py) · [后台任务](nas/trajectory_job.py) · [小时索引](nas/trajectory_index.py) · [进盆统计](nas/trajectory_litter.py) · [渲染](nas/trajectory_render.py) · [QQ 提醒](nas/trajectory_qq.py)
- 反馈与训练：[巡检](nas/catwatch.py) · [身份纠正](nas/identity_feedback.py) · [随机抽帧](nas/random_frame_review.py) · [离散点](nas/trajectory_hard_samples.py) · [CVAT 建批](nas/frame_review_round.py) · [拆分训练](workstation/train_split_models.py)
- 学习验证：[每日问答演示](examples/demo_daily_agent.py) · [问答测试](examples/test_daily_agent.py) · [检索评测](examples/eval_profile_retrieval.py) · [轨迹回放测试](examples/smoke_trajectory.py)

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

## LangChain 每日观察问答

这个示例把同一天的进盆记录、档案检索和已有轨迹串成一次只读查询。模型选择工具，宿主绑定允许查询的身份、日期和数据目录。模型无法通过工具参数改写这些值。只有明确启用时才暴露档案和轨迹工具。最终报告使用程序核对的证据，保留覆盖不足提示、档案日期和来源行号。

安装后在仓库根目录运行。`PY` 表示仓库虚拟环境的解释器。以下命令只使用合成数据，默认用脚本模拟模型的工具请求。

```bash
PY -m pip install ".[agent,assistant,retrieval]"
PY examples/demo_daily_agent.py
PY examples/test_daily_agent.py
PY examples/eval_profile_retrieval.py --bge-dir <本地模型目录>
PY examples/demo_daily_agent.py --bge-dir <本地模型目录>
```

使用 BGE 时，目录需包含 BGE-small-zh-v1.5 的 `tokenizer.json` 与 `model_optimized.onnx`，模型输出为 `last_hidden_state`。本机编码后取 CLS 向量并归一化，用点积做精确排序。先过滤身份和日期，再做检索。默认使用 TF-IDF，传入模型目录后启用 BGE。例程不会下载模型。可选 `--model` 指定支持工具调用的 OpenAI 兼容模型，读取本机已有的客户端配置。演示仅发送合成输入。

12 条合成档案、12 个问题的本机实验中，TF-IDF 与 BGE 的平均 Recall@3 分别为 0.4583 和 0.9167。该小样本用于复现检索流程，未测量真实家庭场景的准确率。

真实 MCP 部署可在原有启动参数中增加 `--trajectory-dir runs/trajectory --camera-id cam_a --camera-id cam_b`，逐一填写实际预期机位。`cat_litter_visits` 读取 `index/日期/litter-visits.json` 并核对每路有效小时。`cat_ready_videos` 只查 `videos/日期/daily` 下已有的聊天版文件名。视频为全屋轨迹，演示文件是合成占位数据。启用档案时需配置 `--knowledge-dir`，可选 `--bge-dir`。只允许经授权的私人会话读取档案。接入模型前由宿主确定权限与数据提供方。

`partial` 表示部分记录可用，`no_data` 表示没有可核实的统计。一天有 24 个小时索引，也可能缺少部分机位。每路小时覆盖只能证明存在有效索引，无法保证整小时都连续录制。渲染和通知由原有后台任务执行。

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