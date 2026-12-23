# 微信群智能体（wechat-group-bot）

用闲置微信账号在白名单群里提供四类能力：

- **被 @ 问答**：群成员 @ 它（或用配置的前缀）提问时，由大模型生成回答。`@昵称` 后面需要紧跟空格或标点（在微信的 @ 列表里选择成员时会自动带上）。如果群友只 @ 了一下、没带问题，程序会等同一人补充一句话（默认 15 秒，`qa.mention_followup_seconds`，设为 0 则不等）：补充的这句话会当作问题回答；一直没补充，也会针对这次 @ 回应一句。
- **关键词监控**：群消息命中规则时，在群里回复。
- **新成员欢迎**：群里有人加入时，发一两句欢迎语。
- **主动活跃**：群里有人聊天时，智能体定时主动参与，并在随后的一段时间里直接回复群成员的消息。

智能体带固定人设，并会定期根据群聊和自己的问答记录自动调整说话风格；风格有历史版本，可随时回退。
设计文档见 `docs/superpowers/specs/`。

## 运行条件

- Windows 10/11，微信 4.1.12 及以上的 Windows 客户端，闲置账号已登录且窗口在桌面上可见。
- 本机有 OpenAI 兼容的模型网关（默认使用 magpie：`http://127.0.0.1:3425/v1`）。

## 快速开始

```bash
uv sync
copy config.example.yaml config.yaml
uv run python -m wechat_group_bot check --config config.yaml   # 检查微信数据库与模型网关
uv run python -m wechat_group_bot groups list --config config.yaml   # 查询群 ID，填入 groups
uv run python -m wechat_group_bot run --config config.yaml      # 启动，Ctrl+C 停止
```

如果本机同时登录了多个微信，`check` 会列出所有账号目录；把作为智能体的那个目录名填入 `config.yaml` 的 `bot.account`，否则程序可能绑定到错误的账号。

日志同时输出到控制台和 `logs/bot.log`。

## 消息处理

新消息由一个后台监听线程负责发现：它只读取微信数据库，每隔 `poll.interval_seconds`（默认 1 秒）检查一次各个白名单群，发现的新消息排队交给主线程逐条处理。因此智能体生成回复、等待发送间隔、发送消息期间，群里的新消息照常被发现，不会因为正在回复而漏看。等待处理的消息最多积压 200 条，超出时丢弃最旧的并记录日志（`[listener] queue_overflow`）；每个群每次最多读取 `poll.batch_size`（默认 30）条新消息，没读完的留到下一次检查。

## 关键词规则示例

```yaml
keywords:
  - id: alert
    match: {type: regex, pattern: "紧急|故障"}
    groups: [all]                  # 或填写群 ID 列表
    reply: {type: text, text: "收到，正在处理。"}
    cooldown_minutes: 10
  - id: polite
    match: {type: contains, pattern: "谢谢"}
    groups: ["12345@chatroom"]
    reply: {type: llm, instruction: "简短回应感谢"}   # 由模型生成回复
```

## 图片与文件

群成员先发图片或文件、再 @ 智能体提问时（例如发一张截图后 @ 它「这是什么报错」），智能体会把附件一并交给模型：

- 在提问之前的最近 3 条消息、且距提问不超过 5 分钟的范围内，各取最近的一张图片和一个文件。
- 图片需要模型支持看图：在 `config.yaml` 的 `llm.vision_model` 里填写支持图片的模型名，留空则使用 `llm.model`。
- 文件只取开头 8000 个字附在问题后面，支持 txt、md、csv、json、pdf、docx。
- 微信本机还没有这份图片或文件、文件解析失败，或附件处理超过 60 秒时，智能体照常只回答文字问题，原因记录在日志里。
- 下载下来的图片和文件保存在 `storage.media_dir`（默认 `data/media`）。

查找范围、时限和字数可以在 `config.yaml` 的 `qa.attachment_*` 里调整。

## 新成员欢迎

白名单群里出现入群通知（被邀请加入或扫码加入）时，智能体按当前人设和说话风格生成一两句欢迎语，发到群里。

- 欢迎语不点名、不使用 @；对欢迎语的具体要求在 `config.yaml` 的 `welcome.instruction` 里调整。
- 同一个群在 `welcome.cooldown_minutes`（默认 10 分钟）内只欢迎一次，设为 `0` 则每次有人加入都欢迎。
- 欢迎语与问答共用发送频率限制和免打扰时段（`limit` 段）：群里刚发过回复，或处于免打扰时段时，这一次不欢迎，之后也不补发。
- 把 `welcome.enabled` 设为 `false` 可以关闭。
- 每次欢迎的结果都记录在问答记录表 `qa_log` 里（状态以 `welcome_` 开头），不计入风格进化使用的问答样本。

## 主动活跃模式

除了被 @ 才回答，智能体还会主动参与群聊（`config.yaml` 的 `chatter` 段，默认开启）：

- **节奏**：每个白名单群独立计时，每隔 `chatter.interval_minutes`（默认 5 分钟）检查一次，首个周期从程序启动时算起（重启后重新开始计）。到点检查时，这段时间里群里有其他成员发的新消息，智能体才以这些聊天为场景，按当前人设和说话风格生成 `chatter.messages_per_burst`（默认 2 条，最多 3 条）条简短消息，按 `chatter.burst_gap_seconds`（默认 8 秒）的间隔发出；没有新消息的群不发言，等到下一个周期再检查。停机期间积压的旧消息不算新消息，也不会让智能体在重启后立即发言。
- **对话窗口**：主动发言之后，该群进入 `chatter.listen_seconds`（默认 60 秒）的对话窗口；被 @ 的提问得到回答、或关键词命中得到回复之后，同样进入对话窗口。窗口内群成员的每条文字消息都会得到回复，不需要 @，一个窗口最多回复 `chatter.max_replies_per_window`（默认 3）条。窗口随每条回复续期：从最后一条回复发出后重新计 60 秒，静默满这么久才结束，之后恢复为只响应 @ 与关键词。窗口内回复计入问答的每小时额度（`limit.per_group_hourly`，重启后仍占问答额度），不受问答的每分钟上限（`limit.per_group_per_minute`）约束，发送前等待仍取 `chatter.burst_gap_seconds`。
- **额度**：主动发言使用独立的活跃额度，每个群每小时最多 `chatter.max_per_hour`（默认 6 条），不占用问答的额度；对话窗口内的回复计入问答的每小时额度（`limit.per_group_hourly`，默认 5 条），不受问答每分钟上限（`limit.per_group_per_minute`）约束，条数由 `chatter.max_replies_per_window` 限制；免打扰时段（`limit.quiet_hours`）内既不主动发言，也不回复窗口内的消息。
- **发言要求**：可以在 `chatter.instruction` 里调整。场景取该群最近 `qa.context_messages` 条群聊样本，样本里的发言人只有编号，不出现昵称。
- 把 `chatter.enabled` 设为 `false` 可以关闭。
- 主动发言与窗口内回复的结果都记录在问答记录表 `qa_log` 里（状态以 `chatter_` 或 `conversation_` 开头），不计入风格进化使用的问答样本。

**风险提示**：主动发言会提高账号被微信风控的可能性，默认参数偏保守；群聊越冷清，主动发言越显得突兀，建议只在较活跃的群开启。

## 群聊回复模式（group_reply_mode）

顶层的 `group_reply_mode` 控制机器人在白名单群里回应哪些消息，对应 AstrBot WeChat Native 插件的同名模式：

- **`window`（默认）**：只回复被 @ 或带前缀的提问、命中关键词规则的消息，以及对话窗口内的消息（见上一节）。
- **`all`**：白名单群里每条群成员消息都直接回复，不需要 @，也不看对话窗口和每窗口回复条数；效果是群里有人说话它就参与。开启 `all` 后不再执行每 `chatter.interval_minutes` 分钟的主动发言（每条消息都会回应，再主动找话题就重复了）。
  - 群成员直接发来的图片会带着这张图片一起交给模型回复；直接发来的表情包只在 `stickers.recognize_received: true` 时回复（要能截图看到表情）；直接发来的文件仍只作上下文、不回复。
  - 群成员自己发的消息、系统消息照常忽略；@ 提问、关键词规则、新成员欢迎照旧处理。
  - 回复走问答的发送通道：计入 `limit.per_group_hourly` 的每小时额度（不受 `limit.per_group_per_minute` 约束），受免打扰时段和 `qa.max_question_age_minutes` 时效约束；停机期间积压的旧消息不回复。`all` 模式下消息量大，请按需要调高 `limit.per_group_hourly`（默认只有 5 条/小时）。

  ```yaml
  group_reply_mode: all
  ```

**风险提示**：`all` 模式会让智能体回复群里的每一句话，消息量明显增加，被微信风控的可能性也更高；如果群里有别的机器人账号，它也会回复那些机器人的消息。建议只在内部小群开启，并保留一定的 `limit.per_group_hourly` 上限。

## 表情包

智能体可以从一个表情包库里挑选表情，随回复一起发到群里。被 @ 问答、对话窗口内的回复和主动发言都支持（`config.yaml` 的 `stickers` 段，默认开启）：

- **表情包库**：把 GIF、PNG、JPG、WEBP 图片放进 `stickers.dir`（默认 `data/stickers/`）。程序启动时扫描一次，之后每隔 `stickers.scan_interval_minutes`（默认 10 分钟）再扫描，对新文件用看图模型生成一句描述和若干标签（GIF 取第一帧）并建立索引，所以需要模型支持看图（见「图片与文件」）。单次扫描最多用 `stickers.scan_budget_seconds`（默认 20 秒）建立索引，没处理完的文件留给下一次扫描。生成失败的文件会按越来越长的间隔重试（10 分钟起，每次失败后加倍，最长 6 小时），原因记录在日志里（`[stickers]` 开头）；损坏的图片会跳过。
- **模型怎么选**：库里有表情时，系统提示词会附带一份清单（编号、描述、标签），最多 `stickers.max_candidates`（默认 60）个。模型想发哪一张，就在回复里单独写一行 `[表情: 编号]`；程序把这一行从文字里去掉，先发文字、再发这张表情的图片。一条回复的文字和表情合起来算一条回复，占用一次发送限流；每条回复最多附带 `stickers.max_per_reply`（默认 1）张。编号不存在、图片文件已被删除或发送失败时只发文字，原因记录在日志里（`[qa] sticker_` 开头）；只发表情、而表情一张都没发出去的回复按发送失败处理，不会记成已回答。
- **管理命令**：

  ```bash
  uv run python -m wechat_group_bot stickers list --config config.yaml
  uv run python -m wechat_group_bot stickers add --config config.yaml a.gif b.png
  uv run python -m wechat_group_bot stickers remove --config config.yaml 3
  ```

  `list` 列出库中的表情、描述、文件名与图片尺寸（动图加以标明）；`add` 把图片复制进库，确认能读出画面后立即建立索引（库里已有同名文件、不是图片格式或读不出画面的文件会被跳过，不会留在库里）；`remove` 按编号删除表情：先删目录里对应的图片文件，成功后再删索引记录（文件删不掉时记录保留，下次扫描才不会又把它加回来）。
- 微信的限制：表情以图片消息发出，不是表情面板里那种表情气泡。
- 把 `stickers.enabled` 设为 `false` 可以关闭；库里没有表情时不会向模型提供清单，行为与之前一致。

### 识别群成员发的表情包（实验性）

把 `stickers.recognize_received` 设为 `true` 打开（默认关闭）。打开后，群成员 @ 智能体提问或是在对话窗口内说话时，如果提问之前的最近 3 条消息、5 分钟内有表情包消息，且期间没有图片消息，程序会打开这个群的聊天窗口，在消息列表当前显示的范围里找到最靠下的一条表情消息截图，裁掉发送者的头像与昵称后，把截图作为图片随问题交给模型。

引用回复（在微信里长按一条消息选「引用」再说话）按普通文字消息处理：回复的那句话当作消息正文，引用的是表情包时，即使那条表情包已经不在最近几条消息里，也会去截图它随问题交给模型。

- 微信 4.x 把表情包内容加密存放，取不出表情文件，只能截图。截到的是聊天窗口里当前显示的最靠下一条表情消息，不一定是群里最新的那一条；程序不会为了找表情去翻动聊天记录。截不到时（表情已被后面的消息挤出屏幕、窗口打不开、锁屏等）照常只回答文字，原因记录在日志里。
- 截图需要操作微信窗口，会切换微信当前打开的会话；建议先在一个群里试用后再决定是否长期开启。

## 风格版本管理

```bash
uv run python -m wechat_group_bot style list
uv run python -m wechat_group_bot style show --version 2
uv run python -m wechat_group_bot style rollback --to 1
uv run python -m wechat_group_bot style evolve --now
```

自动进化按 `config.yaml` 里 `evolve.cron` 指定的时刻触发（按本地时间，默认 `"0 * * * *"`，即每小时的第 0 分钟）：过了最近一个触发时刻就进化一次，没有新增样本时跳过。例如 `"30 2 * * *"` 表示每天 02:30，`"*/10 * * * *"` 表示每 10 分钟；表达式里含有 `*`，需要加引号。上面的 `style evolve --now` 用于随时手动触发一次。

## 注意

- 自动发言有触发微信风控的可能；程序默认限制每个群每小时最多 5 条、每分钟最多 1 条回复，两次发送之间随机间隔 20–60 秒，23:00–08:00 不回复，均可在 `config.yaml` 的 `limit` 段调整。主动活跃模式的主动发言另有一份独立的额度（默认每个群每小时 6 条，见 `chatter.max_per_hour`），不计入上面的 5 条；对话窗口内的回复则计入上面每群每小时的 5 条问答额度（自身不受每分钟 1 条的限制，条数由 `chatter.max_replies_per_window` 限制），重启后仍占问答额度。
- 问答和风格进化会把群聊内容发送到模型服务，提问附带的图片与文件内容、建立表情包索引时的表情图片、打开识别后的表情包截图也会一并发送。表情包截图取自聊天窗口，程序会尽量裁掉发送者的头像与昵称，但截图中仍可能带有发送者的昵称或头像，开启识别前请留意。
- 发送消息依赖可见的微信窗口；锁屏或远程桌面最小化时发送会失败。
- `check` 命令除了检查微信数据库与模型网关，还会实际发一张测试小图给视觉模型，确认它能认出图片的颜色；没有单独配置 `llm.vision_model` 时探测的是 `llm.model`。
- 发消息时程序按群名打开微信会话：如果目标群和微信里的另一个群重名，程序不会发送，并在日志里记录 `duplicate_group_name`，需要先把其中一个群改名。
- 回复里的 emoji 依赖 `wechatauto-replica` 通过剪贴板粘贴输入文字（`send_msg`：先写剪贴板再 Ctrl+V）。剪贴板粘贴失败时库会回退成输入法逐字输入，那种方式打不出 emoji，这时回复里的 emoji 可能丢失。
