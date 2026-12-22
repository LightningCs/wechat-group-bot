# 微信群智能体（wechat-group-bot）

用闲置微信账号在白名单群里提供三类能力：

- **被 @ 问答**：群成员 @ 它（或用配置的前缀）提问时，由大模型生成回答。`@昵称` 后面需要紧跟空格或标点（在微信的 @ 列表里选择成员时会自动带上）。
- **关键词监控**：群消息命中规则时，在群里回复。
- **新成员欢迎**：群里有人加入时，发一两句欢迎语。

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

## 风格版本管理

```bash
uv run python -m wechat_group_bot style list
uv run python -m wechat_group_bot style show --version 2
uv run python -m wechat_group_bot style rollback --to 1
uv run python -m wechat_group_bot style evolve --now
```

自动进化按 `config.yaml` 里 `evolve.cron` 指定的时刻触发（按本地时间，默认 `"0 * * * *"`，即每小时的第 0 分钟）：过了最近一个触发时刻就进化一次，没有新增样本时跳过。例如 `"30 2 * * *"` 表示每天 02:30，`"*/10 * * * *"` 表示每 10 分钟；表达式里含有 `*`，需要加引号。上面的 `style evolve --now` 用于随时手动触发一次。

## 注意

- 自动发言有触发微信风控的可能；程序默认限制每个群每小时最多 5 条、每分钟最多 1 条回复，两次发送之间随机间隔 20–60 秒，23:00–08:00 不回复，均可在 `config.yaml` 的 `limit` 段调整。
- 问答和风格进化会把群聊内容发送到模型服务，提问附带的图片与文件内容也会一并发送。
- 发送消息依赖可见的微信窗口；锁屏或远程桌面最小化时发送会失败。
- 发消息时程序按群名打开微信会话：如果目标群和微信里的另一个群重名，程序不会发送，并在日志里记录 `duplicate_group_name`，需要先把其中一个群改名。
