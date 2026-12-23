# 微信群智能体（wechat-group-bot）设计文档

- 日期：2026-12-21
- 状态：已评审通过，并按评审意见补充了细节
- 运行环境：Windows 10/11，Python 3.12，微信 4.1.12 及以上版本的 Windows 客户端（已登录）

## 1. 背景与目标

需求方有一个闲置的微信账号，希望让它作为「智能体」加入若干微信群，提供两类能力：

1. **被 @ 问答**：群成员 @ 它（或使用指定前缀）提问时，由大模型生成回答并发回群里。
2. **关键词监控与回复**：群消息命中预先配置的关键词或正则规则时，在群里回复。

此外，智能体先带一个固定人设，随后**自动调整说话风格**：既从自己的问答记录中复盘，也观察群成员平时的说话方式。

## 2. 需求摘要

| 需求 | 结论 |
|---|---|
| 职责 | 被 @ 问答 + 关键词监控回复 |
| 关键词命中后的动作 | 在群里回复 |
| 大模型 | 本机 magpie 网关（`http://127.0.0.1:3425/v1`，OpenAI 兼容接口） |
| 运行环境 | 先在 Windows 跑通；结构上为以后迁移预留 |
| 问答范围 | 固定人设 + 可自动进化的说话风格 |
| 风格进化依据 | 自己的问答记录 + 群成员的日常聊天 |
| 总体方案 | 单进程常驻 Python 服务（方案 A） |

## 3. 非目标（第一版不做）

- 图片、文件、语音、视频等非文本消息的理解与发送
- 私聊问答
- 多个微信账号同时服务
- 网页管理界面、Windows 服务、开机自启
- 群成员变动欢迎等其他自动化动作

## 4. 运行环境与依赖

- 闲置账号需在本机微信客户端登录，并保持窗口在桌面上可见（发送消息依赖对微信窗口的操作）。
- 依赖库：`wechatauto-replica`（微信数据库读取与消息发送，版本不低于 1.3.0.12，该版本起数据库中的新消息约 1.5 秒即可读到）、`openai`（调用 OpenAI 兼容接口）、`pyyaml`（配置）、`pytest`（测试）。
- 项目使用 uv 管理虚拟环境，目录位于 `D:\python_projects\wechat-group-bot`。`pyproject.toml` 采用 src 布局，通过 `uv sync` 把包安装进虚拟环境。

## 5. 总体结构

单个常驻进程，按职责分为以下模块，每个模块只通过明确的数据结构与其他模块交互。

```
src/wechat_group_bot/
  __main__.py        # 命令行入口
  config.py          # 配置加载与校验
  runner.py          # 主循环：轮询 → 分发 → 执行
  adapter/
    base.py          # 微信接入层接口定义
    wechatauto_replica.py  # 基于 wechatauto-replica 的实现
    fake.py          # 测试用假实现
  core/
    cursor.py        # 每个群的消息游标（断点续读）
    dispatcher.py    # 按顺序判断触发、关键词，或写入群聊样本
    trigger.py       # @ 与前缀触发判断
    keyword.py       # 关键词规则匹配与冷却
    ratelimit.py     # 发送频率限制
  agent/
    llm_client.py    # magpie 网关客户端
    persona.py       # 固定人设 + 风格档案的组装
    qa.py            # 问答流程
    evolve.py        # 风格进化
  storage/
    db.py            # SQLite 访问
```

### 5.1 微信接入层（adapter）

接入层只暴露三类能力，核心逻辑不直接接触 `wechatauto-replica`：

```python
class WeChatAdapter(Protocol):
    def list_groups(self) -> list[GroupInfo]: ...
    def messages_after(self, group_id: str, after_sort_seq: int, limit: int) -> list[NewMessage]: ...
    def recent_messages(self, group_id: str, limit: int) -> list[NewMessage]: ...
    def send_text(self, group_id: str, text: str) -> SendResult: ...
```

- `NewMessage` 字段：`group_id`、`sort_seq`（消息在该会话内的顺序号，单调递增）、`sender_id`、`sender_name`、`is_self`、`is_system`、`text`、`msg_time`。
- `SendResult` 字段：`ok`、`error`（失败原因）。
- `GroupInfo` 字段：`group_id`、`name`，供 `groups list` 命令使用。
- `messages_after` 返回游标之后的消息（升序），用于轮询；`recent_messages` 返回最近若干条消息（升序），用于组装问答上下文。
- 第一版采用**轮询**实现：定时读取游标之后的消息，由核心模块更新游标。不使用库自带的监听器，以便用假实现做单元测试；轮询延迟不满足需要时再替换实现，接口不变。
- 接入层只使用只读数据库接口读消息，不调用会操作微信界面的读取方法。
- 实现时先验证 `sort_seq` 在同一会话内跨消息分片唯一且递增；若不满足，由接入层生成会话内递增的顺序号作为 `sort_seq`。

### 5.2 消息分发（runner + dispatcher）

每轮轮询取出所有白名单群的新消息，按 `sort_seq` 顺序逐条判断：

1. 丢弃：`is_self` 或 `is_system` 为真的消息。
2. 命中 @ 或前缀触发 → 进入问答流程。
3. 命中关键词规则 → 进入关键词回复流程。
4. 其余消息 → 只写入「群聊样本」表，供风格进化使用。触发问答或关键词的消息以及智能体自己的回复不写入该表。

## 6. 配置（config.yaml）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `bot.nickname` | 必填 | 智能体在群里显示的名称（@ 时使用的名字） |
| `bot.account` | 空 | 作为智能体的微信账号目录名。多个微信同时登录时必须填写，否则自动识别可能绑定到错误的账号 |
| `qa.prefixes` | `[]` | 除 @ 以外的触发前缀列表，例如 `["问 ", "/ai"]` |
| `qa.mention_asker` | `false` | 回复时是否以 `@提问者 ` 开头；默认不加，避免误 @ 到其他人 |
| `qa.context_messages` | `10` | 回答时携带的最近群消息条数 |
| `qa.anonymize_context` | `false` | 上下文中的成员昵称是否替换为编号 |
| `qa.max_question_age_minutes` | `10` | 提问产生超过该时长后不再回答，避免补答停机期间的旧问题 |
| `qa.mention_followup_seconds` | `15` | 只 @ 没说话后等待同一发送者补充问题的秒数；0 表示不等待、立即回答（见第 8 节） |
| `bot.nicknames_by_group` | `{}` | 按群 ID 覆盖 `bot.nickname`，用于智能体在不同群里群昵称不同的情况 |
| `qa.max_reply_chars` | `800` | 单次回答的最大字符数，超出截断 |
| `groups` | 必填 | 白名单群 ID 列表（`xxxx@chatroom`） |
| `keywords` | `[]` | 关键词规则列表，结构见第 10 节 |
| `llm.base_url` | `http://127.0.0.1:3425/v1` | magpie 网关地址 |
| `llm.model` | 必填 | 模型 ID |
| `llm.timeout_seconds` | `60` | 单次调用超时 |
| `llm.api_key` | 空 | 网关需要密钥时填写 |
| `evolve.time` | — | 已废止（见 17.2）：风格进化改为按 `evolve.cron` 触发 |
| `evolve.min_new_qa` | — | 已废止（见 17.2）：风格进化改为按 `evolve.cron` 触发 |
| `evolve.chat_samples` | `200` | 每次进化使用的群聊样本条数 |
| `evolve.qa_samples` | `50` | 每次进化使用的问答条数 |
| `evolve.keep_versions` | `10` | 保留的历史风格版本数 |
| `persona.system_prompt_base` | 必填 | 固定人设文本，程序不会自动修改 |
| `limit.per_group_hourly` | `5` | 每个群每小时最多回复条数 |
| `limit.per_group_per_minute` | `1` | 每个群每分钟最多回复条数 |
| `limit.min_interval_seconds` | `[20, 60]` | 两次发送之间的随机间隔范围 |
| `limit.quiet_hours` | `23:00-08:00` | 免打扰时段，不发送任何回复 |
| `poll.interval_seconds` | `1` | 监听线程检查新消息的间隔（秒）；也是风格进化、表情包扫描等周期性检查的最小间隔 |
| `poll.batch_size` | `30` | 每个群每次最多读取的新消息条数（监听线程与 `tick()` 相同） |
| `storage.path` | `data/bot.db` | SQLite 文件路径 |
| `storage.chat_sample_retention_days` | `30` | 群聊样本保留天数 |
| `storage.keyword_hit_retention_days` | `30` | 关键词命中记录保留天数 |
| `log.path` | `logs/bot.log` | 日志文件路径 |

配置校验：以下情况视为非法，启动时报错并指出字段：必填项缺失（`bot.nickname`、`groups`、`llm.model`、`persona.system_prompt_base`）；`groups` 为空或含有不是 `xxxx@chatroom` 格式的项；关键词规则 `id` 重复；`regex` 类型的规则无法编译；`limit.min_interval_seconds` 上下界颠倒；`evolve.keep_versions` 小于 1。

## 7. 数据存储（SQLite）

| 表 | 字段 | 用途 |
|---|---|---|
| `message_cursor` | `group_id`、`last_sort_seq`、`updated_at` | 每个群已处理到的位置 |
| `qa_log` | `id`、`group_id`、`asker_name`、`question`、`answer`、`style_version`、`status`、`created_at` | 问答记录；`status` 取值为 `answered`（已发出回复）、`skipped_rate_limit`、`skipped_quiet`、`skipped_stale`、`llm_failed`、`send_failed` |
| `keyword_hit` | `id`、`group_id`、`rule_id`、`sort_seq`、`replied`、`replied_at`、`created_at` | 关键词命中记录；`replied_at` 记录实际回复的时间，用于冷却判断 |
| `style_profile` | `version`、`profile_json`、`rationale`、`created_at` | 风格档案历史版本 |
| `settings` | `key`、`value` | 当前生效的风格版本号等；每次组装提示词时都从这里读取，回退后无需重启 |
| `chat_sample` | `id`、`group_id`、`sender_alias`、`text`、`msg_time`、`created_at` | 群聊样本（昵称已替换为编号） |

群聊样本与关键词命中记录按各自的保留天数清理，每次风格进化结束后执行一次清理。只有 `status` 为 `answered` 的问答记录计入风格进化的样本数和触发计数。

## 8. 消息接收与触发规则

- 轮询读取每个白名单群中 `sort_seq` 大于该群游标的消息，每轮最多处理 `poll.batch_size` 条；本轮没读完的留到下一轮，不会遗漏。
- **@ 触发**：消息文本中包含 `@` + 智能体在该群的名称：该群在 `bot.nicknames_by_group` 中有配置时用配置的名称，否则用 `bot.nickname`。
- **前缀触发**：消息文本以 `qa.prefixes` 中任一前缀开头。
- 触发后去掉 @ 部分或前缀得到问题文本；只有前缀、后面没有内容的按未触发处理。
- **只 @ 没说话**：只 @ 了昵称、没有其余内容时问题文本为空字符串，仍按问答路由处理：
  - `qa.mention_followup_seconds`（默认 15；0 表示不等待）大于 0 时先记为「待定 @」：按 (群 ID, 发送者) 保存原消息与截止时间（`触发时刻 + mention_followup_seconds`），不立即回答；待定记录只在内存中，程序重启后丢失，可以接受。
  - 截止时间之前，同一发送者在同一群里发来的下一条文本消息（不是 @、不是自己的、不是图片/文件/表情包等媒体或系统消息）被当作提问：问题就是这条消息的正文，上下文取到这条消息为止，走普通问答流程（照常受限流与时效约束、游标照常前移），只回答一次并清除该待定 @。合并优先于关键词匹配与对话窗口内的回复，合并后的消息不写入群聊样本；中间夹着的图片、文件、表情包不影响合并；只有空白的消息不算补充。
  - 超过截止时间仍没有等到同一发送者的补充文本：按「只 @ 没说话」回答一次并清除；超过截止时间后才补来的文本不合并，按原规则处理。
  - `qa.mention_followup_seconds` 为 0 时立即按「只 @ 没说话」回答。
  - 同一 (群, 发送者) 再次只 @ 时覆盖原来的待定记录，截止时间从新的这条重新计算；其他发送者的文本不参与合并。
  - **只 @ 没说话的回答**：交给模型的「本次提问」为固定提示语 `（对方只是 @ 了你，没有说具体内容）`，`qa_log.question` 记录同一提示语，让模型结合上下文自然回应。
- 每条消息最多处理一次：无论回答成功、因限流或免打扰而放弃，还是模型或发送失败，游标都会前移，同一条消息不会再次触发。
- 提问产生的时间距当前超过 `qa.max_question_age_minutes` 时不回答（停机期间积累的旧提问不会被补答），游标照常前移。
- 程序重启后依据游标继续，不重复处理旧消息。首次启动时以当前最新消息作为起点，不处理历史消息。

## 9. 问答流程与人设进化

### 9.1 问答流程

1. 限流与免打扰检查（见第 11 节），未通过则记录并放弃本次回答。
2. 组装提示词：
   - 系统提示词 = `persona.system_prompt_base` + 当前生效的风格档案（渲染为文字）。
   - 上下文 = 接入层读取的该群在本次提问之前的最近 `qa.context_messages` 条原始消息，智能体自己的消息作为助手消息，其余作为用户消息并在前面标注发言人昵称；开启 `qa.anonymize_context` 时昵称替换为编号。
   - 本次问题单独作为最后一条用户消息，并标记为「【本次提问】」。
   - 系统提示词中的回答规则：只回答「本次提问」这一条，上下文只用于理解背景；回复中不使用 @，不点名或称呼其他人。
3. 调用网关的 `/v1/chat/completions` 得到回答，超过 `qa.max_reply_chars` 的部分截断。
4. 发送前再次检查是否已进入免打扰时段。开启 `qa.mention_asker` 时回复文本加上 `@提问者 ` 前缀（默认不加），每段不超过 500 字，分段发送。
5. 写入 `qa_log`，记录当时使用的风格版本号。

### 9.2 人设的两部分

- **固定人设**：`persona.system_prompt_base` 中的名称、身份、回答范围、不回答的话题。只能通过修改配置变更。
- **风格档案**（可变）：结构固定为 `{"tone": "...", "expressions": [...], "emoji_habit": "...", "answer_length": "...", "avoid": [...], "example_dialogs": [{"q": "...", "a": "..."}]}`。初始为空，表示使用默认风格。

### 9.3 风格进化

触发条件（满足任一即执行）：到达 `evolve.time`；或自上次进化以来 `qa_log` 中 `status` 为 `answered` 的新增记录达到 `evolve.min_new_qa` 条；或执行了手动触发命令 `style evolve --now`。

补充规则：进程在 `evolve.time` 没有运行时，下次启动后补跑一次；自上次进化以来没有新增的问答记录或群聊样本时跳过本次进化，避免无依据地改写风格。

流程：

1. 取最近 `evolve.chat_samples` 条 `chat_sample` 与最近 `evolve.qa_samples` 条 `qa_log`。
2. 让大模型依据这些材料输出一份新的风格档案，格式必须符合 9.2 的结构，并附一句话说明改动原因。
3. 校验：必须是合法 JSON 对象；出现未知字段或类型错误即视为不合格；缺失的字段按空值处理。各文本字段长度不超过 500 字，`example_dialogs` 不超过 5 条。校验失败或模型调用失败则放弃本次进化、记录日志，并记为「已尝试」，等待下一次触发条件，不会在后续轮询中反复重试。
4. 保存为新版本并设为当前生效版本；超过 `evolve.keep_versions` 的旧版本删除。
5. 写一条日志，说明新版本号与改动原因。

约束：进化只改风格档案，不触碰固定人设；任何历史版本都可回退（见第 13 节）。

## 10. 关键词监控

每条规则：

```yaml
- id: rule-1                 # 唯一标识
  match: {type: contains, pattern: "关键词"}   # type 为 contains 或 regex
  groups: [all]              # 生效的群 ID 列表，或 all
  reply: {type: text, text: "固定回复内容"}     # 或 {type: llm, instruction: "让模型据此生成回复"}
  cooldown_minutes: 10
```

- 命中后在群里回复：`reply.type` 为 `text` 时发送固定文本；为 `llm` 时把命中的消息与 `instruction` 交给模型生成回复。
- 一条消息命中多条规则时，只按第一条命中的规则回复。
- 冷却按「规则 + 群」计算：同一条规则在同一个群内的冷却时间内只回复一次，依据 `keyword_hit` 表中 `replied` 为真的记录判断；命中但未实际回复（限流、免打扰或失败）的记录不计入冷却。
- `reply.type` 为 `llm` 时，回复沿用固定人设与当前风格档案，并走与问答相同的截断和分段发送流程。
- 关键词回复同样受第 11 节的限流约束。

## 11. 风控与安全

- 每个群每小时最多 `limit.per_group_hourly` 条回复（问答与关键词合计），每分钟最多 `limit.per_group_per_minute` 条。
- 两次发送之间等待 `limit.min_interval_seconds` 范围内的随机时长。限流次数与随机间隔都按「一条逻辑回复」计算，全局生效；同一条回复的各段连续发送，不另计。等待在主循环内进行，等待期间不轮询，但游标按第 8 节的方式续读，不会漏掉消息。
- 免打扰时段 `limit.quiet_hours` 内不发送任何回复：时段内的提问与关键词命中照常读取并推进游标，直接丢弃，不延后到时段结束。模型调用耗时较长时，以实际发送前的检查结果为准。
- 自动发言存在触发微信风控的可能；发送失败只记录日志，等待下一次触发，不自动重试。
- 问答与风格进化都会把群聊内容发送到模型服务（经 magpie 网关转发到对应厂商）。风格进化使用的群聊样本已将昵称替换为编号。

## 12. 错误处理

| 情况 | 处理 |
|---|---|
| 微信未登录或数据库不可读 | 启动时检查失败则退出并提示；运行中出现则记录错误，下一轮重试 |
| 模型调用失败或超时 | 不回复，记录错误 |
| 回复内容为空 | 不回复，记录 |
| 发送失败 | 记录失败原因，不重试 |
| 风格档案校验失败 | 放弃本次进化，继续使用当前版本 |
| 配置缺失或非法 | 启动时报错并指出具体字段 |

## 13. 运行与运维

- 启动：`uv run python -m wechat_group_bot run --config config.yaml`。日志同时输出到控制台与 `log.path`，Ctrl+C 停止。
- 环境检查：`uv run python -m wechat_group_bot check --config config.yaml`，依次检查微信登录状态、数据库可读、网关可达。
- 群列表：`groups list` 列出账号所在群的群名与群 ID，用于填写配置里的白名单。
- 风格版本：`style list` 列出版本，`style show --version N` 查看内容，`style rollback --to N` 回退，`style evolve --now` 立即执行一次进化。

## 14. 测试计划

单元测试（使用假接入层与假模型，不依赖微信和网关）：

- 游标续读：只处理新消息；单轮超过批量上限时分多轮读完且不遗漏；处理失败后游标前移、下一轮不重复；重启后不重复；首次启动不处理历史消息。
- 触发判断：@ 命中（含按群覆盖的昵称）、前缀命中、只 @ 没说话（等待补充后合并 / 到期按提示语回答 / 0 秒立即回答）、智能体自身消息被忽略、超过时效的提问不回答。
- 关键词：contains 与 regex 匹配、群范围、只回复首条命中规则、冷却按规则加群计算、未回复不计冷却。
- 限流：每小时与每分钟上限、一条回复的分段不重复计数、免打扰时段内不回复、发送前复查免打扰。
- 问答：提示词组装（含风格档案、上下文、匿名化开关）、分段发送、截断。
- 风格进化：三种触发条件、无新增样本时跳过、补跑、档案校验、版本保留数量、回退后无需重启。
- 配置：缺失字段、群 ID 格式错误、规则 id 重复、正则无法编译、间隔范围颠倒均报错。

端到端验证（手工）：在仅包含闲置账号与主账号的测试群中，分别验证 @ 问答、关键词回复、风格进化各一次。

## 15. 风险与应对

| 风险 | 应对 |
|---|---|
| 微信版本更新导致库失效 | 关注 `wechatauto-replica` 更新；接入层隔离了库的细节 |
| 闲置账号被风控 | 限流、免打扰、先在测试群验证 |
| 发送依赖可见的微信窗口 | 文档说明运行条件；发送失败有日志 |
| 网关或模型不可用 | 调用失败不回复，记录日志 |
| 风格进化跑偏 | 只改风格档案，保留历史版本，可回退 |

## 16. 未来的扩展

以后需要迁移到 Linux 长期运行时，保持核心模块与智能体模块不变，只替换 `adapter` 层：例如在 Linux 服务器的 Windows 虚拟机中运行本程序，或将接入层拆成独立服务通过 HTTP 供逻辑层调用。

---

## 17. 第二阶段变更（2026-12-22 确认）

以下变更已与需求方确认，与前文冲突之处以本节为准。

### 17.1 已知问题修复

1. **每条消息最多处理一次**：主循环在处理一条消息之前，先把游标推进到这条消息。进程中途崩溃时这条消息不会被重复处理；代价是正在处理的那一条可能得不到回复。
2. **分段回复计入限流**：一条回复只要第一段发送成功，就计入一次限流；后续分段失败不再补记。
3. **关键词命中的时效**：关键词命中与问答一样受 `qa.max_question_age_minutes` 限制，过期的命中只记录日志、不回复。
4. **日志与问答记录的保留**：日志文件按大小轮转（每个 5 MB，保留 3 份备份）；问答记录保留 `storage.qa_retention_days`（默认 90 天）后清理，与群聊样本一起在每次风格进化结束时执行。

### 17.2 风格进化频率改为 cron 表达式

- 新增 `evolve.cron`（默认 `"0 * * * *"`，即每小时的第 0 分钟），使用 croniter 解析，加载时校验，非法表达式报 `ConfigError`。
- 触发判断：上一个 cron 触发时刻晚于上次进化（或上次尝试）的时间即触发；触发后若没有新增样本仍然跳过并记录时间。时区为本地时间。
- 移除 `evolve.time` 与 `evolve.min_new_qa` 两个配置项。

### 17.3 图片与文件的理解

- **消息分类**：接入层把消息分为文本、图片、文件、系统四类，`NewMessage` 增加 `local_id`、`shard`、`msg_type` 字段（图片、文件下载需要 `local_id` 与 `shard`）。图片与文件消息不再视为系统消息，也不写入群聊样本；在问答上下文中以「[图片]」「[文件：文件名]」占位。
- **附件查找**：收到提问后，在提问之前的最近 3 条消息、且距提问不超过 5 分钟的范围内，查找图片与文件，各取最近的一个。
- **图片**：通过库的 `MediaDownloader.download_image` 下载到 `data/media/`，以 base64 图片的形式随问题交给模型；`llm.vision_model` 可单独指定支持图片的模型，留空时使用 `llm.model`。
- **文件**：通过库的 `MediaDownloader.download_file` 下载后提取文本，支持 txt、md、csv、json、pdf、docx，最多取前 8000 字，附在问题之后。
- **失败处理**：下载或解析失败时照常只回答文字问题，并记录原因；单次附件处理超过 60 秒则放弃附件。

### 17.4 新成员欢迎

- **触发**：白名单群内出现内容含「加入了群聊」（被邀请加入）或「加入群聊」（扫描群二维码加入）的系统消息；退群、被移出群聊的通知不在此列。
- **生成**：由模型按当前固定人设与风格档案生成一两句欢迎语，要求不点名、不使用 @；`welcome.instruction` 可追加要求。
- **发送**：与问答共用限流与免打扰；同一群在 `welcome.cooldown_minutes`（默认 10 分钟）内只欢迎一次；`welcome.enabled` 默认 `true`。
- **记录**：欢迎语写入 `qa_log`，`status` 为 `welcome_sent` 或 `welcome_failed`，不计入风格进化的问答样本。

### 17.5 主动活跃模式（2026-12-22 追加）

被 @ 时照常立即回复；此外智能体按固定节奏主动参与群聊。

- **节奏**：每个白名单群独立计时，每 `chatter.interval_minutes`（默认 5 分钟）检查一次。
- **首个周期**：程序启动时开始计第一个周期；启动后不满一个间隔时不主动发言。
- **触发条件**：该群在这段时间内有智能体以外的成员发送的新消息；没有新消息的群不发言，下一个周期从这次检查起算。停机期间积压的旧消息不算这段时间内的新消息。
- **活跃消息**：以这段时间的群聊内容为场景，由模型按人设与风格档案生成 `chatter.messages_per_burst`（默认 2，范围 1–3）条简短消息，按 `chatter.burst_gap_seconds`（默认 8 秒）的间隔逐条发送。要求贴合正在聊的话题，不点名、不使用 @。
- **对话窗口**：活跃消息发出后，该群进入持续 `chatter.listen_seconds`（默认 60 秒）的对话窗口；被 @ 的提问得到回答、或关键词回复发出之后，同样进入对话窗口（已有窗口不缩短截止时间）。窗口内该群的每条新文本消息（智能体自己发的除外）都会得到回复，不需要 @，最多回复 `chatter.max_replies_per_window`（默认 3）条。窗口随每条成功发出的回复续期：从最后一条回复发出后重新计 `chatter.listen_seconds` 秒，静默满这么久才结束；窗口结束后恢复为只响应 @。
- **频率约束**：主动发言使用独立的活跃额度，每个群每小时 `chatter.max_per_hour`（默认 6 条），不占用问答的额度；对话窗口内的回复计入问答的每小时额度（与问答共用 `limit.per_group_hourly` 的计数，重启后仍占问答额度），不受 `limit.per_group_per_minute` 约束，一个窗口最多回复 `chatter.max_replies_per_window` 条，发送前等待取 `chatter.burst_gap_seconds`；免打扰时段内不执行。
- **记录**：活跃消息与窗口内回复写入 `qa_log`，`status` 分别为 `chatter_sent` 与 `conversation_answered`，不计入风格进化的问答样本。
- 周期未到、群内无新消息、免打扰时段这类常态跳过不写记录，只记录真正尝试过的结果（发出、额度用尽、免打扰、失败）。
- **开关**：`chatter.enabled` 默认 `true`，设为 `false` 时恢复为只响应 @ 与关键词。
- **风险提示**：主动发言会提高账号被微信风控的可能性，默认参数偏保守；群聊越冷清，主动发言越显得突兀，建议只在较活跃的群开启。

### 17.6 群聊回复模式 group_reply_mode（2026-12-23 追加）

新增顶层配置 `group_reply_mode`，取值 `window`（默认，行为与上文 17.5 完全一致）或 `all`（对应 AstrBot WeChat Native 插件的 all 模式）。

- **all 模式**：白名单群里每条群成员的文本消息都直接走对话回复流程（`ChatterService.converse`），不需要 @，不检查对话窗口，也不受 `chatter.max_replies_per_window` 限制。
- **媒体消息**：群成员直接发来的图片（`msg_type == 图片`）在 all 模式下也触发回复，图片本身作为附件交给模型；直接发来的表情包只在 `stickers.recognize_received` 为真时回复（通过截图识别）；直接发来的文件仍只作对话上下文、不回复。这两类消息没有文字，用固定的「本次提问」提示语交给模型。
- **停用主动发言**：all 模式下不再执行 `chatter.interval_minutes` 的主动发言检查（每条消息都会回应，主动找话题会重复）。
- **限流与时效**：all 模式的回复计入问答的每小时额度（`limit.per_group_hourly`），不受 `limit.per_group_per_minute` 约束；免打扰时段、`qa.max_question_age_minutes` 时效照常生效，停机期间积压的旧消息不回复。
- **其余路由不变**：@ 提问与前缀触发仍走问答流程，关键词规则仍优先于普通消息回复，入群欢迎照旧。

### 17.7 对话窗口简化（2026-12-23 追加）

按使用反馈，window 模式做了简化：**移除每窗口回复条数上限与每 5 分钟的主动发言**。本节取代 17.5 中关于主动发言节奏、活跃额度与每窗口回复上限的约定，以及 17.6 中「all 模式停用周期主动发言」「受 chatter.max_replies_per_window 限制」的表述。

- **对话窗口的打开**：只由成功发出的问答回复（`answered`）与关键词回复打开。不再有主动发言；群里没人 @ 也不在窗口内时，普通消息只写入群聊样本，不回复、不调用模型。
- **无条数上限**：窗口内群成员的每条文字消息都得到回复（`converse`），只要窗口还在（每条成功回复都会把截止时间续期 `chatter.listen_seconds` 秒）就一直回复；静默满 `chatter.listen_seconds`（默认 60 秒）窗口才结束。
- **配置**：`chatter` 段只保留 `enabled`（对话窗口开关，默认 `true`）、`listen_seconds`（默认 60）、`reply_gap_seconds`（窗口内两次回复间的等待，默认 8，0 表示不等待）；移除 `interval_minutes`、`messages_per_burst`、`burst_gap_seconds`、`max_replies_per_window`、`max_per_hour`、`instruction` 六个配置项及对应的主动发言实现（`maybe_start`/`due`/解析 burst 等）、活跃限流器与重启恢复。
- **额度与记录不变**：窗口内回复仍计入问答的每小时额度 `limit.per_group_hourly`（重启后仍占额度），不受 `limit.per_group_per_minute` 约束；免打扰、时效、发送结果写入 `qa_log`（`conversation_*`）与不计入风格进化的规则不变。
- 相关无用的数据库查询（`recent_qa_send_times`、`chat_samples_since`）一并移除；`chat_sample` 表仍供风格进化使用，照常记录普通群消息。

### 17.8 熄屏/锁屏时的发送保护（2026-12-23 追加）

熄屏或锁屏时，wechatauto 的 UIA 粘贴会落空、按坐标点击会落到锁屏窗口、截屏会报 `screen grab failed`，最终都变成 `send_failed`，这条回复就丢了。为此在统一发送流程 `AnswerService.send_reply` 里、真正发送之前加一道桌面检查：

- **检查**（`utils/desktop.py::desktop_ready`，仅 Windows）：`OpenInputDesktop` 取当前输入桌面并确认名字为 `Default`（锁屏时是 `Winlogon` 等）；再用 PIL `ImageGrab` 截一小块屏幕确认截屏可用（熄屏时会失败）。检查本身抛异常按不可用处理。非 Windows 恒为可用。
- **等待**：不可用时不再往下发送，每隔 `DESKTOP_CHECK_INTERVAL_SECONDS`（2 秒）重新检查，最多等 `qa.max_question_age_minutes`（默认 10 分钟）。等待期间主循环停在这里、监听线程照常把新消息排进队列。桌面恢复后按当前时间重新检查免打扰时段，再用恢复后的时间记录限流并发送。时钟与 `sleep` 仍来自构造参数。
- **超时**：等满仍未恢复则放弃这次发送，返回 `desktop_unavailable`；调用方分别记为 `send_skipped_desktop`（问答）、`conversation_skipped_desktop`（对话窗口回复）、`welcome_skipped_desktop`（欢迎语）。都不是发送故障，不计入限流记录、不打开对话窗口、不开启欢迎冷却；关键词回复不标记为已回复。
- **接入**：`AnswerService` 新增可选参数 `desktop_ready`，缺省 `None` 表示不检查（单测与不依赖 Windows 桌面的调用方保持原行为）。命令行入口 `cli.cmd_run` 把 `utils.desktop.desktop_ready` 传给问答、欢迎与对话窗口服务（后者传给其内部的 `AnswerService`）。

---

## 18. 第三阶段变更：emoji 与表情包（2026-12-22 确认）

微信 4.x 把表情包内容加密存放，`wechatauto-replica` 不能直接取出表情文件；因此表情包功能按下面的方式实现。

### 18.1 聊天中使用 emoji

回复规则允许并鼓励模型自然地使用 emoji 表达情绪，但不要求每句都带，也不要用 emoji 代替文字内容。

### 18.2 表情包库与发送

- **表情包库**：目录 `stickers.dir`（默认 `data/stickers/`），由需求方放入 GIF 或 PNG 文件。程序定期扫描（`stickers.scan_interval_minutes`，默认 10 分钟，启动时也扫描一次），对新文件用看图模型生成一句描述和若干标签（GIF 取第一帧），存入 `sticker` 表；生成失败的文件记录日志，下次扫描重试。
- **发送方式**：以图片消息发送（微信限制：无法以表情面板中的表情气泡形式发出）。接入层新增 `send_image(group_id, path) -> SendResult`，绑定智能体账号自己的微信窗口。
- **模型选择表情**：问答、对话窗口回复、主动活跃发言时，系统提示词附带表情包库清单（`stickers.max_candidates`，默认 60 条：编号与描述）。模型在回复中单独一行写 `[表情: 编号]` 表示要发送该表情；程序把这一行从文字中去掉，文字部分照常发送后，再发送表情图片（`stickers.max_per_reply`，默认每条回复最多 1 张）。编号不存在或文件缺失时只发文字并记录日志。
- **额度**：一条回复中的文字与表情合起来算一条逻辑回复，计入现有的发送限流。
- **管理命令**：`stickers list` 列出库中的表情与描述；`stickers add <路径...>` 把文件复制进库并立即建立索引；`stickers remove <编号>` 删除。
- **开关**：`stickers.enabled` 默认 `true`；表情包库为空时不向模型提供清单，行为与之前一致。

### 18.3 识别收到的表情包（实验性，默认关闭）

- `stickers.recognize_received` 默认 `false`。
- 打开后：提问之前的最近 3 条消息、5 分钟内若有表情包消息（库标记为「动画表情」），程序打开该群聊天窗口，在消息列表当前显示的范围里找到最靠下的一条「动画表情」消息行截图（沿用库的「打开会话 → 定位表情消息行 → 截图」做法，不向历史消息翻页），裁掉发送者的头像与昵称后，把截图作为图片随问题交给模型。
- 该功能需要操作微信窗口。截到的是聊天窗口里当前可见的最靠下一条表情消息，不一定是群里最新的那一条；表情被挤出可视区、窗口打不开或截图不可用时，照常只回答文字问题并记录日志。
