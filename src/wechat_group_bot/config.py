"""配置加载与校验。

配置来自 YAML。这里负责补默认值，并在启动时把非法配置拦下来；
错误信息带字段名，便于直接定位到配置文件里的那一行。
"""
from __future__ import annotations

import re
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from croniter import CroniterBadDateError, croniter

GROUP_ID_RE = re.compile(r"^\d+@chatroom$")
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:3425/v1"
DEFAULT_EVOLVE_CRON = "0 * * * *"
DEFAULT_MEDIA_DIR = "data/media"
DEFAULT_WELCOME_COOLDOWN_MINUTES = 10
DEFAULT_MENTION_FOLLOWUP_SECONDS = 15
DEFAULT_WELCOME_INSTRUCTION = "简短友好，一两句话，介绍自己能帮忙做什么"
DEFAULT_CHATTER_INTERVAL_MINUTES = 5
DEFAULT_CHATTER_MESSAGES_PER_BURST = 2
# 一次主动发言的条数上限：再多就成了刷屏，也会更快耗尽每小时的活跃额度
MAX_CHATTER_MESSAGES_PER_BURST = 3
DEFAULT_CHATTER_BURST_GAP_SECONDS = 8
DEFAULT_CHATTER_LISTEN_SECONDS = 60
DEFAULT_CHATTER_MAX_REPLIES_PER_WINDOW = 3
DEFAULT_CHATTER_MAX_PER_HOUR = 6
DEFAULT_CHATTER_INSTRUCTION = "贴合群里最近聊的话题，简短自然，不要刷屏，不点名、不使用 @"
# 群聊回复模式（对应 AstrBot 插件的 group_reply_mode）：
# window = 只在被 @/前缀提问、关键词命中、对话窗口内回复；all = 白名单群里每条群成员消息都回复
GROUP_REPLY_MODE_WINDOW = "window"
GROUP_REPLY_MODE_ALL = "all"
DEFAULT_GROUP_REPLY_MODE = GROUP_REPLY_MODE_WINDOW
DEFAULT_STICKERS_DIR = "data/stickers"
DEFAULT_STICKERS_SCAN_INTERVAL_MINUTES = 10
# 单次扫描最多用多少秒为新文件建立索引：看图模型逐张描述很慢，一次扫描不能长时间拖住主循环
DEFAULT_STICKERS_SCAN_BUDGET_SECONDS = 20
# 交给模型的清单最多列这么多张表情：清单越长，提示词越长，模型也越难挑
DEFAULT_STICKERS_MAX_CANDIDATES = 60
DEFAULT_STICKERS_MAX_PER_REPLY = 1


class ConfigError(ValueError):
    """配置非法。消息形如「字段名: 原因」。"""


@dataclass(frozen=True)
class KeywordRule:
    id: str
    match_type: str            # contains | regex
    pattern: str
    groups: tuple[str, ...]    # ("all",) 表示所有白名单群
    reply_type: str            # text | llm
    reply_text: str = ""
    reply_instruction: str = ""
    cooldown_minutes: int = 10
    regex: re.Pattern | None = field(default=None, compare=False, repr=False)

    def applies_to(self, group_id: str) -> bool:
        return "all" in self.groups or group_id in self.groups

    def matches(self, text: str) -> bool:
        if self.match_type == "contains":
            return self.pattern in text
        return self.regex is not None and self.regex.search(text) is not None


@dataclass(frozen=True)
class Config:
    nickname: str
    account: str
    nicknames_by_group: dict[str, str]
    prefixes: tuple[str, ...]
    mention_asker: bool
    context_messages: int
    anonymize_context: bool
    max_question_age_minutes: int
    mention_followup_seconds: int
    max_reply_chars: int
    attachment_lookback_messages: int
    attachment_max_age_minutes: int
    attachment_max_chars: int
    welcome_enabled: bool
    welcome_cooldown_minutes: int
    welcome_instruction: str
    chatter_enabled: bool
    chatter_interval_minutes: int
    chatter_messages_per_burst: int
    chatter_burst_gap_seconds: int
    chatter_listen_seconds: int
    chatter_max_replies_per_window: int
    chatter_max_per_hour: int
    chatter_instruction: str
    group_reply_mode: str
    stickers_enabled: bool
    stickers_dir: str
    stickers_scan_interval_minutes: int
    stickers_scan_budget_seconds: int
    stickers_max_candidates: int
    stickers_max_per_reply: int
    stickers_recognize_received: bool
    groups: tuple[str, ...]
    keywords: tuple[KeywordRule, ...]
    llm_base_url: str
    llm_model: str
    llm_timeout_seconds: int
    llm_api_key: str
    llm_vision_model: str
    evolve_cron: str
    evolve_chat_samples: int
    evolve_qa_samples: int
    evolve_keep_versions: int
    system_prompt_base: str
    per_group_hourly: int
    per_group_per_minute: int
    min_interval_seconds: tuple[int, int]
    quiet_start_minute: int
    quiet_end_minute: int
    poll_interval_seconds: int
    poll_batch_size: int
    storage_path: str
    media_dir: str
    chat_sample_retention_days: int
    keyword_hit_retention_days: int
    qa_retention_days: int
    log_path: str

    def nickname_for(self, group_id: str) -> str:
        return self.nicknames_by_group.get(group_id, self.nickname)


def _get(data: Any, *keys: str) -> Any:
    """按路径取必填项，缺失时抛出带字段名的错误。"""
    cur = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            raise ConfigError(f"{'.'.join(keys)}: 必填项缺失")
        cur = cur[k]
    return cur


def _get_opt(data: Any, keys: tuple[str, ...], default: Any) -> Any:
    """按路径取可选项；路径上任何一层缺失或为 null 都视为没写，返回默认值。

    YAML 里「api_key:」这样留空的值会读成 None，若不处理就会变成字符串 "None" 被带进运行时。
    """
    cur = data
    for k in keys:
        if not isinstance(cur, dict) or cur.get(k) is None:
            return default
        cur = cur[k]
    return cur


def _int_like(value: Any) -> bool:
    """整数、整数值的浮点数、纯数字字符串都视为整数；布尔值不算（bool 是 int 的子类，否则 True 会被当成 1）。"""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return value.is_integer()
    if isinstance(value, str):
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    return isinstance(value, int)


def _parse_interval(raw: Any) -> tuple[int, int]:
    """limit.min_interval_seconds：恰好两个非负整数 [下界, 上界]，且下界不大于上界。

    这两个值直接作为随机等待的区间，带小数的值若放行会被 int() 悄悄截断。
    """
    field = "limit.min_interval_seconds"
    if not isinstance(raw, (list, tuple)) or len(raw) != 2 or not all(_int_like(v) for v in raw):
        raise ConfigError(f"{field}: 应为 [下界, 上界] 两个非负整数，实际为 {raw!r}")
    lo, hi = (int(v) for v in raw)
    if lo < 0 or hi < 0:
        raise ConfigError(f"{field}: 不能为负数，实际为 {raw!r}")
    if lo > hi:
        raise ConfigError(f"{field}: 下界不能大于上界")
    return lo, hi


def _parse_non_negative_int(raw: Any, field: str) -> int:
    """取一个非负整数配置项。

    负数会让「过期时间点」落到未来，把刚写入的记录全部删掉；
    带小数的值若放行会被 int() 悄悄截断，所以在这一步就拦下。
    """
    if not _int_like(raw):
        raise ConfigError(f"{field}: 应为非负整数，实际为 {raw!r}")
    value = int(raw)
    if value < 0:
        raise ConfigError(f"{field}: 不能为负数，实际为 {raw!r}")
    return value


def _parse_positive_int(raw: Any, field: str, maximum: int | None = None) -> int:
    """取一个正整数配置项，可选用 maximum 限定上限。

    这些值是间隔、时长或条数，0 与负数都没有意义：例如主动发言的间隔为 0 时，每一轮轮询都会重新尝试发言。
    """
    value = _parse_non_negative_int(raw, field)
    if value < 1:
        raise ConfigError(f"{field}: 必须 ≥ 1，实际为 {raw!r}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{field}: 不能超过 {maximum}，实际为 {raw!r}")
    return value


def _parse_bool(raw: Any, field: str) -> bool:
    """取一个开关配置项，只认真正的布尔值。

    带引号的 "false" 若按真值处理会被当成「开启」：用户以为关掉了某个功能，机器人却照常执行。
    """
    if not isinstance(raw, bool):
        raise ConfigError(f"{field}: 应为 true 或 false，实际为 {raw!r}")
    return raw


def _parse_instruction(raw: Any, field: str) -> str:
    """取对模型生成内容的额外要求：必须是去掉首尾空白后不为空的字符串。

    要求决定生成内容的长度与内容：留空时模型只被告知「要写点什么」，可能写出长篇大论。
    """
    if not isinstance(raw, str):
        raise ConfigError(f"{field}: 应为字符串，实际为 {raw!r}")
    instruction = raw.strip()
    if not instruction:
        raise ConfigError(f"{field}: 不能为空")
    return instruction


def _load_nicknames_by_group(raw: Any) -> dict[str, str]:
    """bot.nicknames_by_group：{群 ID: 昵称}。

    某个群的昵称为空时，该群的触发词会退化成单独的「@」，所以在这里直接拦下。
    """
    mapping = _get_opt(raw, ("bot", "nicknames_by_group"), {})
    if not isinstance(mapping, dict):
        raise ConfigError("bot.nicknames_by_group: 应为「群 ID: 昵称」的映射")
    nicknames = {}
    for group_id, value in mapping.items():
        nickname = "" if value is None else str(value).strip()
        if not nickname:
            raise ConfigError(f"bot.nicknames_by_group: 昵称不能为空（群 {group_id}）")
        nicknames[str(group_id)] = nickname
    return nicknames


def _load_welcome(raw: Any) -> tuple[bool, int, str]:
    """welcome 段：开关、同一群两次欢迎之间的冷却分钟数、对欢迎语的额外要求。"""
    cooldown = _parse_non_negative_int(
        _get_opt(raw, ("welcome", "cooldown_minutes"), DEFAULT_WELCOME_COOLDOWN_MINUTES),
        "welcome.cooldown_minutes")
    return (_parse_bool(_get_opt(raw, ("welcome", "enabled"), True), "welcome.enabled"),
            cooldown,
            _parse_instruction(_get_opt(raw, ("welcome", "instruction"), DEFAULT_WELCOME_INSTRUCTION),
                               "welcome.instruction"))


def _load_chatter(raw: Any) -> dict[str, Any]:
    """chatter 段：主动活跃模式的开关、节奏、数量上限与发言要求。

    返回的字典以 Config 的同名字段为键，构造 Config 时直接展开。
    """
    section = ("chatter",)
    return {
        "chatter_enabled": _parse_bool(_get_opt(raw, (*section, "enabled"), True), "chatter.enabled"),
        "chatter_interval_minutes": _parse_positive_int(
            _get_opt(raw, (*section, "interval_minutes"), DEFAULT_CHATTER_INTERVAL_MINUTES),
            "chatter.interval_minutes"),
        "chatter_messages_per_burst": _parse_positive_int(
            _get_opt(raw, (*section, "messages_per_burst"), DEFAULT_CHATTER_MESSAGES_PER_BURST),
            "chatter.messages_per_burst", maximum=MAX_CHATTER_MESSAGES_PER_BURST),
        "chatter_burst_gap_seconds": _parse_non_negative_int(
            _get_opt(raw, (*section, "burst_gap_seconds"), DEFAULT_CHATTER_BURST_GAP_SECONDS),
            "chatter.burst_gap_seconds"),
        "chatter_listen_seconds": _parse_positive_int(
            _get_opt(raw, (*section, "listen_seconds"), DEFAULT_CHATTER_LISTEN_SECONDS),
            "chatter.listen_seconds"),
        "chatter_max_replies_per_window": _parse_positive_int(
            _get_opt(raw, (*section, "max_replies_per_window"), DEFAULT_CHATTER_MAX_REPLIES_PER_WINDOW),
            "chatter.max_replies_per_window"),
        "chatter_max_per_hour": _parse_positive_int(
            _get_opt(raw, (*section, "max_per_hour"), DEFAULT_CHATTER_MAX_PER_HOUR), "chatter.max_per_hour"),
        "chatter_instruction": _parse_instruction(
            _get_opt(raw, (*section, "instruction"), DEFAULT_CHATTER_INSTRUCTION), "chatter.instruction"),
    }


def _parse_quiet_hours(text: str) -> tuple[int, int]:
    m = re.match(r"^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$", str(text))
    if not m:
        raise ConfigError("limit.quiet_hours: 格式应为 HH:MM-HH:MM")
    start = int(m[1]) * 60 + int(m[2])
    end = int(m[3]) * 60 + int(m[4])
    if start == end:
        raise ConfigError("limit.quiet_hours: 起止时间不能相同")
    return start, end


def _load_stickers(raw: Any) -> dict[str, Any]:
    """stickers 段：表情包库的开关、目录、扫描间隔与单次扫描的时间预算，以及清单与发送数量的上限。

    返回的字典以 Config 的同名字段为键，构造 Config 时直接展开。
    """
    section = ("stickers",)
    directory = _get_opt(raw, (*section, "dir"), DEFAULT_STICKERS_DIR)
    if not isinstance(directory, str) or not directory.strip():
        # 目录留空时扫描会落到当前目录，把程序自己的文件都当成表情图片去尝试
        raise ConfigError(f"stickers.dir: 应为非空的目录路径，实际为 {directory!r}")
    return {
        "stickers_enabled": _parse_bool(_get_opt(raw, (*section, "enabled"), True), "stickers.enabled"),
        "stickers_dir": directory.strip(),
        "stickers_scan_interval_minutes": _parse_positive_int(
            _get_opt(raw, (*section, "scan_interval_minutes"), DEFAULT_STICKERS_SCAN_INTERVAL_MINUTES),
            "stickers.scan_interval_minutes"),
        "stickers_scan_budget_seconds": _parse_positive_int(
            _get_opt(raw, (*section, "scan_budget_seconds"), DEFAULT_STICKERS_SCAN_BUDGET_SECONDS),
            "stickers.scan_budget_seconds"),
        "stickers_max_candidates": _parse_positive_int(
            _get_opt(raw, (*section, "max_candidates"), DEFAULT_STICKERS_MAX_CANDIDATES),
            "stickers.max_candidates"),
        "stickers_max_per_reply": _parse_positive_int(
            _get_opt(raw, (*section, "max_per_reply"), DEFAULT_STICKERS_MAX_PER_REPLY),
            "stickers.max_per_reply"),
        # 识别收到的表情包要操作微信窗口截图，是实验性功能：默认关闭
        "stickers_recognize_received": _parse_bool(
            _get_opt(raw, (*section, "recognize_received"), False), "stickers.recognize_received"),
    }


def _load_rules(raw: Any) -> tuple[KeywordRule, ...]:
    rules: list[KeywordRule] = []
    seen: set[str] = set()
    for i, item in enumerate(raw or []):
        rid = str(_get(item, "id"))
        if rid in seen:
            raise ConfigError(f"keywords[{i}].id: 重复的规则 id「{rid}」")
        seen.add(rid)
        match_type = str(_get(item, "match", "type"))
        pattern = str(_get(item, "match", "pattern"))
        regex = None
        if match_type == "regex":
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"keywords[{i}].match.pattern: 正则无法编译（{exc}）") from exc
        elif match_type != "contains":
            raise ConfigError(f"keywords[{i}].match.type: 只能是 contains 或 regex")
        reply_type = str(_get(item, "reply", "type"))
        if reply_type not in ("text", "llm"):
            raise ConfigError(f"keywords[{i}].reply.type: 只能是 text 或 llm")
        rule = KeywordRule(
            id=rid,
            match_type=match_type,
            pattern=pattern,
            groups=tuple(str(g) for g in (_get_opt(item, ("groups",), ["all"]) or ["all"])),
            reply_type=reply_type,
            reply_text=str(_get_opt(item, ("reply", "text"), "")),
            reply_instruction=str(_get_opt(item, ("reply", "instruction"), "")),
            cooldown_minutes=int(_get_opt(item, ("cooldown_minutes",), 10)),
            regex=regex,
        )
        if rule.reply_type == "text" and not rule.reply_text:
            raise ConfigError(f"keywords[{i}].reply.text: text 类型规则必须填写回复内容")
        if rule.reply_type == "llm" and not rule.reply_instruction:
            raise ConfigError(f"keywords[{i}].reply.instruction: llm 类型规则必须填写生成要求")
        rules.append(rule)
    return tuple(rules)


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    nickname = str(_get(raw, "bot", "nickname")).strip()
    if not nickname:
        # 空昵称会让触发词退化成单独的「@」，任何带 @ 的消息都会被当成提问
        raise ConfigError("bot.nickname: 不能为空")
    # 多个微信同时登录时，库自动选择的账号可能不是智能体所用账号；这里允许显式指定账号目录名
    account = str(_get_opt(raw, ("bot", "account"), "") or "").strip()
    groups_raw = _get(raw, "groups")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise ConfigError("groups: 不能为空")
    for g in groups_raw:
        if not GROUP_ID_RE.match(str(g)):
            raise ConfigError(f"groups: 「{g}」不是 xxxx@chatroom 格式")
    lo, hi = _parse_interval(_get_opt(raw, ("limit", "min_interval_seconds"), [20, 60]))
    evolve_cron = str(_get_opt(raw, ("evolve", "cron"), DEFAULT_EVOLVE_CRON)).strip()
    if not croniter.is_valid(evolve_cron):
        # 表达式留到运行时才解析的话，主循环每一轮计算触发时刻都会抛异常
        raise ConfigError("evolve.cron: 不是合法的 cron 表达式")
    try:
        # 语法合法但永远不会出现的日期（如 2 月 31 日）同样会在运行时每轮抛异常，加载时一并拦下
        croniter(evolve_cron, datetime.now()).get_prev()
    except CroniterBadDateError as exc:
        raise ConfigError(f"evolve.cron: 表达式永远不会触发（{exc}）") from exc
    keep = int(_get_opt(raw, ("evolve", "keep_versions"), 10))
    if keep < 1:
        raise ConfigError("evolve.keep_versions: 必须 ≥ 1")
    start, end = _parse_quiet_hours(_get_opt(raw, ("limit", "quiet_hours"), "23:00-08:00"))
    media_dir = str(_get_opt(raw, ("storage", "media_dir"), DEFAULT_MEDIA_DIR)).strip()
    if not media_dir:
        # 下载目录留空时，库会把附件写进它自带的默认目录（用户文档目录），与 storage.path 不在一处，出了问题难以排查
        raise ConfigError("storage.media_dir: 不能为空")
    welcome_enabled, welcome_cooldown, welcome_instruction = _load_welcome(raw)
    chatter = _load_chatter(raw)
    stickers = _load_stickers(raw)
    group_reply_mode = _get_opt(raw, ("group_reply_mode",), DEFAULT_GROUP_REPLY_MODE)
    group_reply_mode = DEFAULT_GROUP_REPLY_MODE if group_reply_mode is None else str(group_reply_mode).strip()
    if group_reply_mode not in (GROUP_REPLY_MODE_WINDOW, GROUP_REPLY_MODE_ALL):
        raise ConfigError("group_reply_mode: 只能是 window 或 all")
    return Config(
        nickname=nickname,
        account=account,
        nicknames_by_group=_load_nicknames_by_group(raw),
        prefixes=tuple(str(p) for p in _get_opt(raw, ("qa", "prefixes"), [])),
        mention_asker=bool(_get_opt(raw, ("qa", "mention_asker"), False)),
        context_messages=int(_get_opt(raw, ("qa", "context_messages"), 10)),
        anonymize_context=bool(_get_opt(raw, ("qa", "anonymize_context"), False)),
        max_question_age_minutes=int(_get_opt(raw, ("qa", "max_question_age_minutes"), 10)),
        # 只 @ 没说话后等待同一发送者补充问题的最长秒数：0 表示不等待，立即按「只 @ 没说话」回答；
        # 负数会让截止时间落到触发之前，带小数的值若放行会被悄悄截断
        mention_followup_seconds=_parse_non_negative_int(
            _get_opt(raw, ("qa", "mention_followup_seconds"), DEFAULT_MENTION_FOLLOWUP_SECONDS),
            "qa.mention_followup_seconds"),
        # 回复长度的上限为 0 时每条回复都会被截成空串，负数会让切片丢掉末尾几个字：必须是正整数
        max_reply_chars=_parse_positive_int(
            _get_opt(raw, ("qa", "max_reply_chars"), 800), "qa.max_reply_chars"),
        # 三个附件参数都是条数、时长或字数：负数没有意义，带小数的值若放行会被悄悄截断
        attachment_lookback_messages=_parse_non_negative_int(
            _get_opt(raw, ("qa", "attachment_lookback_messages"), 3), "qa.attachment_lookback_messages"),
        attachment_max_age_minutes=_parse_non_negative_int(
            _get_opt(raw, ("qa", "attachment_max_age_minutes"), 5), "qa.attachment_max_age_minutes"),
        attachment_max_chars=_parse_non_negative_int(
            _get_opt(raw, ("qa", "attachment_max_chars"), 8000), "qa.attachment_max_chars"),
        groups=tuple(str(g) for g in groups_raw),
        keywords=_load_rules(_get_opt(raw, ("keywords",), [])),
        llm_base_url=str(_get_opt(raw, ("llm", "base_url"), DEFAULT_LLM_BASE_URL)),
        llm_model=str(_get(raw, "llm", "model")),
        llm_timeout_seconds=int(_get_opt(raw, ("llm", "timeout_seconds"), 60)),
        llm_api_key=str(_get_opt(raw, ("llm", "api_key"), "")),
        llm_vision_model=str(_get_opt(raw, ("llm", "vision_model"), "") or "").strip(),
        evolve_cron=evolve_cron,
        evolve_chat_samples=int(_get_opt(raw, ("evolve", "chat_samples"), 200)),
        evolve_qa_samples=int(_get_opt(raw, ("evolve", "qa_samples"), 50)),
        evolve_keep_versions=keep,
        system_prompt_base=str(_get(raw, "persona", "system_prompt_base")),
        per_group_hourly=int(_get_opt(raw, ("limit", "per_group_hourly"), 5)),
        per_group_per_minute=int(_get_opt(raw, ("limit", "per_group_per_minute"), 1)),
        min_interval_seconds=(lo, hi),
        quiet_start_minute=start,
        quiet_end_minute=end,
        # 新消息由后台监听线程发现，它只读取微信数据库、开销小：默认每秒检查一次
        poll_interval_seconds=int(_get_opt(raw, ("poll", "interval_seconds"), 1)),
        poll_batch_size=int(_get_opt(raw, ("poll", "batch_size"), 30)),
        storage_path=str(_get_opt(raw, ("storage", "path"), "data/bot.db")),
        media_dir=media_dir,
        welcome_enabled=welcome_enabled,
        welcome_cooldown_minutes=welcome_cooldown,
        welcome_instruction=welcome_instruction,
        group_reply_mode=group_reply_mode,
        **chatter,
        **stickers,
        chat_sample_retention_days=int(_get_opt(raw, ("storage", "chat_sample_retention_days"), 30)),
        keyword_hit_retention_days=int(_get_opt(raw, ("storage", "keyword_hit_retention_days"), 30)),
        qa_retention_days=_parse_non_negative_int(
            _get_opt(raw, ("storage", "qa_retention_days"), 90), "storage.qa_retention_days"),
        log_path=str(_get_opt(raw, ("log", "path"), "logs/bot.log")),
    )
