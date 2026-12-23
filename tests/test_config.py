import pytest
import yaml

from wechat_group_bot.config import ConfigError, load_config


def _write(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _base():
    return {
        "bot": {"nickname": "小助手"},
        "groups": ["123@chatroom"],
        "llm": {"model": "m1"},
        "persona": {"system_prompt_base": "你是小助手"},
    }


def test_load_minimal_config_fills_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert cfg.nickname == "小助手"
    assert cfg.account == ""
    assert cfg.groups == ("123@chatroom",)
    assert cfg.llm_base_url == "http://127.0.0.1:3425/v1"
    assert cfg.quiet_start_minute == 23 * 60
    assert cfg.quiet_end_minute == 8 * 60
    assert cfg.min_interval_seconds == (20, 60)


def test_poll_interval_defaults_to_one_second(tmp_path):
    # 新消息由后台监听线程发现，它只读取微信数据库、开销小：默认每秒检查一次
    assert load_config(_write(tmp_path, _base())).poll_interval_seconds == 1


def test_nickname_can_be_overridden_per_group(tmp_path):
    data = _base()
    data["bot"]["nicknames_by_group"] = {"123@chatroom": "群里的名字"}
    cfg = load_config(_write(tmp_path, data))
    assert cfg.nickname_for("123@chatroom") == "群里的名字"
    assert cfg.nickname_for("9@chatroom") == "小助手"


def test_group_nickname_is_stripped(tmp_path):
    data = _base()
    data["bot"]["nicknames_by_group"] = {"123@chatroom": "  群里的名字  "}
    assert load_config(_write(tmp_path, data)).nickname_for("123@chatroom") == "群里的名字"


@pytest.mark.parametrize("value", ["  ", "", None])
def test_empty_group_nickname_is_rejected(tmp_path, value):
    # 按群覆盖的昵称为空时，该群的 @ 触发词会退化成单独的「@」；启动时就要拦下
    data = _base()
    data["bot"]["nicknames_by_group"] = {"123@chatroom": value}
    with pytest.raises(ConfigError, match="bot.nicknames_by_group: 昵称不能为空"):
        load_config(_write(tmp_path, data))


def test_group_nicknames_must_be_a_mapping(tmp_path):
    data = _base()
    data["bot"]["nicknames_by_group"] = ["123@chatroom"]
    with pytest.raises(ConfigError, match="bot.nicknames_by_group"):
        load_config(_write(tmp_path, data))


def test_empty_values_fall_back_to_defaults(tmp_path):
    # YAML 里留空（null）的项等同于没写：不能变成字符串 "None"，也不能把空值带进运行时
    data = _base()
    data["llm"]["api_key"] = None
    data["llm"]["base_url"] = None
    data["storage"] = {"path": None, "qa_retention_days": None}
    data["log"] = {"path": None}
    data["evolve"] = {"cron": None}
    data["limit"] = {"min_interval_seconds": None}
    cfg = load_config(_write(tmp_path, data))
    assert cfg.llm_api_key == ""
    assert cfg.llm_base_url == "http://127.0.0.1:3425/v1"
    assert (cfg.storage_path, cfg.log_path) == ("data/bot.db", "logs/bot.log")
    assert (cfg.qa_retention_days, cfg.min_interval_seconds) == (90, (20, 60))
    assert cfg.evolve_cron == "0 * * * *"


@pytest.mark.parametrize("interval", [
    [20],            # 只有一个数
    [1, 2, 3],       # 多于两个数
    "20-60",         # 不是列表
    [20, None],      # 缺一个数
    [-1, 60],        # 负数
    [20, -60],
    [True, 60],      # 布尔值不是数字
    [1.5, 60],       # 带小数，会被悄悄截断
    [60, 20],        # 下界大于上界
])
def test_invalid_min_interval_is_rejected(tmp_path, interval):
    data = _base()
    data["limit"] = {"min_interval_seconds": interval}
    with pytest.raises(ConfigError, match="limit.min_interval_seconds"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("interval, expected", [
    ([20, 60], (20, 60)),
    (["20", "60"], (20, 60)),
    ([20.0, 60], (20, 60)),
    ([0, 0], (0, 0)),
])
def test_min_interval_accepts_int_like_values(tmp_path, interval, expected):
    data = _base()
    data["limit"] = {"min_interval_seconds": interval}
    assert load_config(_write(tmp_path, data)).min_interval_seconds == expected


@pytest.mark.parametrize("value", ["", "every hour", "61 * * * *", "0 0 0", 123, True])
def test_invalid_evolve_cron_is_rejected(tmp_path, value):
    # 进化触发时刻由 croniter 解析：表达式不合法必须在加载配置时报错，
    # 否则主循环每一轮轮询都会在计算触发时刻时抛异常
    data = _base()
    data["evolve"] = {"cron": value}
    with pytest.raises(ConfigError, match="evolve.cron: 不是合法的 cron 表达式"):
        load_config(_write(tmp_path, data))


def test_evolve_cron_defaults_to_hourly(tmp_path):
    assert load_config(_write(tmp_path, _base())).evolve_cron == "0 * * * *"


def test_evolve_cron_rejects_dates_that_never_occur(tmp_path):
    # 语法合法但永远不会出现的日期（2 月 31 日）在加载时就要拦下，否则运行时每轮计算触发时刻都会抛异常
    data = _base()
    data["evolve"] = {"cron": "0 0 31 2 *"}
    with pytest.raises(ConfigError, match="永远不会触发"):
        load_config(_write(tmp_path, data))
    data["evolve"] = {"cron": "0 0 29 2 *"}  # 2 月 29 日少见但确实存在
    assert load_config(_write(tmp_path, data)).evolve_cron == "0 0 29 2 *"


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.pop("groups"), "groups"),
    (lambda d: d["groups"].append("bad"), "groups"),
    (lambda d: d["bot"].pop("nickname"), "bot.nickname"),
    (lambda d: d["bot"].__setitem__("nickname", " "), "bot.nickname"),
    (lambda d: d["llm"].pop("model"), "llm.model"),
])
def test_invalid_config_reports_field(tmp_path, mutate, field):
    data = _base()
    mutate(data)
    with pytest.raises(ConfigError) as ei:
        load_config(_write(tmp_path, data))
    assert field in str(ei.value)


def test_keyword_rules_are_validated(tmp_path):
    data = _base()
    data["keywords"] = [
        {"id": "r1", "match": {"type": "regex", "pattern": "("}, "groups": ["all"],
         "reply": {"type": "text", "text": "x"}},
    ]
    with pytest.raises(ConfigError, match="正则无法编译"):
        load_config(_write(tmp_path, data))
    data["keywords"] = [
        {"id": "r1", "match": {"type": "contains", "pattern": "a"}, "groups": ["all"],
         "reply": {"type": "text", "text": "x"}},
        {"id": "r1", "match": {"type": "contains", "pattern": "b"}, "groups": ["all"],
         "reply": {"type": "text", "text": "y"}},
    ]
    with pytest.raises(ConfigError, match="重复"):
        load_config(_write(tmp_path, data))


def test_interval_bounds_and_keep_versions(tmp_path):
    data = _base()
    data["limit"] = {"min_interval_seconds": [60, 20]}
    with pytest.raises(ConfigError, match="下界"):
        load_config(_write(tmp_path, data))
    data["limit"] = {}
    data["evolve"] = {"keep_versions": 0}
    with pytest.raises(ConfigError, match="keep_versions"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", [-1, 1.5, "abc", True])
def test_invalid_qa_retention_days_is_rejected(tmp_path, value):
    # 负的天数会让清理的截止时间点落到未来，把刚写入的问答记录全部删掉；
    # 带小数的值若放行会被 int() 悄悄截断
    data = _base()
    data["storage"] = {"qa_retention_days": value}
    with pytest.raises(ConfigError, match="storage.qa_retention_days"):
        load_config(_write(tmp_path, data))


def test_account_can_be_pinned_explicitly(tmp_path):
    # 多个微信同时登录时需要显式指定智能体的账号目录名
    data = _base()
    data["bot"]["account"] = "wxid_abc123_14e2"
    assert load_config(_write(tmp_path, data)).account == "wxid_abc123_14e2"


def test_attachment_settings_have_defaults_and_can_be_overridden(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert cfg.llm_vision_model == ""  # 留空：带图片的请求也用 llm.model
    assert cfg.media_dir == "data/media"
    assert (cfg.attachment_lookback_messages, cfg.attachment_max_age_minutes, cfg.attachment_max_chars) == (3, 5, 8000)
    data = _base()
    data["llm"]["vision_model"] = " vision-x "
    data["qa"] = {"attachment_lookback_messages": 1, "attachment_max_age_minutes": 0, "attachment_max_chars": 500}
    data["storage"] = {"media_dir": "D:/wechat/media"}
    cfg = load_config(_write(tmp_path, data))
    assert cfg.llm_vision_model == "vision-x"
    assert cfg.media_dir == "D:/wechat/media"
    assert (cfg.attachment_lookback_messages, cfg.attachment_max_age_minutes, cfg.attachment_max_chars) == (1, 0, 500)


@pytest.mark.parametrize("field", [
    "attachment_lookback_messages", "attachment_max_age_minutes", "attachment_max_chars",
])
@pytest.mark.parametrize("value", [-1, 1.5, "abc", True])
def test_invalid_attachment_settings_are_rejected(tmp_path, field, value):
    # 三个附件参数都是计数或时长：负数没有意义，带小数的值若放行会被 int() 悄悄截断
    data = _base()
    data["qa"] = {field: value}
    with pytest.raises(ConfigError, match=f"qa.{field}"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["", "  "])
def test_empty_media_dir_is_rejected(tmp_path, value):
    # 下载目录留空时，库会把附件写进它自己的默认目录（用户文档目录），与配置里的 storage 路径不在一处
    data = _base()
    data["storage"] = {"media_dir": value}
    with pytest.raises(ConfigError, match="storage.media_dir"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", [0, -1, 1.5, "abc", True])
def test_max_reply_chars_must_be_a_positive_integer(tmp_path, value):
    # 回复长度的上限为 0 时每条回复都会被截成空串，负数会让切片丢掉末尾几个字而不是限制长度；
    # 带小数的值若放行会被 int() 悄悄截断。这些都在加载配置时拦下
    data = _base()
    data["qa"] = {"max_reply_chars": value}
    with pytest.raises(ConfigError, match="qa.max_reply_chars"):
        load_config(_write(tmp_path, data))


def test_max_reply_chars_defaults_to_800(tmp_path):
    assert load_config(_write(tmp_path, _base())).max_reply_chars == 800


def test_mention_followup_seconds_defaults_to_15_and_can_be_overridden(tmp_path):
    # 只 @ 没说话后等待同一人补充问题的秒数：默认 15；0 表示不等待，立即回答
    assert load_config(_write(tmp_path, _base())).mention_followup_seconds == 15
    for value, expected in ((0, 0), ("30", 30), (5, 5)):
        data = _base()
        data["qa"] = {"mention_followup_seconds": value}
        assert load_config(_write(tmp_path, data)).mention_followup_seconds == expected


@pytest.mark.parametrize("value", ["", "abc", -1, 1.5, True, [15]])
def test_invalid_mention_followup_seconds_is_rejected(tmp_path, value):
    # 负数会让截止时间落到触发之前，带小数的值若放行会被 int() 悄悄截断：在加载配置时拦下并指出字段名
    data = _base()
    data["qa"] = {"mention_followup_seconds": value}
    with pytest.raises(ConfigError, match="qa.mention_followup_seconds"):
        load_config(_write(tmp_path, data))


# ---- 新成员欢迎 ----

def test_welcome_settings_have_defaults_and_can_be_overridden(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert cfg.welcome_enabled is True
    assert cfg.welcome_cooldown_minutes == 10
    assert cfg.welcome_instruction == "简短友好，一两句话，介绍自己能帮忙做什么"
    data = _base()
    data["welcome"] = {"enabled": False, "cooldown_minutes": 0, "instruction": " 复述群规 "}
    cfg = load_config(_write(tmp_path, data))
    # 冷却时长为 0 表示不设冷却：每个群来人都欢迎（仍受限流约束）
    assert (cfg.welcome_enabled, cfg.welcome_cooldown_minutes, cfg.welcome_instruction) == (False, 0, "复述群规")


def test_empty_welcome_values_fall_back_to_defaults(tmp_path):
    # 与其他配置项一致：YAML 里留空（null）的项等同于没写，不能把 None 带进运行时
    data = _base()
    data["welcome"] = {"enabled": None, "cooldown_minutes": None, "instruction": None}
    cfg = load_config(_write(tmp_path, data))
    assert cfg.welcome_enabled is True
    assert cfg.welcome_cooldown_minutes == 10
    assert cfg.welcome_instruction == "简短友好，一两句话，介绍自己能帮忙做什么"


@pytest.mark.parametrize("value", [-1, 1.5, "abc", True])
def test_invalid_welcome_cooldown_is_rejected(tmp_path, value):
    # 冷却时长是分钟数：负数没有意义，带小数的值若放行会被 int() 悄悄截断
    data = _base()
    data["welcome"] = {"cooldown_minutes": value}
    with pytest.raises(ConfigError, match="welcome.cooldown_minutes"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["false", "true", 1, 0, "yes"])
def test_welcome_enabled_must_be_a_boolean(tmp_path, value):
    # 开关只认真正的布尔值。写成带引号的 "false" 时若按真值处理，会被当成「开启」，
    # 用户以为关掉了欢迎，机器人却照常发言
    data = _base()
    data["welcome"] = {"enabled": value}
    with pytest.raises(ConfigError, match="welcome.enabled"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["", "  ", 123, ["一两句话"]])
def test_empty_or_non_text_welcome_instruction_is_rejected(tmp_path, value):
    # 欢迎要求决定欢迎语的长度和内容；留空时模型只被告知「欢迎新成员」，可能写出长篇大论
    data = _base()
    data["welcome"] = {"instruction": value}
    with pytest.raises(ConfigError, match="welcome.instruction"):
        load_config(_write(tmp_path, data))


# ---- 主动活跃模式 ----

def test_chatter_settings_have_defaults_and_can_be_overridden(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert cfg.chatter_enabled is True
    assert cfg.chatter_interval_minutes == 5
    assert cfg.chatter_messages_per_burst == 2
    assert cfg.chatter_burst_gap_seconds == 8
    assert cfg.chatter_listen_seconds == 60
    assert cfg.chatter_max_replies_per_window == 3
    assert cfg.chatter_max_per_hour == 6
    assert cfg.chatter_instruction == "贴合群里最近聊的话题，简短自然，不要刷屏，不点名、不使用 @"
    data = _base()
    data["chatter"] = {
        "enabled": False, "interval_minutes": 10, "messages_per_burst": 3, "burst_gap_seconds": 0,
        "listen_seconds": 120, "max_replies_per_window": 1, "max_per_hour": 12, "instruction": " 多用表情包 ",
    }
    cfg = load_config(_write(tmp_path, data))
    # 发送间隔为 0 表示同一个 burst 里的消息连续发出；其余取值都在允许范围内
    assert (cfg.chatter_enabled, cfg.chatter_interval_minutes, cfg.chatter_messages_per_burst,
            cfg.chatter_burst_gap_seconds, cfg.chatter_listen_seconds, cfg.chatter_max_replies_per_window,
            cfg.chatter_max_per_hour, cfg.chatter_instruction) == (
                False, 10, 3, 0, 120, 1, 12, "多用表情包")


def test_empty_chatter_values_fall_back_to_defaults(tmp_path):
    # 与其他配置段一致：YAML 里留空（null）的项等同于没写，不能把 None 带进运行时
    data = _base()
    data["chatter"] = {key: None for key in (
        "enabled", "interval_minutes", "messages_per_burst", "burst_gap_seconds",
        "listen_seconds", "max_replies_per_window", "max_per_hour", "instruction")}
    cfg = load_config(_write(tmp_path, data))
    assert (cfg.chatter_enabled, cfg.chatter_interval_minutes, cfg.chatter_messages_per_burst,
            cfg.chatter_burst_gap_seconds, cfg.chatter_listen_seconds, cfg.chatter_max_replies_per_window,
            cfg.chatter_max_per_hour) == (True, 5, 2, 8, 60, 3, 6)
    assert cfg.chatter_instruction == "贴合群里最近聊的话题，简短自然，不要刷屏，不点名、不使用 @"


@pytest.mark.parametrize("field", [
    "interval_minutes", "messages_per_burst", "listen_seconds", "max_replies_per_window", "max_per_hour",
])
@pytest.mark.parametrize("value", [0, -1, 1.5, "abc", True])
def test_chatter_counts_and_durations_must_be_positive_integers(tmp_path, field, value):
    # 这些值是间隔、时长或条数：0 与负数都没有意义（例如间隔为 0 时每一轮轮询都会重新尝试发言），
    # 带小数的值若放行会被 int() 悄悄截断
    data = _base()
    data["chatter"] = {field: value}
    with pytest.raises(ConfigError, match=f"chatter.{field}"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", [4, 100])
def test_messages_per_burst_cannot_exceed_three(tmp_path, value):
    # 一次主动发言最多 3 条：条数再多就成了刷屏，也会更快耗尽每小时的活跃额度
    data = _base()
    data["chatter"] = {"messages_per_burst": value}
    with pytest.raises(ConfigError, match="chatter.messages_per_burst"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", [-1, 1.5, "abc", True])
def test_invalid_burst_gap_is_rejected(tmp_path, value):
    # 发送间隔是秒数：0 表示不等待，负数没有意义，带小数的值若放行会被 int() 悄悄截断
    data = _base()
    data["chatter"] = {"burst_gap_seconds": value}
    with pytest.raises(ConfigError, match="chatter.burst_gap_seconds"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["false", "true", 1, 0, "yes"])
def test_chatter_enabled_must_be_a_boolean(tmp_path, value):
    # 开关只认真正的布尔值：带引号的 "false" 若按真值处理会被当成「开启」，
    # 用户以为关掉了主动发言，机器人却照常发言
    data = _base()
    data["chatter"] = {"enabled": value}
    with pytest.raises(ConfigError, match="chatter.enabled"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["", "  ", 123, ["简短自然"]])
def test_empty_or_non_text_chatter_instruction_is_rejected(tmp_path, value):
    # 发言要求决定主动发言的内容与长度；留空时模型只被告知「参与讨论」，可能写出长篇大论或点名群成员
    data = _base()
    data["chatter"] = {"instruction": value}
    with pytest.raises(ConfigError, match="chatter.instruction"):
        load_config(_write(tmp_path, data))


# ---- 表情包 ----

STICKER_FIELDS = ("enabled", "dir", "scan_interval_minutes", "max_candidates", "max_per_reply",
                  "recognize_received", "scan_budget_seconds")
STICKER_DEFAULTS = (True, "data/stickers", 10, 60, 1, False, 20)


def test_sticker_settings_have_defaults_and_can_be_overridden(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert (cfg.stickers_enabled, cfg.stickers_dir, cfg.stickers_scan_interval_minutes,
            cfg.stickers_max_candidates, cfg.stickers_max_per_reply,
            cfg.stickers_recognize_received, cfg.stickers_scan_budget_seconds) == STICKER_DEFAULTS
    data = _base()
    data["stickers"] = {"enabled": False, "dir": "data/我的表情", "scan_interval_minutes": 30,
                        "max_candidates": 20, "max_per_reply": 2, "recognize_received": True,
                        "scan_budget_seconds": 5}
    cfg = load_config(_write(tmp_path, data))
    assert (cfg.stickers_enabled, cfg.stickers_dir, cfg.stickers_scan_interval_minutes,
            cfg.stickers_max_candidates, cfg.stickers_max_per_reply,
            cfg.stickers_recognize_received, cfg.stickers_scan_budget_seconds) == (
                False, "data/我的表情", 30, 20, 2, True, 5)


def test_empty_sticker_values_fall_back_to_defaults(tmp_path):
    # 与其他配置段一致：YAML 里留空（null）的项等同于没写，不能把 None 带进运行时
    data = _base()
    data["stickers"] = {field: None for field in STICKER_FIELDS}
    cfg = load_config(_write(tmp_path, data))
    assert (cfg.stickers_enabled, cfg.stickers_dir, cfg.stickers_scan_interval_minutes,
            cfg.stickers_max_candidates, cfg.stickers_max_per_reply,
            cfg.stickers_recognize_received, cfg.stickers_scan_budget_seconds) == STICKER_DEFAULTS


@pytest.mark.parametrize("field", ["scan_interval_minutes", "max_candidates", "max_per_reply",
                                   "scan_budget_seconds"])
@pytest.mark.parametrize("value", [0, -1, 1.5, "abc", True])
def test_sticker_counts_and_intervals_must_be_positive_integers(tmp_path, field, value):
    # 扫描间隔为 0 时每一轮轮询都会重新扫描目录；扫描预算为 0 时永远建立不了索引；
    # 条数为 0 时表情包永远发不出去；带小数的值会被 int() 悄悄截断
    data = _base()
    data["stickers"] = {field: value}
    with pytest.raises(ConfigError, match=f"stickers.{field}"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("field", ["enabled", "recognize_received"])
@pytest.mark.parametrize("value", ["false", "true", 1, 0, "yes"])
def test_sticker_switches_must_be_booleans(tmp_path, field, value):
    # 开关只认真正的布尔值：带引号的 "false" 若按真值处理会被当成「开启」，
    # 用户以为关闭了识别收到的表情包，程序却照样去操作微信窗口截图
    data = _base()
    data["stickers"] = {field: value}
    with pytest.raises(ConfigError, match=f"stickers.{field}"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("value", ["", "  ", 123, ["data/stickers"]])
def test_empty_or_non_text_sticker_dir_is_rejected(tmp_path, value):
    # 表情包目录留空或不是字符串时，扫描会落到当前目录（或直接出错），启动时就要拦下
    data = _base()
    data["stickers"] = {"dir": value}
    with pytest.raises(ConfigError, match="stickers.dir"):
        load_config(_write(tmp_path, data))


def test_group_reply_mode_defaults_to_window_and_accepts_all(tmp_path):
    # 默认 window 保持原有行为；all 是显式开启的另一种模式；空值回落到默认
    assert load_config(_write(tmp_path, _base())).group_reply_mode == "window"
    data = _base()
    data["group_reply_mode"] = "all"
    assert load_config(_write(tmp_path, data)).group_reply_mode == "all"
    data["group_reply_mode"] = None
    assert load_config(_write(tmp_path, data)).group_reply_mode == "window"


@pytest.mark.parametrize("value", ["", "ALL", "mention", "every", 1, True])
def test_invalid_group_reply_mode_is_rejected(tmp_path, value):
    data = _base()
    data["group_reply_mode"] = value
    with pytest.raises(ConfigError, match="group_reply_mode"):
        load_config(_write(tmp_path, data))
