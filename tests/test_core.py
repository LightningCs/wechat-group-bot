from tests.helpers import msg, write_config
from wechat_group_bot.config import KeywordRule
from wechat_group_bot.core.dispatcher import Route, route
from wechat_group_bot.core.keyword import in_cooldown, match_rule
from wechat_group_bot.core.trigger import extract_question, is_stale

RULES = [
    {"id": "r1", "match": {"type": "contains", "pattern": "加班"}, "groups": ["2@chatroom"],
     "reply": {"type": "text", "text": "A"}},
    {"id": "r2", "match": {"type": "regex", "pattern": "紧急|故障"}, "groups": ["all"],
     "reply": {"type": "text", "text": "B"}},
]


def test_extract_question_by_mention_and_prefix():
    assert extract_question(msg("@小助手 你是谁"), "小助手", ()) == "你是谁"
    assert extract_question(msg("问 今天几号"), "小助手", ("问 ",)) == "今天几号"
    # 只 @ 昵称、没有其余内容时返回空字符串（被 @ 了但没说话），与没有触发（None）区分开
    assert extract_question(msg("@小助手"), "小助手", ()) == ""
    assert extract_question(msg("@小助手，"), "小助手", ()) == ""
    # 只有前缀、没有问题文本仍然视为没有触发：等待补充的规则只针对 @
    assert extract_question(msg("问 "), "小助手", ("问 ",)) is None
    assert extract_question(msg("@小助手\u2005你好"), "小助手", ()) == "你好"


def test_extract_question_ignores_self_and_system():
    assert extract_question(msg("@小助手 你好", is_self=True), "小助手", ()) is None
    assert extract_question(msg("@小助手 你好", is_system=True), "小助手", ()) is None
    assert extract_question(msg("随便聊聊"), "小助手", ()) is None


def test_extract_question_mention_needs_separator_after_nickname():
    # 昵称只是另一个更长昵称的开头时不能触发：否则群里 @ 别人的消息会被当成对本智能体的提问
    assert extract_question(msg("@小助手2 在吗"), "小助手", ()) is None
    assert extract_question(msg("大家好 @小助手2 在吗"), "小助手", ()) is None
    assert extract_question(msg("@小助手在吗"), "小助手", ()) is None
    # 昵称之后是结尾或常见分隔符（空格、微信的 U+2005、不换行空格、冒号、逗号）才算完整的 @
    assert extract_question(msg("@小助手 在吗"), "小助手", ()) == "在吗"
    assert extract_question(msg("@小助手\u2005在吗"), "小助手", ()) == "在吗"
    assert extract_question(msg("@小助手\u00a0在吗"), "小助手", ()) == "在吗"
    assert extract_question(msg("@小助手：在吗"), "小助手", ()) == "在吗"
    assert extract_question(msg("@小助手，在吗"), "小助手", ()) == "在吗"
    assert extract_question(msg("@小助手"), "小助手", ()) == ""
    # 反过来，长昵称的消息不会被短昵称截断；昵称里的正则特殊字符按字面匹配
    assert extract_question(msg("@小助手2 在吗"), "小助手2", ()) == "在吗"
    assert extract_question(msg("@小+助手 在吗"), "小+助手", ()) == "在吗"


def test_is_stale():
    assert not is_stale(msg("x", msg_time=950), now=1000, max_age_minutes=10)
    assert is_stale(msg("x", msg_time=300), now=1000, max_age_minutes=10)


def test_match_rule_first_hit_and_group_scope(tmp_path):
    cfg = write_config(tmp_path, keywords=RULES)
    assert match_rule(msg("今晚加班吗"), cfg.keywords, "1@chatroom") is None
    assert match_rule(msg("服务器故障"), cfg.keywords, "1@chatroom").id == "r2"
    assert match_rule(msg("加班 服务器故障"), cfg.keywords, "1@chatroom").id == "r2"
    assert match_rule(msg("加班", group="2@chatroom"), cfg.keywords, "2@chatroom").id == "r1"
    assert match_rule(msg("服务器故障", is_self=True), cfg.keywords, "1@chatroom") is None


def test_route(tmp_path):
    cfg = write_config(tmp_path, keywords=RULES)
    assert route(msg("@小助手 你好"), cfg).kind == "qa"
    assert route(msg("@小助手 你好"), cfg).question == "你好"
    # 只 @ 没说话也是问答路由（问题文本为空），由主循环决定是等待补充还是立即按提示语回答；
    # 不能因为问题为空把它重新归为普通消息
    assert route(msg("@小助手"), cfg) == Route("qa", question="")
    assert route(msg("服务器故障"), cfg).kind == "keyword"
    assert route(msg("服务器故障"), cfg).rule.id == "r2"
    assert route(msg("吃了吗"), cfg).kind == "sample"
    assert route(msg("吃了吗", is_self=True), cfg).kind == "ignore"


def test_route_media_messages(tmp_path):
    # 图片与文件不是提问，也不参与关键词匹配：它们只作为问答上下文
    cfg = write_config(tmp_path, keywords=RULES)
    image = route(msg("", msg_type="图片"), cfg)
    assert (image.kind, image.question, image.rule) == ("media", "", None)
    # 文件名里恰好带有关键词也不触发关键词回复：文件名不是群友的发言
    assert route(msg("服务器故障.log", msg_type="文件"), cfg).kind == "media"
    # 自己发的图片仍然忽略
    assert route(msg("", msg_type="图片", is_self=True), cfg).kind == "ignore"
    # 表情包与图片一样只作为问答上下文：不是提问，不参与关键词匹配，也不写群聊样本
    assert route(msg("", msg_type="动画表情"), cfg).kind == "media"


def test_in_cooldown_counts_replied_hits_per_group(db):
    rule = KeywordRule(id="r1", match_type="contains", pattern="x", groups=("all",),
                       reply_type="text", reply_text="A", cooldown_minutes=10)
    hit = db.add_keyword_hit("1@chatroom", "r1", sort_seq=5, now=100)
    assert not in_cooldown(db, "1@chatroom", rule, now=200)
    db.mark_keyword_replied(hit, now=120)
    assert in_cooldown(db, "1@chatroom", rule, now=700)
    assert not in_cooldown(db, "1@chatroom", rule, now=721)
    assert not in_cooldown(db, "2@chatroom", rule, now=200)


JOIN_NOTICE = '"甲"邀请"乙"加入了群聊'


def test_route_welcome_for_join_notices(tmp_path):
    # 被邀请加入的入群通知是系统消息，正文里带有「加入了群聊」；
    # 微信也可能把这句文案包在 XML 里，所以按「包含」判断，不要求整条消息就是这句话
    cfg = write_config(tmp_path, keywords=RULES)
    assert route(msg(JOIN_NOTICE, is_system=True), cfg) == Route("welcome")
    assert route(msg(f"<sysmsg><template>{JOIN_NOTICE}</template></sysmsg>", is_system=True), cfg) == Route("welcome")
    # 其他系统消息（如撤回、拍一拍）照常忽略
    assert route(msg("甲撤回了一条消息", is_system=True), cfg).kind == "ignore"
    # 自己发的消息里出现这几个字不算入群通知
    assert route(msg(JOIN_NOTICE, is_self=True), cfg).kind == "ignore"
    # 群友在普通消息里引用这句话（如转发通知原文）也不是入群通知
    assert route(msg(JOIN_NOTICE), cfg).kind == "sample"


def test_route_welcome_for_qr_code_join_notices(tmp_path):
    # 扫描群二维码加入的通知文案是「加入群聊」，比被邀请加入的「加入了群聊」少一个「了」：两种文案都是入群通知
    cfg = write_config(tmp_path, keywords=RULES)
    for text in ('"乙"通过扫描你分享的二维码加入群聊', '"乙"通过扫描"甲"分享的二维码加入群聊'):
        assert route(msg(text, is_system=True), cfg) == Route("welcome")
    # 退群与被移出群的通知同样带有「群聊」二字，但不是入群通知，照常忽略
    for text in ('"乙"退出了群聊', '"乙"被移出了群聊', '"甲"将"乙"移出了群聊'):
        assert route(msg(text, is_system=True), cfg).kind == "ignore"
