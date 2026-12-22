import logging
from datetime import datetime
from types import SimpleNamespace

import pytest

from tests.helpers import TEST_NOW, FakeLLM, OrderedAdapter, index_stickers, msg, png_bytes, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.chatter import (
    CONVERSATION_ANSWERED, CONVERSATION_LLM_FAILED, CONVERSATION_SEND_FAILED, CONVERSATION_SKIPPED_QUIET,
    CONVERSATION_SKIPPED_RATE_LIMIT, FAILED, SENT, SKIPPED_QUIET, SKIPPED_RATE_LIMIT, ChatterService,
    parse_burst)
from wechat_group_bot.agent.qa import STICKER_ONLY_ANSWER
from wechat_group_bot.agent.stickers import StickerLibrary

GROUP = "1@chatroom"
# 模型按「一行一条」输出，可能夹杂空行和首尾空白
BURST_REPLY = "第一句\n\n  第二句  \n第三句"


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


def _scene(*texts, group=GROUP, now=TEST_NOW):
    """这个群最近一段时间的群聊样本，与 chat_sample 表的行一致（发言人只有编号，没有昵称）。"""
    return [{"group_id": group, "sender_alias": f"成员{i}", "text": text, "msg_time": now - 60}
            for i, text in enumerate(texts, start=1)]


def _make_env(tmp_path, db, adapter=None, llm=None, sleep=lambda s: None, reply_limiter=None, **overrides):
    """按给定配置组装活跃服务：时钟由测试推进，默认的接入层与模型都是假实现。"""
    cfg = write_config(tmp_path, **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM(BURST_REPLY)
    service = ChatterService(db, adapter, llm, cfg, clock=lambda: clock[0], sleep=sleep,
                             reply_limiter=reply_limiter)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service, db=db)


def _statuses(db):
    return [row[0] for row in db._conn.execute("SELECT status FROM qa_log ORDER BY id")]


def _qa_rows(db):
    return [tuple(row) for row in db._conn.execute(
        "SELECT asker_name, question, answer, style_version, status FROM qa_log ORDER BY id")]


def test_parse_burst_keeps_non_empty_lines_in_order_and_truncates():
    # 模型输出按行拆成要发送的消息：去掉每行的首尾空白、丢弃空行，条数超过上限时只取前面的
    assert parse_burst(BURST_REPLY, 5) == ["第一句", "第二句", "第三句"]
    assert parse_burst(BURST_REPLY, 2) == ["第一句", "第二句"]
    assert parse_burst("  \n\n", 2) == []


def test_parse_burst_strips_list_markers_and_wrapping_quotes():
    # 模型常按「1. …」「- …」的列表形式输出，有时还把整句包在引号里：序号、项目符号和引号都不是要发到群里的内容
    reply = "1. 第一句\n2) 第二句\n（3）第三句\n- 第四句\n* 第五句\n• 第六句\n「第七句」\n“第八句”"
    assert parse_burst(reply, 10) == ["第一句", "第二句", "第三句", "第四句", "第五句", "第六句", "第七句", "第八句"]


def test_parse_burst_keeps_numbers_that_are_not_list_markers():
    # 「1.5 亿」是小数、「-5 度」是负数、「*号」是按键名：都不是列表标记，不能被当成序号剥掉
    assert parse_burst("1.5亿人\n-5度\n*号键\n2024. 年份", 5) == ["1.5亿人", "-5度", "*号键", "2024. 年份"]


def test_parse_burst_drops_preambles_unless_they_are_the_only_line():
    # 「好的，以下是…」这类开场白只起引出作用，本身不是要发的消息；后面的内容才是
    assert parse_burst("好的，以下是两条消息：\n第一句\n第二句", 5) == ["第一句", "第二句"]
    assert parse_burst("以下是几条建议：\n第一句", 5) == ["第一句"]
    # 开场白与内容写在同一行时整行都保留（去掉会丢掉内容）
    assert parse_burst("以下是今天的天气：晴", 5) == ["以下是今天的天气：晴"]
    # 整段回复只有一句开场白时照常发出：宁可发一句开场白，也不发空消息
    assert parse_burst("好的，以下是我想说的：", 5) == ["好的，以下是我想说的："]


def test_parse_burst_never_emits_empty_lines_or_mentions():
    # 只有序号、符号或 @ 的行没有内容，不发；模型在开头 @ 了人的，去掉 @ 之后发送
    assert parse_burst("1.\n2) \n-\n• \n", 5) == []
    # 序号、引号与 @ 可以叠加在同一行：三者都去掉之后才发送
    assert parse_burst("1. @甲 第一句\n@乙\n「@丙 第二句」\n第三句", 5) == ["第一句", "第二句", "第三句"]
    assert parse_burst("@乙", 5) == []


def test_burst_is_generated_from_the_scene_and_sent_line_by_line(tmp_path, db):
    env = _make_env(tmp_path, db)
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("中午吃什么", "楼下那家面馆")) is True
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句")]
    system_prompt, messages = env.llm.calls[0]
    # 与问答同一套人设、风格档案和回答规则（包括「不要使用 @、不要点名」）
    assert "你是小助手" in system_prompt and "默认风格" in system_prompt
    assert "不要使用 @" in system_prompt
    content = messages[0]["content"]
    # 场景是这段时间的群聊样本：只带群成员的编号，不带昵称
    assert "成员1: 中午吃什么" in content and "成员2: 楼下那家面馆" in content
    assert "2 条" in content
    assert "要求：贴合群里最近聊的话题，简短自然，不要刷屏，不点名、不使用 @" in content
    # 每条发出的消息各记一行，都没有提问者；这些记录不是已回答的问答
    assert _qa_rows(db) == [("", "主动活跃", "第一句", 0, SENT), ("", "主动活跃", "第二句", 0, SENT)]


def test_burst_uses_configured_instruction(tmp_path, db):
    env = _make_env(tmp_path, db, chatter={"instruction": "多发表情包"})
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    content = env.llm.calls[0][1][0]["content"]
    assert "要求：多发表情包" in content
    assert "不要刷屏" not in content


def test_burst_prompt_has_no_rule_about_marked_questions(tmp_path, db):
    # 主动发言的请求里只有群聊场景，没有带「本次提问」标记的消息：系统提示词若仍要求
    # 「只回答标记为本次提问的那一条」，模型会去找一个并不存在的标记。不点名、不使用 @ 的规则照常保留
    env = _make_env(tmp_path, db)
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    system_prompt = env.llm.calls[0][0]
    assert "本次提问" not in system_prompt
    assert "不要使用 @" in system_prompt and "提到群友" in system_prompt


def test_converse_prompt_keeps_the_rule_for_marked_messages(tmp_path, db):
    # 对话窗口内的回复会把要回复的那条消息标为「本次提问」（上下文里还有别人的发言），
    # 「只回答带标记的那一条」在这里仍然适用，规则保留
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.service.converse(msg("在吗", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5)
    system_prompt = env.llm.calls[1][0]
    assert "只回答标记为「本次提问」" in system_prompt
    assert "不要使用 @" in system_prompt


def test_burst_follows_active_style_profile(tmp_path, db):
    # 主动发言按当前生效的风格档案生成：回退风格版本后，说话风格随之改变
    version = db.save_style('{"tone":"轻松幽默"}', "第一次进化", now=1)
    db.set_style_version(version)
    env = _make_env(tmp_path, db)
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert "轻松幽默" in env.llm.calls[0][0]
    assert _qa_rows(db)[0][3] == version


def test_burst_waits_the_configured_gap_between_messages(tmp_path, db):
    sent_at = []
    env = None

    def sleep(seconds):
        # 发送前的等待让时钟前进：由此可以检查相邻两条消息实际隔了多久
        env.clock[0] += seconds

    adapter = FakeAdapter()
    send_text = adapter.send_text

    def recording_send(group_id, text):
        sent_at.append(env.clock[0])
        return send_text(group_id, text)

    adapter.send_text = recording_send
    env = _make_env(tmp_path, db, adapter=adapter, sleep=sleep, chatter={"burst_gap_seconds": 5})
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句")]
    assert sent_at == [TEST_NOW + 5, TEST_NOW + 10]
    # 对话窗口从最后一条消息发出后开始计时
    assert env.service.in_window(GROUP, TEST_NOW + 10 + 59) is True
    assert env.service.in_window(GROUP, TEST_NOW + 10 + 60) is False
    assert env.service.window_replies_used(GROUP) == 0


def test_no_second_burst_before_the_interval(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, BURST_REPLY, BURST_REPLY))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊")) is True
    # 距上次发言不足 interval_minutes：不调用模型，也不发送
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60 - 1, _scene("还在聊")) is False
    assert len(env.llm.calls) == 1 and len(env.adapter.sent) == 2
    # 间隔按群计算：另一个群第一次发言不受影响
    assert env.service.maybe_start("2@chatroom", TEST_NOW + 1, _scene("你好", group="2@chatroom")) is True
    # 满 interval_minutes 后，这个群有新消息才再次发言
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60, _scene("还在聊")) is True
    assert len(env.adapter.sent) == 6
    assert _statuses(db) == [SENT] * 6


def test_no_burst_without_new_samples(tmp_path, db):
    # 没有新消息的群不发言。这类「不到发言条件」的检查每一轮轮询都会发生，
    # 所以不写问答记录：否则一个冷清的群每天会在 qa_log 里堆下上万行无用的跳过记录
    env = _make_env(tmp_path, db)
    assert env.service.maybe_start(GROUP, TEST_NOW, []) is False
    assert env.llm.calls == [] and env.adapter.sent == []
    assert _statuses(db) == []
    # 到期的检查没有可发言的场景时，下一个周期从这次检查起算：冷清的群来了第一条消息，
    # 智能体不会在下一轮轮询里立刻插话，而是等到下一次到点检查
    assert env.service.maybe_start(GROUP, TEST_NOW + 1, _scene("有人吗")) is False
    assert env.llm.calls == [] and env.adapter.sent == []
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60, _scene("有人吗")) is True
    assert len(env.adapter.sent) == 2


def test_due_reports_whether_the_chatter_interval_has_elapsed(tmp_path, db):
    # 主循环每一轮轮询都会调用它：先判断是否到了发言时间，再去查群聊样本
    env = _make_env(tmp_path, db, chatter={"interval_minutes": 5})
    assert env.service.due(GROUP, TEST_NOW) is True
    env.service.maybe_start(GROUP, TEST_NOW, [])
    # 没有样本的检查同样重新起算一个周期：下一段间隔走完之前不再检查
    assert env.service.due(GROUP, TEST_NOW + 5 * 60 - 1) is False
    assert env.service.due(GROUP, TEST_NOW + 5 * 60) is True
    env.service.maybe_start(GROUP, TEST_NOW + 5 * 60, _scene("聊点啥"))
    assert env.service.due(GROUP, TEST_NOW + 10 * 60 - 1) is False
    assert env.service.due(GROUP, TEST_NOW + 10 * 60) is True
    # 间隔按群计算：另一个群不受影响
    assert env.service.due("2@chatroom", TEST_NOW) is True
    # 免打扰时段内不主动发言，也就不做这项检查
    assert env.service.due(GROUP, _local_ts(23, 30)) is False


def test_no_burst_during_quiet_hours(tmp_path, db):
    env = _make_env(tmp_path, db)
    env.clock[0] = _local_ts(23, 30)
    assert env.service.maybe_start(GROUP, env.clock[0], _scene("夜猫子")) is False
    assert env.llm.calls == [] and env.adapter.sent == [] and _statuses(db) == []
    # 免打扰时段内没有发言，也就不会留下对话窗口
    assert env.service.in_window(GROUP, env.clock[0]) is False


def test_burst_stops_when_quiet_hours_begin_before_sending(tmp_path, db):
    # 调用模型和发送前的等待都可能耗时：等到发送时如果已进入免打扰时段，这一条不发，也不算发送故障
    def advance(seconds):
        env.clock[0] += seconds

    env = _make_env(tmp_path, db, sleep=advance, chatter={"burst_gap_seconds": 60})
    env.clock[0] = _local_ts(22, 59, 30)
    assert env.service.maybe_start(GROUP, env.clock[0], _scene("晚安")) is False
    assert env.adapter.sent == []
    assert _statuses(db) == [SKIPPED_QUIET]
    assert env.service.in_window(GROUP, _local_ts(23, 0, 0)) is False


def test_burst_stops_when_the_hourly_cap_is_exhausted(tmp_path, db):
    # limit.per_group_hourly 设为 1 而活跃额度为 2：主动发言只受 chatter.max_per_hour 约束，不占用问答的额度
    env = _make_env(tmp_path, db, chatter={"max_per_hour": 2, "messages_per_burst": 3},
                    limit={"min_interval_seconds": [0, 0], "per_group_hourly": 1})
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句")]
    assert _statuses(db) == [SENT, SENT, SKIPPED_RATE_LIMIT]
    # 额度已用尽时不再调用模型：间隔到了也不生成，只留下一条「额度用尽」的记录
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60, _scene("接着聊")) is False
    assert len(env.llm.calls) == 1 and len(env.adapter.sent) == 2
    assert _statuses(db)[-1] == SKIPPED_RATE_LIMIT
    # 额度用尽的这一次尝试同样计入间隔：否则之后的每一轮轮询都会重复留下同一条跳过记录
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60 + 1, _scene("接着聊")) is False
    assert len(_statuses(db)) == 4


def test_converse_replies_without_mention_and_counts_the_reply(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "窗口回复", "窗口回复"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊"))
    message = msg("那家店几点关门", seq=7)
    assert env.service.converse(message, [msg("在聊", seq=6)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句"), (GROUP, "窗口回复")]
    # 提示词的组装与问答相同：人设、风格档案、群聊上下文，以及标出来的要回复的那条消息
    system_prompt, messages = env.llm.calls[1]
    assert "你是小助手" in system_prompt
    assert messages == [{"role": "user", "content": "甲: 在聊"},
                        {"role": "user", "content": "【本次提问】那家店几点关门"}]
    assert _qa_rows(db)[-1] == ("甲", "那家店几点关门", "窗口回复", 0, CONVERSATION_ANSWERED)
    assert env.service.window_replies_used(GROUP) == 1
    assert env.service.converse(msg("谢谢", seq=8), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert env.service.window_replies_used(GROUP) == 2


def test_converse_reads_a_nearby_sticker_screenshot(tmp_path, db):
    # 对话窗口内的消息也能看到紧挨着的表情包：与问答一样，截图随问题交给模型
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "窗口回复"), stickers={"recognize_received": True})
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊")) is True
    sticker_path = tmp_path / "sticker_1.png"
    sticker_path.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(sticker_path)
    sticker = msg("", seq=6, msg_type="动画表情")
    assert env.service.converse(msg("你是乐子吗", seq=7), [sticker], TEST_NOW + 5) == CONVERSATION_ANSWERED
    content = env.llm.calls[1][1][-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "【本次提问】你是乐子吗"}
    assert content[1]["text"].startswith("提问之前")
    assert content[2]["type"] == "image_url"
    assert env.adapter.sent[-1] == (GROUP, "窗口回复")


def test_each_consecutive_reply_extends_the_conversation_window(tmp_path, db):
    # 对话窗口随每一条回复续期：回复完之后再等满 listen_seconds 秒才结束，不再按窗口打开的时刻计时
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复一"))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊")) is True
    assert env.service.in_window(GROUP, TEST_NOW + 60) is False
    env.clock[0] = TEST_NOW + 50
    assert env.service.converse(msg("还在吗", seq=2), [], env.clock[0]) == CONVERSATION_ANSWERED
    # 从这条回复（TEST_NOW+50）起再续 60 秒：直到 TEST_NOW+110 才结束
    assert env.service.in_window(GROUP, TEST_NOW + 109) is True
    assert env.service.in_window(GROUP, TEST_NOW + 110) is False
    # 没有发出去的回复不续期
    env.clock[0] = TEST_NOW + 80
    env.llm.error = RuntimeError("模型不可用")
    assert env.service.converse(msg("嗯？", seq=3), [], env.clock[0]) == CONVERSATION_LLM_FAILED
    assert env.service.in_window(GROUP, TEST_NOW + 110) is False


def test_converse_reads_the_sticker_it_quotes(tmp_path, db):
    # 引用一条表情包问「你看得到吗」：问题本身就指向那条表情包，即使上下文里没有它也要截图
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "看得到"), stickers={"recognize_received": True})
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊")) is True
    sticker_path = tmp_path / "sticker_1.png"
    sticker_path.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(sticker_path)
    quote = msg("你看得到奶龙表情包吗", seq=7, msg_type="文本", quoted_type="47")
    assert env.service.converse(quote, [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    content = env.llm.calls[1][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】你看得到奶龙表情包吗"}
    assert content[2]["type"] == "image_url"


def test_burst_messages_never_start_with_a_mention(tmp_path, db):
    # 主动发言不点名：模型若在开头 @ 了人（或按列表编号输出），发出去之前去掉
    env = _make_env(tmp_path, db, llm=FakeLLM("1. @甲 第一句\n@乙 第二句"))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句")]


def test_converse_never_mentions_anyone_even_when_mention_asker_is_enabled(tmp_path, db):
    # 对话窗口内的回复不需要 @：即使打开了 qa.mention_asker（它只用于问答），或模型自己在开头 @ 了人，
    # 发出去的回复也不以 @ 开头；去掉之后没有内容的回复不发送，记为生成失败
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "@甲 回复", "回复", "@乙"),
                    qa={"mention_asker": True})
    env.service.maybe_start(GROUP, TEST_NOW, _scene("在聊"))
    assert env.service.converse(msg("在吗", seq=7), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("谢谢", seq=8), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert env.adapter.sent[-2:] == [(GROUP, "回复"), (GROUP, "回复")]
    assert _qa_rows(db)[-1][:3] == ("甲", "谢谢", "回复")
    assert env.service.converse(msg("还在吗", seq=9), [], TEST_NOW + 7) == CONVERSATION_LLM_FAILED
    assert env.adapter.sent[-1] == (GROUP, "回复")
    assert env.service.window_replies_used(GROUP) == 2


def test_window_replies_count_against_the_qa_hourly_cap_not_the_chatter_cap(tmp_path, db):
    # 窗口内回复计入问答的每小时额度（limit.per_group_hourly），不再与主动发言共用 chatter.max_per_hour：
    # 活跃额度用尽（max_per_hour=2，已发 2 条）不影响窗口内回复；问答额度用尽后窗口内回复记为限流跳过，也不调用模型
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复一", "回复二"),
                    chatter={"max_per_hour": 2},
                    limit={"min_interval_seconds": [0, 0], "per_group_hourly": 1})
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))  # 发出 2 条，活跃额度用尽
    assert env.service.converse(msg("一", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("二", seq=3), [], TEST_NOW + 6) == CONVERSATION_SKIPPED_RATE_LIMIT
    assert len(env.llm.calls) == 2 and len(env.adapter.sent) == 3
    # 没有发出去的回复不占对话窗口的回复条数
    assert env.service.window_replies_used(GROUP) == 1


def test_window_replies_are_not_bound_by_the_qa_per_minute_cap(tmp_path, db):
    # 窗口内回复不受问答的每分钟上限约束：每分钟 1 条的问答节奏会把窗口里的连续回复全部挡住
    # （回答之后一分钟内就进不了下一条），窗口内的条数由 max_replies_per_window 限制
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复一", "回复二", "回复三"),
                    limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 1,
                           "per_group_hourly": 5})
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    assert env.service.converse(msg("一", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("二", seq=3), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("三", seq=4), [], TEST_NOW + 7) == CONVERSATION_ANSWERED
    assert env.service.window_replies_used(GROUP) == 3
    # 窗口内回复计入的是问答限流器：随后一分钟内的问答提问照常受每分钟上限约束（窗口内回复已占用了这 1 条）
    assert env.service._reply_limiter.check(GROUP, TEST_NOW + 8) == (False, "per_minute")


def test_window_reply_waits_the_burst_gap_not_the_qa_send_interval(tmp_path, db):
    # 窗口内回复与问答共用限流器，但发送前的等待仍取 chatter.burst_gap_seconds：
    # 问答的随机发送间隔（默认 20–60 秒）会让跟进回复拖到对话窗口结束之后才发出
    waited = []
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复"), sleep=waited.append,
                    chatter={"burst_gap_seconds": 8}, limit={"min_interval_seconds": [20, 60]})
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    waited.clear()
    assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert waited == [8]


def test_converse_failure_statuses(tmp_path, db, caplog):
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复", "回复"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.llm.error = RuntimeError("网关不可用")
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.chatter"):
        assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_LLM_FAILED
    assert "[chatter] conversation_llm_failed group_id=1@chatroom sort_seq=2" in caplog.text
    assert "网关不可用" in caplog.text
    env.llm.error = None
    # 发送失败（接入层返回失败或抛出异常）不能让异常冒到主循环：记为失败
    env.adapter.send_should_fail = True
    assert env.service.converse(msg("在吗", seq=3), [], TEST_NOW + 6) == CONVERSATION_SEND_FAILED

    def raise_window_error(group_id, text):
        raise RuntimeError("窗口未找到")

    env.adapter.send_text = raise_window_error
    assert env.service.converse(msg("在吗", seq=4), [], TEST_NOW + 7) == CONVERSATION_SEND_FAILED
    assert env.service.window_replies_used(GROUP) == 0
    assert _statuses(db)[2:] == [CONVERSATION_LLM_FAILED, CONVERSATION_SEND_FAILED, CONVERSATION_SEND_FAILED]


def test_converse_is_skipped_when_quiet_hours_begin_before_sending(tmp_path, db):
    def advance(seconds):
        env.clock[0] += seconds

    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复"), sleep=advance,
                    chatter={"burst_gap_seconds": 60, "listen_seconds": 600})
    env.clock[0] = _local_ts(22, 57)
    assert env.service.maybe_start(GROUP, env.clock[0], _scene("聊点啥")) is True
    env.clock[0] = _local_ts(22, 59, 30)
    assert env.service.converse(msg("晚安", seq=2), [], env.clock[0]) == CONVERSATION_SKIPPED_QUIET
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "第二句")]
    assert env.service.window_replies_used(GROUP) == 0


def test_open_window_opens_a_window_and_never_shortens_an_existing_one(tmp_path, db):
    # 问答回复、关键词回复发出之后也会打开对话窗口：从 now 起持续 listen_seconds，窗口内的回复条数从 0 计
    env = _make_env(tmp_path, db)
    env.db.set_setting(f"chatter_window_replies_{GROUP}", "2")
    env.service.open_window(GROUP, TEST_NOW)
    assert env.service.in_window(GROUP, TEST_NOW + 59) is True
    assert env.service.in_window(GROUP, TEST_NOW + 60) is False
    assert env.service.window_replies_used(GROUP) == 0
    # 这个群已有的窗口截止得更晚：只延长、不缩短；回复条数照常从 0 计
    env.db.set_setting(f"chatter_window_end_{GROUP}", str(TEST_NOW + 300))
    env.db.set_setting(f"chatter_window_replies_{GROUP}", "1")
    env.service.open_window(GROUP, TEST_NOW + 10)
    assert env.service.in_window(GROUP, TEST_NOW + 299) is True
    assert env.service.in_window(GROUP, TEST_NOW + 300) is False
    assert env.service.window_replies_used(GROUP) == 0
    # 免打扰时段内不开窗口：这段时间本来就不会回复窗口内的消息，留下窗口只会多出一串「因免打扰跳过」的记录
    env.service.open_window(GROUP, _local_ts(23, 30))
    assert env.db.get_setting(f"chatter_window_end_{GROUP}") == str(TEST_NOW + 300)


def test_chatter_can_be_turned_off(tmp_path, db):
    env = _make_env(tmp_path, db, chatter={"enabled": False})
    assert env.service.due(GROUP, TEST_NOW) is False
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is False
    assert env.llm.calls == [] and env.adapter.sent == [] and _statuses(db) == []
    # 关闭后即使留有还没结束的对话窗口，也不再回复
    env.db.set_setting(f"chatter_window_end_{GROUP}", str(TEST_NOW + 60))
    assert env.service.in_window(GROUP, TEST_NOW) is False


def test_failed_burst_is_recorded_and_not_retried_before_the_interval(tmp_path, db, caplog):
    env = _make_env(tmp_path, db)
    env.llm.error = RuntimeError("网关不可用")
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.chatter"):
        assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is False
    assert "[chatter] llm_failed group_id=1@chatroom" in caplog.text and "网关不可用" in caplog.text
    env.llm.error = None
    env.llm.replies = ["  \n\n "]  # 模型没有给出任何可以发送的内容
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60, _scene("聊点啥")) is False
    assert env.service.in_window(GROUP, TEST_NOW + 5 * 60) is False
    assert _statuses(db) == [FAILED, FAILED]
    # 失败的尝试同样计入间隔：之后的每一轮轮询不会反复调用模型
    assert env.service.maybe_start(GROUP, TEST_NOW + 5 * 60 + 1, _scene("聊点啥")) is False
    assert len(env.llm.calls) == 2
    assert len(_statuses(db)) == 2


def test_failed_send_stops_the_burst_and_keeps_no_window_without_a_sent_message(tmp_path, db, caplog):
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, BURST_REPLY))
    env.adapter.send_should_fail = True
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.chatter"):
        assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is False
    assert "[chatter] group_id=1@chatroom status=chatter_failed" in caplog.text
    assert env.service.in_window(GROUP, TEST_NOW) is False
    # 第一条发出去、第二条失败：发送到此为止，但对话窗口照常打开（群里已经出现了主动消息）
    env.adapter.send_should_fail = False
    env.adapter.fail_after_sends = 1
    env.clock[0] = TEST_NOW + 5 * 60
    assert env.service.maybe_start(GROUP, env.clock[0], _scene("聊点啥")) is True
    assert env.adapter.sent[-2:] == [(GROUP, "第一句"), (GROUP, "第二句")]
    assert _statuses(db) == [FAILED, SENT, FAILED]
    assert env.service.in_window(GROUP, env.clock[0]) is True


def test_chatter_records_are_not_evolution_samples(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, "回复"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5)
    # 活跃消息与窗口内回复不进入风格进化的问答样本：进化的依据只有「已回答」的问答和群聊样本
    assert env.db.recent_qa(10) == []
    assert env.db.count_answered_qa_since(0) == 0
    # 窗口内回复计入问答的每小时额度：重启恢复问答限流时会从这些发送记录里把它算回来
    assert env.db.recent_send_times(0) == [(GROUP, TEST_NOW)]


def test_restore_rebuilds_the_hourly_cap_from_sent_records(tmp_path, db):
    # 活跃限流的计数只存在内存里：重启后若不从发送记录恢复，每重启一次就凭空多出一轮活跃额度。
    # 只有主动发言（chatter_sent）占活跃额度：窗口内回复计入的是问答额度，不算在 chatter.max_per_hour 里
    for offset in (1800, 1700, 1600, 1500, 1400, 1300):
        db.add_qa(GROUP, "", "主动活跃", "消息", 0, SENT, now=TEST_NOW - offset)
    db.add_qa("2@chatroom", "甲", "消息", "回复", 0, CONVERSATION_ANSWERED, now=TEST_NOW - 10)
    db.add_qa("2@chatroom", "", "主动活跃", "", 0, FAILED, now=TEST_NOW - 10)
    db.add_qa("2@chatroom", "甲", "问", "答", 0, "answered", now=TEST_NOW - 10)
    # 3@chatroom 一小时内只发过 6 条窗口内回复：它们不占活跃额度
    for offset in (1800, 1700, 1600, 1500, 1400, 1300):
        db.add_qa("3@chatroom", "甲", "消息", "回复", 0, CONVERSATION_ANSWERED, now=TEST_NOW - offset)
    env = _make_env(tmp_path, db, llm=FakeLLM(BURST_REPLY, BURST_REPLY, BURST_REPLY),
                    groups=[GROUP, "2@chatroom", "3@chatroom"])
    env.service.restore(TEST_NOW)
    # restore 会把首次运行的群标记为「刚启动」（一个周期内不主动发言）；
    # 这里要验证的是额度恢复，所以把上个周期拨回到到期之前
    db.set_setting("chatter_last_1@chatroom", str(TEST_NOW - 600))
    db.set_setting("chatter_last_2@chatroom", str(TEST_NOW - 600))
    db.set_setting("chatter_last_3@chatroom", str(TEST_NOW - 600))
    # 1@chatroom 一小时内已发满 6 条：不调用模型
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is False
    assert env.llm.calls == []
    assert _statuses(db)[-1] == SKIPPED_RATE_LIMIT
    # 2@chatroom 一小时内只发出过 1 条窗口回复（不算活跃额度；失败的活跃和问答的发送记录也不算）：照常发言
    assert env.service.maybe_start("2@chatroom", TEST_NOW, _scene("聊点啥", group="2@chatroom")) is True
    assert [g for g, _ in env.adapter.sent] == ["2@chatroom", "2@chatroom"]
    # 3@chatroom 一小时内发满 6 条窗口内回复：活跃额度不受影响，照常发言
    assert env.service.maybe_start("3@chatroom", TEST_NOW, _scene("聊点啥", group="3@chatroom")) is True
    assert [g for g, _ in env.adapter.sent] == ["2@chatroom", "2@chatroom", "3@chatroom", "3@chatroom"]


def test_restore_starts_a_fresh_cycle_when_the_previous_one_is_overdue(tmp_path, db):
    # 上次发言的时间早于「一个间隔之前」（如停机后重启）：照搬旧值会让启动后的第一次到期检查立即触发发言，
    # 所以每次启动都重新开始第一个周期；周期还没走完的群保留原值，不必把已经等过的时间重新等一遍
    db.set_setting(f"chatter_last_{GROUP}", str(TEST_NOW - 3600))
    db.set_setting("chatter_last_2@chatroom", str(TEST_NOW - 60))
    env = _make_env(tmp_path, db, groups=[GROUP, "2@chatroom", "3@chatroom"])
    env.service.restore(TEST_NOW)
    assert float(db.get_setting(f"chatter_last_{GROUP}")) == TEST_NOW
    assert float(db.get_setting("chatter_last_2@chatroom")) == TEST_NOW - 60
    # 从没主动发言过的群（第一次运行）同样从启动时刻开始计第一个周期
    assert float(db.get_setting("chatter_last_3@chatroom")) == TEST_NOW
    assert env.service.due(GROUP, TEST_NOW + 5 * 60 - 1) is False
    assert env.service.due(GROUP, TEST_NOW + 5 * 60) is True
    assert env.service.due("2@chatroom", TEST_NOW + 4 * 60 - 1) is False
    assert env.service.due("2@chatroom", TEST_NOW + 4 * 60) is True


def test_chatter_rate_limiter_is_independent_and_waits_the_burst_gap(tmp_path, db):
    # 活跃服务使用自己的限流器：每小时上限取 chatter.max_per_hour（而不是 limit.per_group_hourly），
    # 发送间隔取 chatter.burst_gap_seconds
    limiter = _make_env(tmp_path, db, chatter={"max_per_hour": 2, "burst_gap_seconds": 7},
                        limit={"min_interval_seconds": [0, 0], "per_group_hourly": 5}).service._limiter
    assert limiter.check(GROUP, TEST_NOW) == (True, "")
    limiter.record(GROUP, TEST_NOW)
    limiter.record(GROUP, TEST_NOW)
    assert limiter.check(GROUP, TEST_NOW + 1) == (False, "hourly")
    # 发送间隔取 chatter.burst_gap_seconds：上下界相同，发送前的等待因此是固定的时长
    assert limiter.wait_seconds() == 7


# ---- 表情包 ----

def _make_sticker_env(tmp_path, db, adapter=None, llm=None, **overrides):
    """接入表情包库的活跃服务；库里预先登记了 a.png、b.gif、c.png 三张表情（编号 1、2、3）。"""
    cfg = write_config(tmp_path, stickers={"dir": str(tmp_path / "stickers"), **overrides.pop("stickers", {})},
                       **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM(BURST_REPLY)
    library = StickerLibrary(db, llm, cfg)
    service = ChatterService(db, adapter, llm, cfg, clock=lambda: clock[0], sleep=lambda s: None, stickers=library)
    paths = index_stickers(tmp_path, db, "a.png", "b.gif", "c.png")
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service, db=db, paths=paths)


@pytest.mark.parametrize("max_per_reply, expected_images", [(1, [1, 2]), (2, [1, 2, 3])])
def test_burst_messages_carry_their_own_stickers(tmp_path, db, max_per_reply, expected_images):
    # 主动发言里，表情请求写在哪条消息的下面，就跟着哪条消息发出（先发文字、再发表情）；
    # 表情请求本身不算一条消息，不占 messages_per_burst 的条数；每条消息最多附带 max_per_reply 张
    reply = "第一句\n[表情: 1]\n第二句\n[表情: 2]\n[表情: 3]\n第三句"
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM(reply),
                            stickers={"max_per_reply": max_per_reply})
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.events == [("text", "第一句"), ("image", env.paths[1]), ("text", "第二句")] + [
        ("image", env.paths[i]) for i in ([2] if max_per_reply == 1 else [2, 3])]
    # 每条发出的消息各记一行；表情编号不写进问答记录
    assert _qa_rows(db) == [("", "主动活跃", "第一句", 0, SENT), ("", "主动活跃", "第二句", 0, SENT)]
    # 系统提示词里带着表情包清单，仍然没有「只回答本次提问」的规则
    system_prompt, messages = env.llm.calls[0]
    assert "1：表情1（标签1）" in system_prompt and "本次提问" not in system_prompt
    # 请求里说明了表情请求写在所跟随的那条消息的下一行
    assert "[表情: 编号]" in messages[0]["content"] and "下一行" in messages[0]["content"]


def test_burst_prompt_has_no_sticker_hint_without_a_catalog(tmp_path, db):
    env = _make_env(tmp_path, db)
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    assert "表情包" not in env.llm.calls[0][0] and "[表情:" not in env.llm.calls[0][1][0]["content"]


def test_burst_can_start_with_a_sticker_only_message(tmp_path, db):
    # 开头就是表情请求（上面没有可以跟随的消息）时，它自己成为一条只发表情的消息
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 3]\n第一句"))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.events == [("image", env.paths[3]), ("text", "第一句")]
    # 只发表情的那条消息同样记一行（回答用占位符，不留空），同样占一次活跃额度
    assert _qa_rows(db) == [("", "主动活跃", STICKER_ONLY_ANSWER, 0, SENT), ("", "主动活跃", "第一句", 0, SENT)]


def test_burst_whose_sticker_only_message_cannot_be_sent_fails_without_a_window(tmp_path, db):
    # 主动发言的一条消息只有表情请求，而这张表情发不出去（编号不存在）：群里什么都没出现，
    # 这轮发言按失败记录、到此为止，也不打开对话窗口
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 99]"))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is False
    assert env.adapter.events == []
    assert _qa_rows(db) == [("", "主动活跃", STICKER_ONLY_ANSWER, 0, FAILED)]
    assert env.service.in_window(GROUP, TEST_NOW) is False


def test_converse_sends_requested_stickers_after_the_reply(tmp_path, db):
    # 对话窗口内的回复与问答一样：去掉表情请求行，先发文字、再发表情，合起来只计一次活跃额度
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(),
                            llm=FakeLLM(BURST_REPLY, "好嘞\n[表情: 2]"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.adapter.events.clear()
    used = env.service.window_replies_used(GROUP)
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events == [("text", "好嘞"), ("image", env.paths[2])]
    assert _qa_rows(db)[-1] == ("甲", "来个表情", "好嘞", 0, CONVERSATION_ANSWERED)
    assert env.service.window_replies_used(GROUP) == used + 1
    assert "2：表情2（标签2）" in env.llm.calls[1][0]


def test_converse_sticker_only_reply(tmp_path, db):
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM(BURST_REPLY, "[表情: 1]"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.adapter.events.clear()
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events == [("image", env.paths[1])]
    assert _qa_rows(db)[-1] == ("甲", "来个表情", STICKER_ONLY_ANSWER, 0, CONVERSATION_ANSWERED)


def test_converse_whose_only_sticker_cannot_be_sent_fails(tmp_path, db):
    # 对话窗口内的回复只有表情请求，而这张表情发不出去：记为发送失败，不占窗口的回复条数
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM(BURST_REPLY, "[表情: 99]"))
    env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥"))
    env.adapter.events.clear()
    used = env.service.window_replies_used(GROUP)
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_SEND_FAILED
    assert env.adapter.events == []
    assert _qa_rows(db)[-1] == ("甲", "来个表情", STICKER_ONLY_ANSWER, 0, CONVERSATION_SEND_FAILED)
    assert env.service.window_replies_used(GROUP) == used


def test_burst_without_a_library_treats_marker_lines_as_plain_text(tmp_path, db):
    # 没有接入表情包库时不解析表情请求：这样的行按普通文字发送（与之前的行为一致）
    env = _make_env(tmp_path, db, llm=FakeLLM("第一句\n[表情: 1]"))
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.sent == [(GROUP, "第一句"), (GROUP, "[表情: 1]")]
    assert env.adapter.sent_images == []


def test_the_sticker_catalog_is_fetched_once_per_reply(tmp_path, db, monkeypatch):
    # 主动发言要为「组装系统提示词」「提示里要不要说明表情怎么写」「解析回复里的表情请求」三处用到表情清单，
    # 窗口内回复要为两处用到：每次回复只向表情包库取一次清单，而不是每处各取一次
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(),
                            llm=FakeLLM("第一句\n[表情: 1]\n第二句", "好嘞\n[表情: 2]"))
    fetched = []
    catalog = env.service._sender._stickers.catalog
    monkeypatch.setattr(env.service._sender._stickers, "catalog", lambda: fetched.append(1) or catalog())
    assert env.service.maybe_start(GROUP, TEST_NOW, _scene("聊点啥")) is True
    assert env.adapter.events == [("text", "第一句"), ("image", env.paths[1]), ("text", "第二句")]
    assert len(fetched) == 1
    assert env.service.converse(msg("来个表情", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events[-2:] == [("text", "好嘞"), ("image", env.paths[2])]
    assert len(fetched) == 2
