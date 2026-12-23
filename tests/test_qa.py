import base64
import io
import logging
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tests.helpers import TEST_NOW, FakeLLM, OrderedAdapter, index_stickers, msg, png_bytes, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent import qa as qa_module
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.agent.qa import (ANSWERED, EMPTY_QUESTION_TEXT, LLM_FAILED, SEND_FAILED,
                                       SEND_SKIPPED_DESKTOP, SKIPPED_QUIET, SKIPPED_RATE_LIMIT, SKIPPED_STALE,
                                       STICKER_ONLY_ANSWER, STICKER_SCREENSHOT_LABEL, AnswerService)
from wechat_group_bot.config import KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.utils import images as images_module


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


def _make_env(tmp_path, db, adapter=None, llm=None, sleep=None, **overrides):
    """按给定配置组装问答服务：时钟由测试推进，默认的接入层与模型都是假实现。"""
    cfg = write_config(tmp_path, **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM("这是回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    service = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=sleep or (lambda s: None))
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service,
                           limiter=limiter, db=db)


@pytest.fixture
def env(tmp_path, db):
    return _make_env(tmp_path, db)


def test_answer_is_sent_and_logged(env):
    question = msg("@小助手 你好", seq=2)
    context = [msg("大家好", seq=1)]
    assert env.service.answer(question, "你好", context, now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "默认风格" in system_prompt
    assert messages == [{"role": "user", "content": "甲: 大家好"},
                        {"role": "user", "content": "【本次提问】你好"}]
    assert env.db.count_answered_qa_since(0) == 1


def test_answer_with_empty_question_uses_the_fixed_prompt(env):
    # 只 @ 没说话：交给模型的「本次提问」与 qa_log.question 都用固定提示语，让模型结合上下文自然回应
    question = msg("@小助手", seq=1)
    context = [msg("大家好", seq=0)]
    assert env.service.answer(question, "", context, now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]
    assert env.llm.calls[0][1] == [{"role": "user", "content": "甲: 大家好"},
                                   {"role": "user", "content": f"【本次提问】{EMPTY_QUESTION_TEXT}"}]
    assert EMPTY_QUESTION_TEXT == "（对方只是 @ 了你，没有说具体内容）"
    rows = list(env.db._conn.execute("SELECT question, status FROM qa_log"))
    assert [(r[0], r[1]) for r in rows] == [(EMPTY_QUESTION_TEXT, ANSWERED)]


def test_mention_asker_prefix_only_when_enabled(tmp_path, db):
    # 默认不在回复开头 @ 提问者；只有显式打开 qa.mention_asker 时才加
    cfg = write_config(tmp_path, qa={"mention_asker": True})
    adapter, llm = FakeAdapter(), FakeLLM("这是回答")
    service = AnswerService(db, adapter, llm, cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: TEST_NOW, sleep=lambda s: None)
    service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW)
    assert adapter.sent == [("1@chatroom", "@甲 这是回答")]


def test_model_written_mentions_are_stripped_from_replies(env):
    # 模型模仿上下文格式在回复开头写了「@某人」：发送前去掉，问答回复里不带 @
    env.llm.replies = ["@甲 这是回答"]
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]


def test_stale_question_is_not_answered(env):
    stale = msg("@小助手 你好", msg_time=TEST_NOW - 900)
    assert env.service.answer(stale, "你好", [], now=TEST_NOW) == SKIPPED_STALE
    assert env.adapter.sent == [] and env.llm.calls == []


def test_rate_limit_and_quiet_hours_skip(env):
    env.clock[0] = _local_ts(23, 30)
    question = msg("@小助手 你好", msg_time=int(env.clock[0]) - 10)
    assert env.service.answer(question, "你好", [], now=env.clock[0]) == SKIPPED_QUIET
    env.clock[0] = TEST_NOW
    env.service.answer(msg("@小助手 一"), "一", [], now=TEST_NOW)
    assert env.service.answer(msg("@小助手 二", seq=3), "二", [], now=TEST_NOW + 1) == SKIPPED_RATE_LIMIT
    assert len(env.adapter.sent) == 1


def test_llm_failure_and_send_failure_are_recorded(env):
    env.llm.error = RuntimeError("网关不可用")
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == LLM_FAILED
    env.llm.error = None
    env.adapter.send_should_fail = True
    assert env.service.answer(msg("@小助手 再问", seq=3), "再问", [], now=TEST_NOW) == SEND_FAILED
    assert env.db.count_answered_qa_since(0) == 0


def test_send_exception_is_recorded_as_send_failed(env, caplog):
    # 发送时抛出异常（如接入层操作微信窗口失败）不能让异常冒到主循环：
    # 要记为 send_failed 并留下 qa_log 记录，游标照常推进，同一条消息不会被反复重发
    def raise_window_error(group_id, text):
        raise RuntimeError("窗口未找到")

    env.adapter.send_text = raise_window_error
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == SEND_FAILED
    assert "[qa] send_failed group_id=1@chatroom" in caplog.text and "窗口未找到" in caplog.text
    assert [row["status"] for row in env.db._conn.execute("SELECT status FROM qa_log")] == ["send_failed"]


def test_long_reply_is_split_into_segments(env):
    env.llm.replies = ["答" * 1200]
    env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW)
    # 回答先按 max_reply_chars 截断到 800 字，分成 500 + 300 两段
    assert [len(text) for _, text in env.adapter.sent] == [500, 300]
    assert env.adapter.sent[0][1].startswith("答")


def test_partial_segment_failure_counts_once(env):
    # 第一段已经发到群里，这条回复就占了一次限流额度；第二段失败只把状态记为 send_failed，不再补记
    env.llm.replies = ["答" * 1200]
    env.adapter.fail_after_sends = 1
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == SEND_FAILED
    assert [len(text) for _, text in env.adapter.sent] == [500, 300]
    assert len(env.limiter._recent("1@chatroom", TEST_NOW)) == 1


def test_quiet_hours_rechecked_right_before_send(tmp_path, db):
    # 模型调用和随机等待都可能耗时：发送前要再检查一次免打扰时段
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [60, 60]})
    clock = [_local_ts(22, 59, 30)]
    adapter, llm = FakeAdapter(), FakeLLM("这是回答")

    def advance(seconds):  # 模拟发送前的随机等待把时间推进了 60 秒
        clock[0] += seconds

    service = AnswerService(db, adapter, llm, cfg, RateLimiter(cfg),
                            clock=lambda: clock[0], sleep=advance)
    question = msg("@小助手 你好", msg_time=int(clock[0]) - 10)
    assert service.answer(question, "你好", [], now=clock[0]) == SKIPPED_QUIET
    assert adapter.sent == []


def test_send_reply_reports_why_nothing_was_sent(tmp_path, db):
    # 关键词、欢迎等流程都通过 send_reply 走统一的发送过程。调用方要能分清「没有发出」的原因：
    # 发送前复查到免打扰时段（quiet）与发送失败（send_failed）在 qa_log 里记为不同的状态
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [0, 0]})
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    service = AnswerService(db, adapter, FakeLLM(), cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: clock[0], sleep=lambda s: None)
    assert service.send_reply("1@chatroom", "你好") == "sent"
    adapter.send_should_fail = True
    assert service.send_reply("1@chatroom", "你好") == "send_failed"
    adapter.send_should_fail = False
    clock[0] = _local_ts(23, 30)
    assert service.send_reply("1@chatroom", "你好") == "quiet"
    # 免打扰时段内连发送都不尝试：前两次是成功和失败各一次尝试
    assert adapter.sent == [("1@chatroom", "你好"), ("1@chatroom", "你好")]


def test_keyword_llm_reply_uses_persona(env):
    rule = KeywordRule(id="r1", match_type="contains", pattern="故障", groups=("all",),
                       reply_type="llm", reply_instruction="安抚大家并说明正在处理")
    env.llm.replies = ["别着急，正在处理。"]
    reply = env.service.generate_keyword_reply(msg("服务器故障"), rule, now=TEST_NOW)
    assert reply == "别着急，正在处理。"
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "安抚大家" in messages[0]["content"]


# ---- 提问附带附件 ----

def _attachment(tmp_path, name, data) -> str:
    """在临时目录里生成一个附件文件，返回它的路径。"""
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return str(path)


def _sent_image(content: list[dict]) -> Image.Image:
    """取出提问内容里附带的图片：必须是 JPEG 的 data URL，返回解码后的图片。"""
    part = content[-1]
    assert part["type"] == "image_url"
    url = part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    image.load()
    return image


def test_recent_image_is_sent_with_the_question(tmp_path, db):
    # 提问之前最近 3 条消息里、5 分钟内的图片，以 base64 data URL 的形式与问题放进同一条 user 消息
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    context = [msg("", seq=1, msg_type="图片")]
    assert env.service.answer(msg("@小助手 图里写了什么", seq=2), "图里写了什么", context, now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1][:-1] == [{"role": "user", "content": "甲: [图片]"}]
    content = env.llm.calls[0][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】图里写了什么"}
    # 发送之前图片重新编码为 JPEG（小图不放大）
    assert _sent_image(content).size == (4, 3)


def test_image_and_file_are_both_attached(tmp_path, db):
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "说明.txt", "先安装再运行")
    context = [msg("", seq=1, msg_type="图片"), msg("说明.txt", seq=2, msg_type="文件")]
    env.service.answer(msg("@小助手 说说看", seq=3), "说说看", context, now=TEST_NOW)
    content = env.llm.calls[0][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】说说看\n附件内容（节选）：\n先安装再运行"}
    assert _sent_image(content).size == (4, 3)


def test_file_text_is_appended_to_the_question(tmp_path, db):
    # 文件下载后提取文本，以「附件内容（节选）：」附在问题后面；问答记录里只存问题本身，不存附件内容
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "说明.md", "# 用法\n先安装再运行")
    context = [msg("说明.md", seq=1, msg_type="文件")]
    assert env.service.answer(msg("@小助手 怎么用", seq=2), "怎么用", context, now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1] == [
        {"role": "user", "content": "甲: [文件：说明.md]"},
        {"role": "user", "content": "【本次提问】怎么用\n附件内容（节选）：\n# 用法\n先安装再运行"},
    ]
    assert env.db._conn.execute("SELECT question FROM qa_log").fetchone()[0] == "怎么用"


def test_file_text_is_cut_to_attachment_max_chars(tmp_path, db):
    env = _make_env(tmp_path, db, qa={"attachment_max_chars": 5})
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "说明.txt", "先安装再运行")
    context = [msg("说明.txt", seq=1, msg_type="文件")]
    env.service.answer(msg("@小助手 怎么用", seq=2), "怎么用", context, now=TEST_NOW)
    assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】怎么用\n附件内容（节选）：\n先安装再运"}


def test_attachments_that_cannot_be_downloaded_are_skipped(tmp_path, db, caplog):
    # 附件下载不到（接入层返回 None 或抛出异常）时照常只回答文字，并留下带业务键的日志
    def raise_window_error(message):
        raise RuntimeError("窗口未找到")

    env = _make_env(tmp_path, db)
    env.adapter.download_file = raise_window_error
    context = [msg("", seq=1, msg_type="图片"), msg("说明.txt", seq=2, msg_type="文件")]
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 说说看", seq=3), "说说看", context, now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】说说看"}
    assert "[qa] attachment_unavailable kind=image group_id=1@chatroom sort_seq=1" in caplog.text
    assert "[qa] attachment_failed kind=file group_id=1@chatroom sort_seq=2 error=RuntimeError" in caplog.text
    assert "窗口未找到" in caplog.text


def test_unreadable_attachments_are_skipped(tmp_path, db, caplog):
    # 库解密不出常见图片格式时会把原始数据存成 .wxgf 等格式，模型网关无法识别，这样的图片不发送；
    # 下载后的文件读不出来（如已被删除）时同样放弃这个附件。两种情况都只回答文字并记录原因
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "1_7.wxgf", b"wxgf raw data")
    env.adapter.attachments[("1@chatroom", 2)] = str(tmp_path / "已被删除.pdf")
    context = [msg("", seq=1, msg_type="图片"), msg("已被删除.pdf", seq=2, msg_type="文件")]
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 说说看", seq=3), "说说看", context, now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】说说看"}
    assert "[qa] attachment_unsupported_format kind=image group_id=1@chatroom sort_seq=1" in caplog.text
    assert "[qa] attachment_failed kind=file group_id=1@chatroom sort_seq=2 error=FileNotFoundError" in caplog.text


@pytest.mark.parametrize("lookback, attached", [(2, True), (1, False), (0, False)])
def test_attachment_lookback_counts_messages_before_the_question(tmp_path, db, lookback, attached):
    # 只在提问之前的最近 N 条消息里找附件（qa.attachment_lookback_messages）；配成 0 表示不附带附件
    env = _make_env(tmp_path, db, qa={"attachment_lookback_messages": lookback})
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    context = [msg("", seq=1, msg_type="图片"), msg("甲", seq=2)]
    env.service.answer(msg("@小助手 看图", seq=3), "看图", context, now=TEST_NOW)
    assert isinstance(env.llm.calls[0][1][-1]["content"], list) is attached


@pytest.mark.parametrize("minutes, attached", [(5, True), (6, False)])
def test_attachments_older_than_max_age_are_ignored(tmp_path, db, minutes, attached):
    # 距提问超过 qa.attachment_max_age_minutes（默认 5 分钟）的附件不采用：群里的图片来来去去，太旧的多半与提问无关
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    context = [msg("", seq=1, msg_type="图片", msg_time=TEST_NOW - minutes * 60)]
    env.service.answer(msg("@小助手 看图", seq=2, msg_time=TEST_NOW), "看图", context, now=TEST_NOW)
    assert isinstance(env.llm.calls[0][1][-1]["content"], list) is attached


def test_the_nearest_image_and_file_are_used(tmp_path, db):
    # 范围内有多张图片、多个文件时，各取离提问最近的一个
    env = _make_env(tmp_path, db, qa={"attachment_lookback_messages": 4})
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "old.png", png_bytes(color=(0, 0, 255)))
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "old.txt", b"old text")
    env.adapter.attachments[("1@chatroom", 3)] = _attachment(tmp_path, "new.png", png_bytes())
    env.adapter.attachments[("1@chatroom", 4)] = _attachment(tmp_path, "new.txt", b"new text")
    context = [msg("", seq=1, msg_type="图片"), msg("old.txt", seq=2, msg_type="文件"),
               msg("", seq=3, msg_type="图片"), msg("new.txt", seq=4, msg_type="文件")]
    env.service.answer(msg("@小助手 说说看", seq=5), "说说看", context, now=TEST_NOW)
    content = env.llm.calls[0][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】说说看\n附件内容（节选）：\nnew text"}
    # 附带的是离提问最近的那张图片（红色），而不是更早的那张（蓝色）
    red, green, blue = _sent_image(content).getpixel((2, 1))
    assert red > 200 and green < 60 and blue < 60


def test_attachment_handling_gives_up_after_timeout(tmp_path, db, monkeypatch, caplog):
    # 附件处理（下载、解析）整体限时：超时就放弃还没处理完的附件、只回答文字，不让一次提问拖住主循环；
    # 超时之前已经就绪的附件照常带上
    monkeypatch.setattr(qa_module, "ATTACHMENT_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()

    class SlowAdapter(FakeAdapter):
        def download_file(self, message):
            release.wait(5)  # 模拟迟迟不返回的下载
            return super().download_file(message)

    env = _make_env(tmp_path, db, adapter=SlowAdapter())
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "说明.txt", "先安装再运行")
    context = [msg("", seq=1, msg_type="图片"), msg("说明.txt", seq=2, msg_type="文件")]
    try:
        with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
            assert env.service.answer(msg("@小助手 说说看", seq=3), "说说看", context, now=TEST_NOW) == ANSWERED
    finally:
        release.set()  # 让后台线程结束
    content = env.llm.calls[0][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】说说看"}
    assert _sent_image(content).size == (4, 3)
    assert "[qa] attachment_timeout group_id=1@chatroom sort_seq=3 seconds=0.05" in caplog.text


def test_attachments_are_skipped_while_another_attachment_is_still_being_processed(
        tmp_path, db, monkeypatch, caplog):
    # 同一时间只处理一条提问的附件：上一条提问的附件还没处理完（下载卡住、已经超时放弃）时，
    # 新来的提问不再启动第二个附件线程，直接只回答文字。否则卡住的下载会越积越多，每个都占着一个线程
    monkeypatch.setattr(qa_module, "ATTACHMENT_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()
    downloads = []

    class SlowAdapter(FakeAdapter):
        def download_file(self, message):
            downloads.append(message.sort_seq)
            release.wait(5)  # 模拟迟迟不返回的下载
            return super().download_file(message)

    env = _make_env(tmp_path, db, adapter=SlowAdapter(), llm=FakeLLM("回答一", "回答二", "回答三"),
                    limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "说明.txt", "先安装再运行")
    env.adapter.attachments[("1@chatroom", 3)] = _attachment(tmp_path, "说明2.txt", "第二份说明")
    env.adapter.attachments[("1@chatroom", 5)] = _attachment(tmp_path, "说明3.txt", "第三份说明")
    try:
        # 第一条提问：附件处理超时，只回答文字
        assert env.service.answer(msg("@小助手 一", seq=2), "一",
                                  [msg("说明.txt", seq=1, msg_type="文件")], now=TEST_NOW) == ANSWERED
        with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
            assert env.service.answer(msg("@小助手 二", seq=4), "二",
                                      [msg("说明2.txt", seq=3, msg_type="文件")], now=TEST_NOW) == ANSWERED
        assert "[qa] attachment_busy group_id=1@chatroom sort_seq=4" in caplog.text
        assert env.llm.calls[1][1][-1] == {"role": "user", "content": "【本次提问】二"}
    finally:
        release.set()  # 让后台线程结束
    # 第二条提问没有再发起下载；上一条提问的附件处理结束后，附件恢复正常处理
    assert downloads == [1]
    env.service._attachment_worker.join(5)
    assert env.service.answer(msg("@小助手 三", seq=6), "三",
                              [msg("说明3.txt", seq=5, msg_type="文件")], now=TEST_NOW) == ANSWERED
    assert downloads == [1, 5]
    assert env.llm.calls[2][1][-1]["content"] == "【本次提问】三\n附件内容（节选）：\n第三份说明"


def test_unsupported_or_empty_files_are_logged(tmp_path, db, caplog):
    # 模型拿不到文件内容时，日志里要能看出原因：文件类型不支持（如程序、压缩包），还是支持的类型但没有提取出文字。
    # 放宽每分钟上限：两次提问先后各得到一次回答
    env = _make_env(tmp_path, db, llm=FakeLLM("回答一", "回答二"),
                    limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "安装包.exe", b"MZ fake executable")
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "空白.txt", "")
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        for seq, name in ((1, "安装包.exe"), (2, "空白.txt")):
            assert env.service.answer(msg(f"@小助手 问{seq}", seq=seq + 10), f"问{seq}",
                                      [msg(name, seq=seq, msg_type="文件")], now=TEST_NOW) == ANSWERED
    assert "[qa] attachment_unsupported_format kind=file group_id=1@chatroom sort_seq=1" in caplog.text
    assert "[qa] attachment_empty kind=file group_id=1@chatroom sort_seq=2" in caplog.text
    # 两种情况下都只回答文字
    assert [call[1][-1]["content"] for call in env.llm.calls] == ["【本次提问】问1", "【本次提问】问2"]


# ---- 带图片的请求失败时的回退 ----

class ImageRejectingLLM(FakeLLM):
    """带图片的请求一律失败（如模型不支持图片输入、视觉模型不可用）；纯文字的请求照常返回预设回复。"""

    def chat(self, system_prompt, messages):
        self.calls.append((system_prompt, messages))
        if any(isinstance(message.get("content"), list) for message in messages):
            raise RuntimeError("model does not support images")
        return self.replies.pop(0)


def test_image_request_falls_back_to_text_only_when_the_model_call_fails(tmp_path, db, caplog):
    # 主模型不支持图片、或视觉模型不可用时，带图的提问不能就此失败：去掉图片重试一次，照常回答文字问题
    env = _make_env(tmp_path, db, llm=ImageRejectingLLM("这是回答"))
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "说明.txt", "先安装再运行")
    context = [msg("", seq=1, msg_type="图片"), msg("说明.txt", seq=2, msg_type="文件")]
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 说说看", seq=3), "说说看", context, now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]
    # 只重试一次，且不再带图片：问题与文件内容照常交给模型
    assert len(env.llm.calls) == 2
    assert env.llm.calls[1][1][-1] == {
        "role": "user", "content": "【本次提问】说说看\n附件内容（节选）：\n先安装再运行"}
    assert "[qa] vision_failed_fallback group_id=1@chatroom sort_seq=3" in caplog.text
    assert "does not support images" in caplog.text


def test_question_fails_when_the_text_only_retry_also_fails(tmp_path, db, caplog):
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "shot.png", png_bytes())
    env.llm.error = RuntimeError("网关不可用")
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        result = env.service.answer(msg("@小助手 看图", seq=2), "看图", [msg("", seq=1, msg_type="图片")], now=TEST_NOW)
    # 两次都失败：记为 llm_failed，不发送
    assert result == LLM_FAILED
    assert len(env.llm.calls) == 2 and env.adapter.sent == []
    assert "[qa] vision_failed_fallback group_id=1@chatroom sort_seq=2" in caplog.text
    assert "[qa] llm_failed group_id=1@chatroom sort_seq=2" in caplog.text
    # 不带图片的提问失败时不重试：没有可以退回的形式
    env.llm.calls.clear()
    assert env.service.answer(msg("@小助手 再问", seq=3), "再问", [], now=TEST_NOW) == LLM_FAILED
    assert len(env.llm.calls) == 1


def test_images_over_the_size_limit_are_skipped(tmp_path, db, caplog, monkeypatch):
    # 磁盘上超过大小上限的图片不读取（见 utils/images.py）：只回答文字，并记录原因
    monkeypatch.setattr(images_module, "IMAGE_MAX_BYTES", 10)
    env = _make_env(tmp_path, db)
    env.adapter.attachments[("1@chatroom", 1)] = _attachment(tmp_path, "huge.png", png_bytes())
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 看图", seq=2), "看图",
                                  [msg("", seq=1, msg_type="图片")], now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】看图"}
    assert "[qa] attachment_image_too_large group_id=1@chatroom sort_seq=1" in caplog.text


# ---- 回复中发表情包 ----

def _make_sticker_env(tmp_path, db, adapter=None, llm=None, **overrides):
    """接入表情包库的问答环境：库里预先登记了 a.png、b.gif、c.png 三张表情（编号 1、2、3）。"""
    env = _make_env(tmp_path, db, adapter, llm,
                    stickers={"dir": str(tmp_path / "stickers"), **overrides.pop("stickers", {})}, **overrides)
    library = StickerLibrary(db, env.llm, env.cfg)
    env.service = AnswerService(db, env.adapter, env.llm, env.cfg, env.limiter, clock=lambda: env.clock[0],
                                sleep=lambda s: None, stickers=library)
    env.paths = index_stickers(tmp_path, db, "a.png", "b.gif", "c.png")
    return env


def _answer_rows(db) -> list[tuple]:
    return [tuple(row) for row in db._conn.execute("SELECT answer, status FROM qa_log ORDER BY id")]


def test_reply_with_a_sticker_sends_text_then_image_and_counts_once(tmp_path, db, caplog):
    # 模型在回复里单独一行写 [表情: 编号]：这一行从文字里去掉，先发文字、再发该编号的表情图片；
    # 文字与表情合起来是一条逻辑回复，只计一次限流。问答记录里只存文字，表情编号记在日志里
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("这个表情送给你\n[表情: 2]"))
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 逗我笑", seq=2), "逗我笑", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.events == [("text", "这个表情送给你"), ("image", env.paths[2])]
    assert len(env.limiter._recent("1@chatroom", TEST_NOW)) == 1
    assert _answer_rows(db) == [("这个表情送给你", ANSWERED)]
    assert "[qa] stickers_requested group_id=1@chatroom sort_seq=2 sticker_ids=[2]" in caplog.text
    assert "[qa] sticker_sent group_id=1@chatroom sticker_id=2" in caplog.text
    # 系统提示词里带着表情包清单（编号：描述（标签））和用法说明
    system_prompt, _ = env.llm.calls[0]
    for line in ("1：表情1（标签1）", "2：表情2（标签2）", "3：表情3（标签3）"):
        assert line in system_prompt
    assert "[表情: 编号]" in system_prompt and "最多附带 1 张" in system_prompt


def test_sticker_only_reply_sends_nothing_but_the_image(tmp_path, db):
    # 回复里只有表情请求时不发文字：即使打开了 qa.mention_asker，也不会只发一句「@某人」
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 1]"),
                            qa={"mention_asker": True})
    assert env.service.answer(msg("@小助手 来个表情", seq=2), "来个表情", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.events == [("image", env.paths[1])]
    # 只发表情的回复同样占一次发送额度
    assert len(env.limiter._recent("1@chatroom", TEST_NOW)) == 1
    # 问答记录里没有文字可存：用占位符代替，风格进化才不会拿到一条回答为空的样本
    assert _answer_rows(db) == [(STICKER_ONLY_ANSWER, ANSWERED)]


@pytest.mark.parametrize("why", ["unknown_id", "file_gone", "send_failed"])
def test_sticker_only_reply_whose_stickers_all_fail_is_recorded_as_send_failed(tmp_path, db, caplog, why):
    # 回复只有表情请求，而表情一张都没发出去（编号不存在、文件缺失、发送失败）：群里什么也没出现，
    # 不能记为已回答——否则风格进化会拿到一条空回答的样本，主循环还会为它打开对话窗口。
    # 按发送失败记录；因为什么都没发出去，也不占发送额度
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(),
                            llm=FakeLLM("[表情: 99]" if why == "unknown_id" else "[表情: 1]"))
    if why == "file_gone":
        Path(env.paths[1]).unlink()
    if why == "send_failed":
        env.adapter.image_send_should_fail = True
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 来个表情", seq=2), "来个表情", [], now=TEST_NOW) == SEND_FAILED
    # 只有「发送失败」这一种情况真的去发了（接入层报告失败）；编号不存在、文件缺失时连发都不发
    assert env.adapter.events == ([("image", env.paths[1])] if why == "send_failed" else [])
    assert _answer_rows(db) == [(STICKER_ONLY_ANSWER, SEND_FAILED)]
    assert len(env.limiter._recent("1@chatroom", TEST_NOW)) == 0


def test_unknown_or_missing_stickers_only_send_the_text(tmp_path, db, caplog):
    # 编号不存在，或图片文件已经不在目录里：跳过这个表情并记录日志，文字照常发出，回复仍记为已回答
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("好的\n[表情: 99]\n[表情: 2]"))
    Path(env.paths[2]).unlink()
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 求表情", seq=2), "求表情", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.events == [("text", "好的")]
    assert "[qa] sticker_missing group_id=1@chatroom sticker_id=99" in caplog.text
    assert "[qa] sticker_missing group_id=1@chatroom sticker_id=2" in caplog.text


def test_an_invalid_sticker_request_does_not_use_up_the_per_reply_limit(tmp_path, db, caplog):
    # 每条回复的张数上限按实际发出去的张数计算：模型先写了一个不存在的编号，后面那个有效的表情照常发出
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("收到\n[表情: 99]\n[表情: 1]"))
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 在吗", seq=2), "在吗", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.events == [("text", "收到"), ("image", env.paths[1])]
    assert "[qa] sticker_missing group_id=1@chatroom sticker_id=99" in caplog.text


@pytest.mark.parametrize("raises", [False, True])
def test_sticker_send_failure_does_not_affect_the_text(tmp_path, db, caplog, raises):
    # 表情发不出去（接入层报告失败，或发送时抛出异常）只记录日志：文字已经发出，回复仍记为已回答

    class RaisingImageAdapter(OrderedAdapter):
        """发送图片时抛出异常（如接入层操作微信窗口失败），发送文字照常。"""

        def send_image(self, group_id, path):
            self.events.append(("image", path))
            raise RuntimeError("窗口未找到")

    env = _make_sticker_env(tmp_path, db, adapter=RaisingImageAdapter() if raises else OrderedAdapter(),
                            llm=FakeLLM("收到\n[表情: 1]"))
    if not raises:
        env.adapter.image_send_should_fail = True
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 在吗", seq=2), "在吗", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.events == [("text", "收到"), ("image", env.paths[1])]
    assert "[qa] sticker_send_failed group_id=1@chatroom sticker_id=1" in caplog.text
    assert ("窗口未找到" if raises else "模拟图片发送失败") in caplog.text
    assert _answer_rows(db) == [("收到", ANSWERED)]


def test_text_send_failure_skips_the_stickers(tmp_path, db):
    # 文字没发出去时不接着发表情：表情是配合这句话的，单独发出来会让人莫名其妙
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("收到\n[表情: 1]"))
    env.adapter.send_should_fail = True
    assert env.service.answer(msg("@小助手 在吗", seq=2), "在吗", [], now=TEST_NOW) == SEND_FAILED
    assert env.adapter.events == [("text", "收到")]


def test_stickers_are_not_sent_when_quiet_hours_begin_after_the_text(tmp_path, db, caplog):
    # 发文字与发表情之间有时间差（发送要操作微信窗口）：发表情之前再查一次免打扰时段，
    # 进入免打扰后剩下的表情不再发。文字已经发出，回复仍记为已回答
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("晚安\n[表情: 1]"))
    env.clock[0] = _local_ts(22, 59, 59)
    send_text = env.adapter.send_text

    def slow_send_text(group_id, text):
        # 发文字耗时较久：发完已进入免打扰时段
        result = send_text(group_id, text)
        env.clock[0] = _local_ts(23, 0)
        return result

    env.adapter.send_text = slow_send_text
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 晚安", seq=2, msg_time=int(env.clock[0]) - 10),
                                  "晚安", [], now=env.clock[0]) == ANSWERED
    assert env.adapter.events == [("text", "晚安")]
    assert "[qa] skipped_quiet_before_sticker group_id=1@chatroom sticker_id=1" in caplog.text


def test_a_sticker_only_reply_stops_sending_stickers_when_quiet_hours_begin(tmp_path, db, caplog):
    # 只发表情、带有多张表情时：第一张发出后进入了免打扰时段，后面的表情同样不再发（第一张已经发出，回复仍记为已回答）
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 1]\n[表情: 2]"),
                            stickers={"max_per_reply": 2})
    env.clock[0] = _local_ts(22, 59, 59)
    send_image = env.adapter.send_image

    def slow_send_image(group_id, path):
        # 发第一张表情耗时较久：发完已进入免打扰时段
        result = send_image(group_id, path)
        env.clock[0] = _local_ts(23, 0)
        return result

    env.adapter.send_image = slow_send_image
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 晚安", seq=2, msg_time=int(env.clock[0]) - 10),
                                  "晚安", [], now=env.clock[0]) == ANSWERED
    assert env.adapter.events == [("image", env.paths[1])]
    assert "[qa] skipped_quiet_before_sticker group_id=1@chatroom sticker_id=2" in caplog.text


def test_the_sticker_catalog_is_fetched_once_per_reply(tmp_path, db, monkeypatch):
    # 组装系统提示词与解析回复都要知道有没有表情清单：一次回复里只向表情包库取一次清单
    env = _make_sticker_env(tmp_path, db, llm=FakeLLM("收到\n[表情: 1]"))
    fetched = []
    catalog = env.service._stickers.catalog
    monkeypatch.setattr(env.service._stickers, "catalog", lambda: fetched.append(1) or catalog())
    assert env.service.answer(msg("@小助手 在吗", seq=2), "在吗", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.sent_images == [("1@chatroom", env.paths[1])]
    assert len(fetched) == 1


@pytest.mark.parametrize("max_per_reply, expected_ids", [(1, [1]), (2, [1, 2])])
def test_at_most_max_per_reply_stickers_are_sent(tmp_path, db, max_per_reply, expected_ids):
    # 一条回复最多附带 stickers.max_per_reply 张表情，多出的请求忽略；清单的用法说明里写明了这个上限
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(),
                            llm=FakeLLM("哈哈\n[表情: 1]\n[表情: 2]\n[表情: 3]"),
                            stickers={"max_per_reply": max_per_reply})
    assert env.service.answer(msg("@小助手 笑一个", seq=2), "笑一个", [], now=TEST_NOW) == ANSWERED
    expected = [("text", "哈哈")] + [("image", env.paths[i]) for i in expected_ids]
    assert env.adapter.events == expected
    assert f"最多附带 {max_per_reply} 张" in env.llm.calls[0][0]


def test_no_catalog_or_parsing_without_indexed_stickers(tmp_path, db):
    # 没有接入表情包库、库里没有已建立索引的表情，或表情包库已关闭时：系统提示词里没有清单，
    # 回复也不做解析——模型即使写了 [表情: 编号]，也按普通文字原样发送（与之前的行为一致）
    reply = "好的\n[表情: 1]"

    def assert_plain(env):
        assert env.service.answer(msg("@小助手 在吗", seq=2), "在吗", [], now=TEST_NOW) == ANSWERED
        assert "【表情包】" not in env.llm.calls[0][0]
        assert env.adapter.sent == [("1@chatroom", reply)]
        assert env.adapter.sent_images == []

    assert_plain(_make_env(tmp_path, db, llm=FakeLLM(reply)))
    empty = _make_sticker_env(tmp_path, db, llm=FakeLLM(reply))
    for sticker_id in empty.paths:
        empty.db.delete_sticker(sticker_id)
    assert_plain(empty)
    assert_plain(_make_sticker_env(tmp_path, db, llm=FakeLLM(reply), stickers={"enabled": False}))


# ---- 识别收到的表情包（实验性）----

def test_recent_sticker_is_captured_and_sent_with_the_question(tmp_path, db):
    # 打开识别后，提问之前紧挨着的表情包消息会被截图，截图作为图片随问题交给模型；
    # 上下文里这条消息显示为占位符（它的内容取不出来）
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    env.adapter.captured_sticker = _attachment(tmp_path, "sticker_1.png", png_bytes())
    context = [msg("", seq=1, msg_type="动画表情"), msg("哈哈", seq=2)]
    assert env.service.answer(msg("@小助手 这是什么表情", seq=3), "这是什么表情", context, now=TEST_NOW) == ANSWERED
    system_prompt, messages = env.llm.calls[0]
    assert messages[:-1] == [{"role": "user", "content": "甲: [表情包]"}, {"role": "user", "content": "甲: 哈哈"}]
    content = messages[-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】这是什么表情"}
    # 截图前面有一句说明（与图片放在同一条消息里）：截图只是聊天窗口里的一块画面，不说明的话模型不知道它是什么
    assert content[1] == {"type": "text", "text": STICKER_SCREENSHOT_LABEL}
    assert _sent_image(content).size == (4, 3)


def test_the_sticker_screenshot_label_is_dropped_with_the_image_when_falling_back_to_text(
        tmp_path, db, caplog):
    # 带图的请求失败、退回纯文字重试时，说明截图的那句话也要一起去掉：否则模型会看到「有一条截图」却找不到图
    env = _make_env(tmp_path, db, stickers={"recognize_received": True}, llm=ImageRejectingLLM("这是回答"))
    env.adapter.captured_sticker = _attachment(tmp_path, "sticker_1.png", png_bytes())
    context = [msg("", seq=1, msg_type="动画表情")]
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 这是什么表情", seq=2), "这是什么表情", context, now=TEST_NOW) == ANSWERED
    assert env.llm.calls[1][1][-1] == {"role": "user", "content": "【本次提问】这是什么表情"}


def test_sticker_capture_failure_only_answers_the_text(tmp_path, db, caplog):
    # 截不到表情包（表情不在可视区、窗口打不开等）时照常只回答文字，并记录原因
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 什么意思", seq=2), "什么意思",
                                  [msg("", seq=1, msg_type="动画表情")], now=TEST_NOW) == ANSWERED
    assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】什么意思"}
    assert "[qa] attachment_unavailable kind=sticker group_id=1@chatroom sort_seq=1" in caplog.text


@pytest.mark.parametrize("recognize, captured", [(False, False), (True, True)])
def test_stickers_are_captured_only_when_recognition_is_enabled(tmp_path, db, caplog, recognize, captured):
    # 识别功能默认关闭：关闭时不去操作微信窗口，也不为截不到的表情记日志
    env = _make_env(tmp_path, db, stickers={"recognize_received": recognize})
    asked = []
    env.adapter.capture_sticker = lambda group_id, deadline=None: asked.append(group_id) or None
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        env.service.answer(msg("@小助手 什么意思", seq=2), "什么意思",
                           [msg("", seq=1, msg_type="动画表情")], now=TEST_NOW)
    assert asked == (["1@chatroom"] if captured else [])
    assert ("attachment_unavailable" in caplog.text) is captured


def test_an_image_message_takes_precedence_over_a_sticker_capture(tmp_path, db):
    # 提问之前同时有图片和表情包时，附带能取到原图的图片，不去截图表情
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    env.adapter.attachments[("1@chatroom", 2)] = _attachment(tmp_path, "shot.png", png_bytes())
    asked = []
    env.adapter.capture_sticker = lambda group_id, deadline=None: asked.append(group_id) or None
    context = [msg("", seq=1, msg_type="动画表情"), msg("", seq=2, msg_type="图片")]
    env.service.answer(msg("@小助手 看看", seq=3), "看看", context, now=TEST_NOW)
    assert asked == [] and _sent_image(env.llm.calls[0][1][-1]["content"]).size == (4, 3)


def test_a_quote_reply_to_a_sticker_is_captured_even_outside_the_lookback(tmp_path, db):
    # 用户引用一条表情包问「你看得到吗」：问题本身指的就是那条表情包，
    # 即使它已经不在最近几条消息的范围内，也去截图它随问题交给模型
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    env.adapter.captured_sticker = _attachment(tmp_path, "sticker_1.png", png_bytes())
    question = msg("你看得到奶龙表情包吗", seq=10, msg_type="文本", quoted_type="47")
    assert env.service.answer(question, "你看得到奶龙表情包吗", [], now=TEST_NOW) == ANSWERED
    content = env.llm.calls[0][1][-1]["content"]
    assert content[1] == {"type": "text", "text": STICKER_SCREENSHOT_LABEL}
    assert _sent_image(content).size == (4, 3)


def test_a_context_message_quoting_a_sticker_counts_as_a_sticker_reference(tmp_path, db):
    # 上下文里有一条「引用表情包」的回复时，接下来 @ 提问同样会把那条表情包截图带上
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    env.adapter.captured_sticker = _attachment(tmp_path, "sticker_1.png", png_bytes())
    context = [msg("你看得到奶龙表情包吗", seq=1, msg_type="文本", quoted_type="47"), msg("听到没", seq=2)]
    env.service.answer(msg("@小助手 听到没", seq=3), "听到没", context, now=TEST_NOW)
    assert _sent_image(env.llm.calls[0][1][-1]["content"]).size == (4, 3)


@pytest.mark.parametrize("lookback, age_minutes, captured", [(2, 5, True), (1, 5, False), (3, 6, False)])
def test_sticker_capture_obeys_the_attachment_lookback_and_age(tmp_path, db, lookback, age_minutes, captured):
    # 与图片、文件附件同一套范围：提问之前的最近 attachment_lookback_messages 条消息里、
    # 距提问不超过 attachment_max_age_minutes 分钟的表情包才会被截图
    env = _make_env(tmp_path, db, qa={"attachment_lookback_messages": lookback},
                    stickers={"recognize_received": True})
    asked = []
    env.adapter.capture_sticker = lambda group_id, deadline=None: asked.append(group_id) or None
    sticker = msg("", seq=1, msg_type="动画表情", msg_time=TEST_NOW - age_minutes * 60)
    context = [sticker, msg("哈哈", seq=2)]
    env.service.answer(msg("@小助手 什么意思", seq=3), "什么意思", context, now=TEST_NOW)
    assert asked == (["1@chatroom"] if captured else [])


def test_the_sticker_capture_gets_a_deadline_shorter_than_the_attachment_timeout(tmp_path, db):
    # 截图要操作微信窗口，可能卡住：问答层给它一个截止时间（当前时刻起 45 秒），超过后截图线程自行放弃。
    # 这个时限必须短于附件等待时间，截图线程才能在主循环不再等待之前停下来
    assert qa_module.STICKER_CAPTURE_TIMEOUT_SECONDS == 45
    assert qa_module.STICKER_CAPTURE_TIMEOUT_SECONDS < qa_module.ATTACHMENT_TIMEOUT_SECONDS
    env = _make_env(tmp_path, db, stickers={"recognize_received": True})
    deadlines = []
    env.adapter.capture_sticker = lambda group_id, deadline=None: deadlines.append(deadline) or None
    env.service.answer(msg("@小助手 这是什么表情", seq=2), "这是什么表情",
                       [msg("", seq=1, msg_type="动画表情")], now=TEST_NOW)
    assert deadlines == [TEST_NOW + 45]


def test_sending_waits_briefly_for_a_sticker_capture_that_is_still_running(tmp_path, db, monkeypatch, caplog):
    # 截图线程还在操作微信窗口时不能立刻发送：两边争用同一个窗口，消息可能发进截图线程刚打开的会话。
    # 发送前最多再等一小会儿（2 秒）；等不完就照常发送，并记一条日志说明附件线程还在运行
    monkeypatch.setattr(qa_module, "ATTACHMENT_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(qa_module, "ATTACHMENT_JOIN_SECONDS", 0.05)
    release = threading.Event()

    class SlowCaptureAdapter(FakeAdapter):
        def capture_sticker(self, group_id, deadline=None):
            release.wait(5)  # 模拟迟迟不结束的截图
            return None

    env = _make_env(tmp_path, db, adapter=SlowCaptureAdapter(), stickers={"recognize_received": True})
    question = msg("@小助手 这是什么表情", seq=2)
    sticker = [msg("", seq=1, msg_type="动画表情")]
    try:
        with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
            assert env.service.answer(question, "这是什么表情", sticker, now=TEST_NOW) == ANSWERED
        # 附件等待超时（只回答文字）；发送前又等了一会儿，截图线程仍未结束
        assert "[qa] attachment_timeout group_id=1@chatroom sort_seq=2" in caplog.text
        assert "[qa] attachment_worker_still_running group_id=1@chatroom waited_seconds=0.05" in caplog.text
        assert env.llm.calls[0][1][-1] == {"role": "user", "content": "【本次提问】这是什么表情"}
        assert env.adapter.sent == [("1@chatroom", "这是回答")]
    finally:
        release.set()


def test_sending_does_not_wait_once_the_sticker_capture_has_finished(tmp_path, db, monkeypatch, caplog):
    # 截图线程在发送前的随机等待期间结束了：发送时不必再等，也不记「附件线程还在运行」的日志
    monkeypatch.setattr(qa_module, "ATTACHMENT_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()

    class SlowCaptureAdapter(FakeAdapter):
        def capture_sticker(self, group_id, deadline=None):
            release.wait(5)
            return None

    def sleep(seconds):
        # 模拟发送前的等待：这段时间里截图线程结束了
        release.set()
        env.service._attachment_worker.join(5)

    env = _make_env(tmp_path, db, adapter=SlowCaptureAdapter(), stickers={"recognize_received": True},
                    sleep=sleep)
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 这是什么表情", seq=2), "这是什么表情",
                                  [msg("", seq=1, msg_type="动画表情")], now=TEST_NOW) == ANSWERED
    assert "[qa] attachment_timeout group_id=1@chatroom sort_seq=2" in caplog.text
    assert "attachment_worker_still_running" not in caplog.text


# ---- 熄屏/锁屏保护：发送前桌面不可用时等桌面恢复再发 ----

def test_send_waits_until_the_desktop_is_available_again(tmp_path, db):
    # 熄屏/锁屏时发送必然失败（粘贴落空、点击到锁屏、截图失败）：发送前先检查桌面，
    # 不可用就每隔 DESKTOP_CHECK_INTERVAL_SECONDS 秒检查一次，恢复后再发，而不是记 send_failed 丢掉回复
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [0, 0]})
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    answers = iter([False, False, True])
    waited = []

    def desktop_ready():
        return next(answers, True)

    def sleep(seconds):
        waited.append(seconds)
        clock[0] += seconds

    service = AnswerService(db, adapter, FakeLLM("这是回答"), cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: clock[0], sleep=sleep, desktop_ready=desktop_ready)
    assert service.answer(msg("@小助手 你好", msg_time=TEST_NOW - 5), "你好", [], now=TEST_NOW) == ANSWERED
    assert adapter.sent == [("1@chatroom", "这是回答")]
    # 发送前的检查、等待循环里的第一次检查都是不可用，等 2 秒后重查才恢复（最前面那次 0 秒是发送间隔）
    assert waited == [0, qa_module.DESKTOP_CHECK_INTERVAL_SECONDS]
    assert clock[0] == TEST_NOW + qa_module.DESKTOP_CHECK_INTERVAL_SECONDS
    # 等待结束时已经过了 2 秒：限流记录按真正发送的时刻算，而不是等待之前的时间
    assert len(service._limiter._recent("1@chatroom", clock[0])) == 1
    assert [row["status"] for row in db._conn.execute("SELECT status FROM qa_log")] == [ANSWERED]


def test_send_is_skipped_when_the_desktop_never_comes_back(tmp_path, db, caplog):
    # 等满 qa.max_question_age_minutes 仍未恢复：不再无限等下去，记 send_skipped_desktop（不是发送故障），
    # 回复没有发出，也不重试同一条消息
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [0, 0]}, qa={"max_question_age_minutes": 1})
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    service = AnswerService(db, adapter, FakeLLM("这是回答"), cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: clock[0], sleep=sleep, desktop_ready=lambda: False)
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.qa"):
        assert service.answer(msg("@小助手 你好", msg_time=TEST_NOW - 5), "你好", [], now=TEST_NOW) == SEND_SKIPPED_DESKTOP
    assert adapter.sent == []
    assert clock[0] == TEST_NOW + 60
    assert "[qa] send_skipped_desktop_unavailable group_id=1@chatroom" in caplog.text
    assert [row["status"] for row in db._conn.execute("SELECT status FROM qa_log")] == [SEND_SKIPPED_DESKTOP]
    assert db.count_answered_qa_since(0) == 0


def test_quiet_hours_are_rechecked_after_waiting_for_the_desktop(tmp_path, db):
    # 等桌面恢复的期间进入了免打扰时段：恢复后按当前时间重新检查，不再发送，返回 quiet
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [0, 0], "quiet_hours": "23:00-08:00"})
    clock = [_local_ts(22, 59, 58)]
    adapter = FakeAdapter()
    checks = iter([False, False, True])

    def sleep(seconds):
        clock[0] += seconds

    service = AnswerService(db, adapter, FakeLLM("这是回答"), cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: clock[0], sleep=sleep, desktop_ready=lambda: next(checks, True))
    assert service.send_reply("1@chatroom", "你好") == "quiet"
    assert adapter.sent == []
    assert clock[0] >= _local_ts(23, 0, 0)


def test_desktop_is_not_checked_when_no_checker_is_given(tmp_path, db):
    # 不传 desktop_ready（单测、不依赖 Windows 桌面的调用方）时保持原行为：不检查桌面，直接就发
    env = _make_env(tmp_path, db)
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]
