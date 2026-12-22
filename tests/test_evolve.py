import os
import json
from datetime import datetime

from tests.helpers import FakeLLM, write_config
from wechat_group_bot.agent.evolve import Evolver, build_evolve_prompt, parse_evolve_output


def _ts(hour, minute=0, second=0, day=21):
    return datetime(2026, 12, day, hour, minute, second).timestamp()


def _valid_output(tone="轻松"):
    return json.dumps({"rationale": "更口语化", "profile": {"tone": tone, "expressions": ["哈哈"]}},
                      ensure_ascii=False)


def test_should_run_manual_request_takes_priority(db, tmp_path):
    # 手动登记的进化优先于 cron；这里把 cron 设成每天一次，避免与手动触发的时刻重叠
    evolver = Evolver(db, FakeLLM(), write_config(tmp_path, evolve={"cron": "0 0 * * *"}))
    db.set_setting("last_evolve_at", _ts(12))
    assert evolver.should_run(_ts(12, 30)) == (False, "")
    evolver.request_run(_ts(13))
    assert evolver.should_run(_ts(13)) == (True, "manual")


def test_should_run_fires_once_previous_cron_time_is_newer_than_last_run(db, tmp_path):
    # 每小时的第 0 分钟触发一次：最近一个整点晚于上次进化才触发。
    # 恰好停在整点那一秒时「上一个触发时刻」还是前一个整点（croniter 不把起始时刻本身算进去），所以用 11:00:01
    evolver = Evolver(db, FakeLLM(), write_config(tmp_path, evolve={"cron": "0 * * * *"}))
    db.set_setting("last_evolve_at", _ts(10, 5))
    assert evolver.should_run(_ts(10, 59)) == (False, "")
    assert evolver.should_run(_ts(11, 0, 1)) == (True, "cron")
    # 错过多个整点也只补跑一次：之后 last_evolve_at 更新，不会连续触发
    assert evolver.should_run(_ts(12, 30)) == (True, "cron")


def test_should_run_daily_cron_fires_once_after_its_time(db, tmp_path):
    # 每天 02:30：只在过了 02:30 之后触发一次；没有新样本时跳过，但同样记下时间，当天不会再触发
    llm = FakeLLM()
    evolver = Evolver(db, llm, write_config(tmp_path, evolve={"cron": "30 2 * * *"}))
    db.set_setting("last_evolve_at", _ts(10, 5))  # 21 日 10:05 进化过
    assert evolver.should_run(_ts(23, 59)) == (False, "")
    assert evolver.should_run(_ts(2, 29, day=22)) == (False, "")
    assert evolver.should_run(_ts(2, 30, 1, day=22)) == (True, "cron")
    assert evolver.run(_ts(2, 31, day=22)) is None  # 没有新样本：跳过
    assert llm.calls == []
    assert evolver.should_run(_ts(3, 0, day=22)) == (False, "")
    assert evolver.should_run(_ts(23, 59, day=22)) == (False, "")
    assert evolver.should_run(_ts(2, 30, 1, day=23)) == (True, "cron")


def test_run_saves_new_version_and_prunes(db, tmp_path):
    cfg = write_config(tmp_path, evolve={"keep_versions": 2})
    llm = FakeLLM(_valid_output("轻松"))
    evolver = Evolver(db, llm, cfg)
    db.add_chat_sample("1@chatroom", "成员1", "大家好", msg_time=1, now=_ts(4))
    assert evolver.run(_ts(4)) == 1
    assert db.active_style_version() == 1
    assert db.list_styles()[0]["rationale"] == "更口语化"
    assert "成员1: 大家好" in llm.calls[0][1][0]["content"]

    # 模型输出不是合法 JSON：放弃本次进化，当前版本不变
    llm.replies = ["随便写的一段话"]
    db.add_chat_sample("1@chatroom", "成员2", "又来", msg_time=1, now=_ts(5))
    assert evolver.run(_ts(5)) is None
    assert db.active_style_version() == 1
    # 失败也记为「已尝试」，不会在下一轮轮询里反复调用模型
    assert evolver.should_run(_ts(5)) == (False, "")

    # 每次进化前都有新样本才会执行；再生成两个版本后，只保留最近 2 个
    llm.replies = [_valid_output("活泼"), _valid_output("沉稳")]
    db.add_chat_sample("1@chatroom", "成员1", "第三条", msg_time=1, now=_ts(6))
    evolver.run(_ts(6))
    db.add_chat_sample("1@chatroom", "成员1", "第四条", msg_time=1, now=_ts(7))
    evolver.run(_ts(7))
    assert [s["version"] for s in db.list_styles()] == [3, 2]


def test_run_skips_when_nothing_new(db, tmp_path):
    llm = FakeLLM(_valid_output())
    evolver = Evolver(db, llm, write_config(tmp_path))
    assert evolver.run(_ts(4)) is None
    assert llm.calls == []
    assert db.get_setting("last_evolve_at") is not None


def _seed_expired(db):
    """一条超出保留期（1 天）的群聊样本、一条同样过期的关键词命中和一条同样过期的问答记录；进化基准时间记为 4 点。"""
    db.set_setting("last_evolve_at", _ts(4))
    db.add_chat_sample("1@chatroom", "成员1", "过期消息", msg_time=1, now=_ts(4) - 2 * 86400)
    db.add_keyword_hit("1@chatroom", "r1", sort_seq=1, now=_ts(4) - 2 * 86400)
    db.add_qa("1@chatroom", "成员1", "过期提问", "", 0, "answered", now=_ts(4) - 2 * 86400)


def _retention_cfg(tmp_path):
    return write_config(tmp_path, storage={"chat_sample_retention_days": 1,
                                           "keyword_hit_retention_days": 1,
                                           "qa_retention_days": 1})


def test_skipped_run_still_prunes_expired_samples(db, tmp_path):
    # 进化因没有新样本被跳过时也要清理过期数据：否则没有新样本的日子里，过期样本会一直留在库里
    _seed_expired(db)
    llm = FakeLLM()
    assert Evolver(db, llm, _retention_cfg(tmp_path)).run(_ts(4)) is None
    assert llm.calls == []  # 确实是「跳过」这条路径
    assert db.count_chat_samples_since(0) == 0
    assert db._conn.execute("SELECT COUNT(*) FROM keyword_hit").fetchone()[0] == 0
    assert db._conn.execute("SELECT COUNT(*) FROM qa_log").fetchone()[0] == 0


def test_failed_run_still_prunes_expired_samples(db, tmp_path):
    # 模型调用失败同样要清理：模型持续失败时不能让过期样本无限堆积
    _seed_expired(db)
    db.add_chat_sample("1@chatroom", "成员2", "当天消息", msg_time=1, now=_ts(4))
    llm = FakeLLM()
    llm.error = RuntimeError("网关不可用")
    assert Evolver(db, llm, _retention_cfg(tmp_path)).run(_ts(4)) is None
    assert len(llm.calls) == 1  # 确实走到了模型调用
    assert [r["text"] for r in db.recent_chat_samples(10)] == ["当天消息"]
    assert db._conn.execute("SELECT COUNT(*) FROM keyword_hit").fetchone()[0] == 0
    assert db._conn.execute("SELECT COUNT(*) FROM qa_log").fetchone()[0] == 0


def test_parse_evolve_output_accepts_code_fence():
    rationale, profile = parse_evolve_output(f"```json\n{_valid_output()}\n```")
    assert rationale == "更口语化" and profile.tone == "轻松"
    assert "【群聊样本】" in build_evolve_prompt(
        [{"sender_alias": "成员1", "text": "你好"}], [{"question": "问", "answer": "答"}])


def test_run_deletes_sticker_screenshots_older_than_a_day(tmp_path, db):
    # 识别收到的表情包时每次都往 media_dir 存一张截图，没有人清理会越积越多：风格进化定期清理过期数据时一并删除
    # 超过 1 天的截图（sticker_*.png）；目录里其他文件（下载的图片、文件附件）不动
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    old = media_dir / "sticker_1.png"
    fresh = media_dir / "sticker_2.png"
    other = media_dir / "1@chatroom_7_h.jpg"
    for path in (old, fresh, other):
        path.write_bytes(b"")
    two_days_ago = _ts(4) - 2 * 86400
    os.utime(old, (two_days_ago, two_days_ago))
    os.utime(other, (two_days_ago, two_days_ago))
    os.utime(fresh, (_ts(4) - 3600, _ts(4) - 3600))

    assert Evolver(db, FakeLLM(), write_config(tmp_path, storage={"media_dir": str(media_dir)})).run(_ts(4)) is None
    assert not old.exists()
    assert fresh.exists() and other.exists()
