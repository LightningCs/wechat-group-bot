import json
from datetime import datetime

from tests.helpers import FakeLLM, write_config
from wechat_group_bot.agent.evolve import Evolver, build_evolve_prompt, parse_evolve_output


def _ts(hour, minute=0):
    return datetime(2026, 12, 21, hour, minute).timestamp()


def _valid_output(tone="轻松"):
    return json.dumps({"rationale": "更口语化", "profile": {"tone": tone, "expressions": ["哈哈"]}},
                      ensure_ascii=False)


def test_should_run_three_triggers(db, tmp_path):
    cfg = write_config(tmp_path, evolve={"time": "03:00", "min_new_qa": 2})
    evolver = Evolver(db, FakeLLM(), cfg)
    assert evolver.should_run(_ts(1)) == (False, "")
    assert evolver.should_run(_ts(4)) == (True, "daily")
    db.set_setting("last_evolve_at", _ts(3, 30))
    assert evolver.should_run(_ts(4)) == (False, "")
    evolver.request_run(_ts(5))
    assert evolver.should_run(_ts(5)) == (True, "manual")
    db.set_setting("evolve_force_at", "0")
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=_ts(6))
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=_ts(6))
    assert evolver.should_run(_ts(6)) == (True, "qa_count")


def test_run_saves_new_version_and_prunes(db, tmp_path):
    cfg = write_config(tmp_path, evolve={"min_new_qa": 1, "keep_versions": 2})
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
