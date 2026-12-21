import openai

from wechat_group_bot.agent.llm_client import LLMClient


def test_llm_client_limits_retries(monkeypatch):
    # 网关宕机时 SDK 默认会带指数退避重试 2 次，一次模型调用可能卡住几分钟、轮询停摆
    seen = {}

    class RecordingOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", RecordingOpenAI)
    LLMClient("http://127.0.0.1:1/v1", "m1", timeout_seconds=5, api_key="k")
    assert seen["max_retries"] == 1
    assert (seen["base_url"], seen["api_key"], seen["timeout"]) == ("http://127.0.0.1:1/v1", "k", 5)
