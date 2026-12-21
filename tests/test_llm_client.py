import openai

from tests.helpers import install_fake_gateway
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


def test_requests_with_an_image_use_the_vision_model(monkeypatch):
    # 带图片的请求交给支持图片的模型（llm.vision_model）；没有配置时退回主模型。纯文字请求始终用主模型
    calls = install_fake_gateway(monkeypatch)
    with_image = [{"role": "user", "content": [
        {"type": "text", "text": "这是什么"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]}]
    client = LLMClient("http://127.0.0.1:1/v1", "m1", timeout_seconds=5, vision_model="v1")
    client.chat("人设", [{"role": "user", "content": "你好"}])
    client.chat("人设", with_image)
    assert [call["model"] for call in calls] == ["m1", "v1"]
    # 多段内容的消息原样转发，图片不会被拆成单独的消息
    assert calls[1]["messages"][1] == with_image[0]
    calls.clear()
    LLMClient("http://127.0.0.1:1/v1", "m1", timeout_seconds=5).chat("人设", with_image)
    assert [call["model"] for call in calls] == ["m1"]
