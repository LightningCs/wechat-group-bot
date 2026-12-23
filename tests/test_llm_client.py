import base64
import io
from types import SimpleNamespace

import openai
from PIL import Image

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


def _vision_client(monkeypatch, reply="红色", vision_model="v1"):
    calls = install_fake_gateway(monkeypatch, reply=reply)
    return LLMClient("http://127.0.0.1:1/v1", "m1", timeout_seconds=5, vision_model=vision_model), calls


def test_check_vision_sends_a_tiny_generated_image_and_expects_its_color(monkeypatch):
    # check 命令的视觉能力探测：生成一张 8×8 的纯色小图，交给视觉模型（与带图提问时相同的编码方式：压成 JPEG 的 data URL），
    # 问它图片是什么颜色；回答里认出了颜色才算通过
    client, calls = _vision_client(monkeypatch)
    ok, detail = client.check_vision()
    assert ok and "红色" in detail
    assert len(calls) == 1 and calls[0]["model"] == "v1"
    text, image = calls[0]["messages"][1]["content"]
    assert text == {"type": "text", "text": "这张图是什么颜色？"}
    url = image["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    picture = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    picture.load()
    assert picture.size == (8, 8) and picture.format == "JPEG"
    red, green, blue = picture.convert("RGB").getpixel((4, 4))
    assert red > 200 and green < 60 and blue < 60


def test_check_vision_reports_a_model_that_did_not_recognize_the_image(monkeypatch):
    # 调用没有出错、回答里却没有认出颜色（如网关接受了图片，背后的模型并不看图）：同样算失败，并带上模型的回答
    client, _ = _vision_client(monkeypatch, reply="我看不到任何图片")
    ok, detail = client.check_vision()
    assert not ok and "我看不到任何图片" in detail
    # 英文回答也算认出
    client, _ = _vision_client(monkeypatch, reply="The image is RED.")
    assert client.check_vision()[0] is True


def test_check_vision_turns_errors_into_a_reason(monkeypatch):
    # 网关不可达、视觉模型不存在等任何异常都转成文字原因，不能让 check 命令中断
    class FailingCompletions:
        def create(self, **kwargs):
            raise RuntimeError("model v1 not found")

    class Gateway:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FailingCompletions())

    monkeypatch.setattr(openai, "OpenAI", Gateway)
    assert LLMClient("http://127.0.0.1:1/v1", "m1", timeout_seconds=5, vision_model="v1").check_vision() == (
        False, "RuntimeError: model v1 not found")


def test_check_vision_without_a_separate_vision_model_probes_the_main_model(monkeypatch):
    # 没有单独配置视觉模型时，带图的请求会发给主模型：探测的也就是主模型
    client, calls = _vision_client(monkeypatch, vision_model="")
    assert client.check_vision()[0] is True and calls[0]["model"] == "m1"
