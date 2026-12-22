"""测试共用的配置与消息构造函数。"""
import base64
import io
from datetime import datetime
from types import SimpleNamespace

import yaml

from wechat_group_bot.config import load_config
from wechat_group_bot.models import NewMessage

# 固定日期的本地正午：在任何时区都不落在免打扰时段内，测试不依赖运行机器的时区
TEST_NOW = datetime(2026, 12, 21, 12, 0).timestamp()

BASE_CONFIG = {
    "bot": {"nickname": "小助手"},
    "groups": ["1@chatroom"],
    "llm": {"model": "m1"},
    "persona": {"system_prompt_base": "你是小助手"},
    # 测试里把发送间隔设为 0，避免假时钟之外的等待
    "limit": {"min_interval_seconds": [0, 0]},
}


def write_config(tmp_path, **overrides):
    data = {**BASE_CONFIG, **overrides}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_config(path)


def msg(text, seq=1, sender="wxid_a", name="甲", group="1@chatroom",
        is_self=False, is_system=False, msg_time=TEST_NOW - 10,
        msg_type="文本", local_id=0, shard=""):
    return NewMessage(group, seq, sender, name, is_self, is_system, text, msg_time,
                      local_id, shard, msg_type)


class FakeLLM:
    """按顺序返回预设回复；error 不为空时抛出该异常。"""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []
        self.error: Exception | None = None

    def chat(self, system_prompt, messages):
        self.calls.append((system_prompt, messages))
        if self.error is not None:
            raise self.error
        return self.replies.pop(0)


def image_part(data: bytes, mime: str = "image/png") -> dict:
    """按 OpenAI 兼容接口的格式表示一张图片（data URL），用于断言模型客户端收到的消息结构。"""
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


def png_bytes(width: int = 4, height: int = 3, color=(255, 0, 0)) -> bytes:
    """用 Pillow 生成一张不透明小图的 PNG 内容；需要真实图片文件的测试用它来造附件。"""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def install_fake_gateway(monkeypatch) -> list[dict]:
    """用记录参数的假模型网关替换 openai.OpenAI，返回它收到的每次请求参数。"""
    import openai

    calls: list[dict] = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    class Gateway:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=Completions())

    monkeypatch.setattr(openai, "OpenAI", Gateway)
    return calls
