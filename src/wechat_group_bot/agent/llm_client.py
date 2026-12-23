"""OpenAI 兼容接口客户端（本机 magpie 网关）。"""
from __future__ import annotations

from PIL import Image

from wechat_group_bot.utils.images import encode_jpeg, jpeg_data_url

# 环境检查时探测视觉能力用的小图与问题：一张 8×8 的纯红色图片，看模型能否说出它的颜色
VISION_CHECK_SYSTEM_PROMPT = "请根据图片回答问题。"
VISION_CHECK_QUESTION = "这张图是什么颜色？"
VISION_CHECK_SIZE = 8
VISION_CHECK_COLOR = (255, 0, 0)
# 回答里出现这些词才算认出了颜色（模型可能用中文或英文回答）
VISION_CHECK_EXPECTED = ("红", "red")


def _has_image(messages: list[dict]) -> bool:
    """请求里是否带图片：任一条消息的内容是多段列表，且其中有一段是 image_url。"""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content):
            return True
    return False


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout_seconds: int, api_key: str = "",
                 vision_model: str = ""):
        from openai import OpenAI  # 延迟导入：单元测试不依赖真实客户端

        self._model = model
        # 带图片的请求要交给支持图片的模型；没有单独配置 vision_model 时沿用主模型
        self._vision_model = vision_model or model
        # SDK 默认在连接失败时重试 2 次并带指数退避：网关宕机时一次模型调用可能卡住几分钟，
        # 期间主循环的轮询完全停摆。只保留 1 次重试：偶发抖动仍能自愈，持续故障则尽快交给调用方按失败处理
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout_seconds,
                              max_retries=1)

    def chat(self, system_prompt: str, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self._vision_model if _has_image(messages) else self._model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            temperature=0.7,
        )
        return (response.choices[0].message.content or "").strip()

    def check(self) -> tuple[bool, str]:
        """环境检查用：网关是否可达。任何失败都转成文字原因，便于直接展示。"""
        try:
            self._client.models.list()
            return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def check_vision(self) -> tuple[bool, str]:
        """环境检查用：处理带图请求的模型（llm.vision_model，没有配置时是 llm.model）能否看图。

        网关正常不代表模型能看图：模型不存在、不支持图片输入的情况，要到带图提问失败（并退回纯文字）时才会暴露，
        所以这里实际发一张测试图片。图片与带图提问走同一种编码方式（见 utils/images.py），问它图片的颜色，
        回答里认出了颜色才算通过。任何失败都转成文字原因，便于直接展示。
        """
        try:
            reply = self.chat(VISION_CHECK_SYSTEM_PROMPT, [{"role": "user", "content": [
                {"type": "text", "text": VISION_CHECK_QUESTION},
                {"type": "image_url", "image_url": {
                    "url": jpeg_data_url(encode_jpeg(Image.new("RGB", (VISION_CHECK_SIZE, VISION_CHECK_SIZE),
                                                                VISION_CHECK_COLOR)))}}]}])
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if not any(word in reply.lower() for word in VISION_CHECK_EXPECTED):
            return False, f"模型没有认出测试图片的颜色，回答：{reply[:100] or '（空）'}"
        return True, f"ok（{self._vision_model} 回答：{reply[:50]}）"
