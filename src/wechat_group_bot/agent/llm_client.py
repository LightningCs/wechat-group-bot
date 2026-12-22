"""OpenAI 兼容接口客户端（本机 magpie 网关）。"""
from __future__ import annotations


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
