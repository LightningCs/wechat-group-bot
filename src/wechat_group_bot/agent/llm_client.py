"""OpenAI 兼容接口客户端（本机 magpie 网关）。"""
from __future__ import annotations


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout_seconds: int, api_key: str = ""):
        from openai import OpenAI  # 延迟导入：单元测试不依赖真实客户端

        self._model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout_seconds)

    def chat(self, system_prompt: str, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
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
