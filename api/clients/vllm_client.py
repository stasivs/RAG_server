import time
from typing import Dict, List

import httpx


class LLMClient:
    """Thin wrapper over an OpenAI-compatible /chat/completions endpoint (vLLM)."""

    def __init__(
        self,
        base_url: str,
        model: str = "Qwen/Qwen3-4B-FP8",
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self._client = httpx.Client(timeout=self.timeout)

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 4096, temperature: float = 0.3, top_p: float = 0.9) -> str:
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "stream": False}
        resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
