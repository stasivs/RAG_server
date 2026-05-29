import json
import os
from typing import Any, Dict, List, Optional

import httpx

_DEFAULT_MAX_TOKENS = int(8192 * 1.5)


def openai_chat_choice_to_assistant_text(choice: Dict[str, Any]) -> str:
    msg = choice.get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    content_s = content.strip() if isinstance(content, str) else ""
    reasoning_s = reasoning.strip() if isinstance(reasoning, str) else ""

    if content_s:
        lc = content_s.lower()
        if "<redacted_thinking>" in lc or "<think>" in lc:
            return content_s

    if content_s and reasoning_s:
        return f"<redacted_thinking>{reasoning_s}</redacted_thinking>\n{content_s}"
    if content_s:
        return content_s
    if reasoning_s:
        return f"<redacted_thinking>{reasoning_s}</redacted_thinking>\n"

    legacy = choice.get("text")
    if isinstance(legacy, str) and legacy.strip():
        return legacy
    raise ValueError(f"LLM response missing content and reasoning_content: {repr(choice)[:800]}")


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str = "qwen",
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self._client = httpx.Client(timeout=self.timeout)
        raw = int(os.getenv("LLM_MAX_TOKENS", str(_DEFAULT_MAX_TOKENS)))
        ctx = int(os.getenv("LLM_CTX_SIZE", "12288"))
        reserve = int(os.getenv("LLM_CTX_PROMPT_RESERVE", "8000"))
        think = int(os.getenv("LLM_THINK_BUDGET", "0"))
        cap = max(256, ctx - reserve - think)
        self.default_max_tokens = min(raw, cap)

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        **_kwargs: Any,
    ) -> str:
        mt = max_tokens if max_tokens is not None else self.default_max_tokens
        ctx = int(os.getenv("LLM_CTX_SIZE", "12288"))
        reserve = int(os.getenv("LLM_CTX_PROMPT_RESERVE", "8000"))
        think = int(os.getenv("LLM_THINK_BUDGET", "0"))
        cap = max(256, ctx - reserve - think)
        if mt > cap:
            mt = cap
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": mt,
            "temperature": 0.1,
            "top_p": 0.3,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "stream": False,
        }
        resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"LLM response has no choices: {repr(data)[:500]}")
        return openai_chat_choice_to_assistant_text(choices[0])
