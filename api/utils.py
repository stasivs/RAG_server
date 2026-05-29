import json
import os
from functools import lru_cache
from typing import Any, Dict, List
import re

import numpy as np

from api.clients.qdrant_client import VectorStore
from api.clients.redis_client import HistoryStore
from api.clients.triton_client import EmbedClient
from api.clients.vllm_client import LLMClient


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
TRITON_HTTP_URL = os.getenv("TRITON_HTTP_URL", "triton:8000")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "300"))
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "2"))
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "multilingual-e5-large")
EMBED_TOKENIZER_NAME = os.getenv("EMBED_TOKENIZER_NAME", "intfloat/multilingual-e5-large")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
DEFAULT_VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "1024"))


def cosine_similarity(vec1, vec2) -> float:
    """Cosine similarity between two vectors."""
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def deduplicate_contexts(
    contexts: List[Dict[str, Any]],
    embedder: EmbedClient,
    threshold: float = 0.9,
) -> List[Dict[str, Any]]:
    """Remove near-duplicate contexts based on cosine similarity of embeddings."""
    if len(contexts) <= 1:
        return contexts
    texts = [ctx.get("payload", {}).get("text", "") for ctx in contexts]
    vectors = embedder.embed_documents(texts)
    unique = [0]
    for i in range(1, len(contexts)):
        if any(cosine_similarity(vectors[i], vectors[j]) >= threshold for j in unique):
            continue
        unique.append(i)
    return [contexts[idx] for idx in unique]


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return cached Qdrant client."""
    return VectorStore(url=QDRANT_URL)


@lru_cache(maxsize=1)
def get_embed_client() -> EmbedClient:
    """Return cached Triton embedder client."""
    return EmbedClient(endpoint=TRITON_HTTP_URL, model_name=EMBED_MODEL_NAME, tokenizer_name=EMBED_TOKENIZER_NAME)


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Return cached LLM client."""
    return LLMClient(
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        timeout=LLM_TIMEOUT_S
    )


@lru_cache(maxsize=1)
def get_history_store() -> HistoryStore:
    """Return cached Redis history store."""
    return HistoryStore(redis_url=REDIS_URL)


def _retrieve_contexts(
    store: VectorStore,
    embedder: EmbedClient,
    query: str,
    collection: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Retrieve relevant contexts from vector DB for the user query."""
    query_vector = embedder.embed_queries([query])[0]
    results_raw = store.search(name=collection, vector=query_vector, top_k=top_k)
    contexts = deduplicate_contexts(results_raw, embedder, threshold=0.9)
    return contexts


def _build_rag_user_message(query: str, contexts: List[Dict[str, Any]]) -> str:
    """Build user message with retrieved context for RAG."""
    if not contexts:
        return query
    context_parts: List[str] = []
    for i, ctx in enumerate(contexts, 1):
        text = ctx.get("payload", {}).get("text", "")
        if text:
            context_parts.append(f"[Источник {i}]\n{text}")
    context_block = "\n\n".join(context_parts)
    return f"""Контекст для ответа:

{context_block}

---
Вопрос пользователя: {query}"""


def _parse_json_from_llm(raw: str) -> Dict[str, Any] | None:
    """Extract JSON object from LLM response that may contain extra text."""
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start:end])
    except json.JSONDecodeError:
        return None


def _format_sources_for_prompt(contexts: List[Dict[str, Any]]) -> str:
    """Format contexts for grading prompt from payload.text or text."""
    parts: List[str] = []
    for i, ctx in enumerate(contexts, 1):
        text = ctx.get("payload", {}).get("text") or ctx.get("text", "")
        if text:
            parts.append(f"[Источник {i}]\n{text}")
    return "\n\n".join(parts)


def extract_sources(contexts: List[Dict[str, Any]]) -> List[str]:
    """Extract unique source identifiers from contexts."""
    sources: List[str] = []
    seen: set[str] = set()
    for ctx in contexts:
        src = ctx.get("payload", {}).get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources.append(src)
    return sources


def parse_llm_answer(raw: str) -> Dict[str, str]:
    """Parse Qwen answer into role, think, answer."""
    role = "assistant"
    text = raw or ""
    think = ""
    answer = text.strip()

    lower = text.lower()
    tag = "think"
    t_start = lower.find(f"<{tag}>")
    t_end = lower.find(f"</{tag}>")

    if t_start == -1 and t_end == -1:
        tag = "redacted_thinking"
        t_start = lower.find(f"<{tag}>")
        t_end = lower.find(f"</{tag}>")

    if t_start != -1 and t_end != -1 and t_end > t_start:
        think = text[t_start + len(f"<{tag}>") : t_end].strip()
        after_think = text[t_end + len(f"</{tag}>") :].strip()
        answer = after_think if after_think else think
    else:
        answer = text.strip()
    return {"role": role, "think": think, "answer": answer}
