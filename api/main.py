"""FastAPI gateway that glues together Triton embeddings, Qdrant and vLLM."""

import functools
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from api.prompts import (
    SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
    RECALL_PROMPT,
    PRECISION_PROMPT,
    ETALON_SYSTEM_PROMPT,
    ETALON_USER_PROMPT,
)
from api.schemas import (
    ChatHistoryRequest,
    ChatHistoryResponse,
    ChatHistoryMessagesResponse,
    ChatIdsListResponse,
    ChatSearchRequest,
    ChatSearchResponse,
    CollectionCreateRequest,
    CollectionDropRequest,
    CollectionsListResponse,
    EvaluateAnswerRequest,
    EvaluateAnswerResponse,
    GenerateEtalonRequest,
    GenerateEtalonResponse,
    LLMAnswer,
    SearchRequest,
    SearchResponse,
    SearchResult,
    UpsertRequest,
)
from api.utils import (
    DEFAULT_VECTOR_SIZE,
    _build_rag_user_message,
    _format_sources_for_prompt,
    _parse_json_from_llm,
    _retrieve_contexts,
    extract_sources,
    get_embed_client,
    get_history_store,
    get_llm_client,
    get_vector_store,
    parse_llm_answer,
)


app = FastAPI(title="RAG Gateway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
TRITON_MODEL_REPO = os.getenv("TRITON_MODEL_REPO", "/models")
logger = logging.getLogger("rag_gateway")


def _with_request_duration(result: Any, elapsed_s: float) -> Any:
    dt = round(elapsed_s, 4)
    if isinstance(result, BaseModel):
        return result.model_copy(update={"request_duration_s": dt})
    if isinstance(result, dict):
        return {**result, "request_duration_s": dt}
    return result


def timed(handler: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Добавляет в тело ответа поле request_duration_s (секунды обработки на сервере)."""

    @functools.wraps(handler)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = await handler(*args, **kwargs)
        return _with_request_duration(result, time.perf_counter() - t0)

    return wrapper


@app.get("/health", tags=["General (API)"])
@timed
async def health() -> dict:
    """Simple liveness probe."""
    return {"status": "ok"}

@app.post("/evaluate_answer", response_model=EvaluateAnswerResponse, tags=["Main"])
@timed
async def evaluate_answer(req: EvaluateAnswerRequest) -> EvaluateAnswerResponse:
    """Оценка ответа студента: поиск по векторной БД и оценка полноты/корректности."""
    request_id = str(uuid.uuid4())
    store = get_vector_store()
    embedder = get_embed_client()
    llm = get_llm_client()
    query = f"{req.question} {req.answer}"
    contexts = _retrieve_contexts(store, embedder, query, req.collection, req.top_k)
    sources_text = _format_sources_for_prompt(contexts)

    if req.grading_prompt:
        prompt_template = req.grading_prompt
        prompt = prompt_template.format(question=req.question, answer=req.answer, sources=sources_text)
        messages = [{"role": "user", "content": prompt}]

        raw_answer = llm.chat(messages)
        parsed = _parse_json_from_llm(raw_answer)
        if not parsed:
            raise HTTPException(status_code=500, detail=f"LLM did not return valid JSON. Raw: {raw_answer[:500]}")
        source_texts = [
            {"text": ctx.get("payload", {}).get("text", ""), "score": ctx.get("score", 0.0)}
            for ctx in contexts
        ]
        return EvaluateAnswerResponse(
            recall_score=parsed.get("recall_score", 0),
            recall_explanation=parsed.get("recall_explanation", ""),
            precision_score=parsed.get("precision_score", 0),
            precision_explanation=parsed.get("precision_explanation", ""),
            final_score=parsed.get("final_score", 0),
            source_texts=source_texts,
        )
    else:
        precision_prompt = PRECISION_PROMPT.format(
            question=req.question,
            answer=req.answer,
            sources=sources_text,
        )

        precision_messages = [{"role": "user", "content": precision_prompt}]
        precision_raw = llm.chat(precision_messages)
        precision_parsed = _parse_json_from_llm(precision_raw)

        if not precision_parsed:
            raise HTTPException(status_code=500, detail=f"LLM did not return valid JSON. Raw: {precision_raw}")
        source_texts = [
            {"text": ctx.get("payload", {}).get("text", ""), "score": ctx.get("score", 0.0)}
            for ctx in contexts
        ]

        precision_score = precision_parsed.get("precision_score", 0)
        precision_explanation = precision_parsed.get("precision_explanation", "")


        recall_prompt = RECALL_PROMPT.format(
            question=req.question,
            answer=req.answer,
        )

        recall_messages = [{"role": "user", "content": recall_prompt}]
        recall_raw = llm.chat(recall_messages)
        recall_parsed = _parse_json_from_llm(recall_raw)

        if not recall_parsed:
            raise HTTPException(status_code=500, detail=f"LLM did not return valid JSON. Raw: {recall_raw}")

        recall_score = recall_parsed.get("recall_score", 0)
        recall_explanation = recall_parsed.get("recall_explanation", "")

        final_score = float(recall_score) * float(precision_score)

        return EvaluateAnswerResponse(
            precision_score=precision_score,
            precision_explanation=precision_explanation,
            recall_score=recall_score,
            recall_explanation=recall_explanation,
            final_score=final_score,
            source_texts=source_texts,
        )

@app.post("/benchmark/generate_etalon", response_model=GenerateEtalonResponse, tags=["Benchmark"])
@timed
async def generate_etalon(req: GenerateEtalonRequest) -> GenerateEtalonResponse:
    """Сгенерировать эталонный ответ на вопрос с помощью RAG (для бенчмарков)."""
    store = get_vector_store()
    embedder = get_embed_client()
    llm = get_llm_client()

    contexts = _retrieve_contexts(store, embedder, req.question, req.collection, req.top_k)
    sources_text = _format_sources_for_prompt(contexts)

    system_prompt = req.system_prompt or ETALON_SYSTEM_PROMPT
    user_content = ETALON_USER_PROMPT.format(question=req.question, sources=sources_text)
    if req.user_prompt_template:
        user_content = req.user_prompt_template.format(
            question=req.question,
            sources=sources_text,
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    try:
        raw_answer = llm.chat(messages)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {type(e).__name__}: {e}") from e
    parsed_answer = parse_llm_answer(raw_answer)

    sources = extract_sources(contexts)

    return GenerateEtalonResponse(
        etalon_answer=parsed_answer["answer"],
        contexts=contexts,
        sources=sources,
    )


@app.post("/chat_history", response_model=ChatHistoryResponse, tags=["Main"])
@timed
async def chat_history(req: ChatHistoryRequest) -> ChatHistoryResponse:
    """Чат с историей (без векторного поиска)."""
    llm = get_llm_client()
    history = get_history_store()
    past_messages = history.get(req.chat_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(past_messages)
    messages.append({"role": "user", "content": req.query})
    try:
        raw_answer = llm.chat(messages)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {type(e).__name__}: {e}") from e
    parsed_answer = parse_llm_answer(raw_answer)
    history.append(req.chat_id, "user", req.query)
    history.append(req.chat_id, parsed_answer["role"], parsed_answer["answer"])
    return ChatHistoryResponse(
        chat_id=req.chat_id,
        answer=LLMAnswer(**parsed_answer),
        contexts=[],
    )


@app.post("/chat_search", response_model=ChatSearchResponse, tags=["Main"])
@timed
async def chat_search(req: ChatSearchRequest) -> ChatSearchResponse:
    """Запрос с поиском в векторной БД (без истории)."""
    store = get_vector_store()
    embedder = get_embed_client()
    llm = get_llm_client()
    contexts = _retrieve_contexts(store, embedder, req.query, req.collection, req.top_k)
    user_content = _build_rag_user_message(req.query, contexts)
    messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
    try:
        raw_answer = llm.chat(messages)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {type(e).__name__}: {e}") from e
    parsed_answer = parse_llm_answer(raw_answer)
    sources = extract_sources(contexts)
    llm_answer = LLMAnswer(role=parsed_answer["role"], think=parsed_answer["think"], answer=parsed_answer["answer"])
    return ChatSearchResponse(answer=llm_answer, contexts=contexts, sources=sources)


@app.get("/models", tags=["Triton (models)"])
@timed
async def list_emb_models() -> dict:
    """List available Triton models from model repository (directories)."""
    candidates = [Path(TRITON_MODEL_REPO), Path(__file__).resolve().parents[1] / "app" / "triton"]
    repo: Path | None = None
    for p in candidates:
        if p.exists() and p.is_dir():
            repo = p
            break

    if repo is None:
        return {"repo": str(candidates[0]), "models": [], "error": "Model repository not found"}

    models = []
    for model_dir in sorted([d for d in repo.iterdir() if d.is_dir()]):
        versions = sorted([v.name for v in model_dir.iterdir() if v.is_dir() and v.name.isdigit()], key=lambda x: int(x))
        has_config = (model_dir / "config.pbtxt").exists()
        models.append({"name": model_dir.name, "versions": versions, "has_config": has_config})

    return {"repo": str(repo), "models": models}


@app.post("/search", response_model=SearchResponse, tags=["Qdrant (Database)"])
@timed
async def search(req: SearchRequest) -> SearchResponse:
    """Векторный поиск в Qdrant по текстовому запросу."""
    store = get_vector_store()
    embedder = get_embed_client()
    query_vector = embedder.embed_queries([req.query])[0]
    results_raw = store.search(name=req.collection, vector=query_vector, top_k=req.top_k, filters=req.filters)
    results = [SearchResult(id=item["id"], score=item["score"], payload=item["payload"]) for item in results_raw]
    return SearchResponse(results=results)


@app.get("/collections/list", response_model=CollectionsListResponse, tags=["Qdrant (Database)"])
@timed
async def list_db_collections() -> CollectionsListResponse:
    """List Qdrant collections with points counts."""
    store = get_vector_store()
    collections = store.list_collections_with_counts(exact=True)
    return CollectionsListResponse(collections=collections)


@app.post("/collections/create", tags=["Qdrant (Database)"])
@timed
async def create_collection(req: CollectionCreateRequest) -> dict:
    """Create Qdrant collection with provided HNSW parameters."""
    store = get_vector_store()
    store.ensure_collection(name=req.name, dim=req.vector_size or DEFAULT_VECTOR_SIZE, m=req.m, ef_construct=req.ef_construct)
    return {"created": True, "name": req.name}


@app.post("/collections/drop", tags=["Qdrant (Database)"])
@timed
async def drop_collection(req: CollectionDropRequest) -> dict:
    """Delete Qdrant collection."""
    store = get_vector_store()
    store.drop_collection(name=req.name, ignore_missing=req.ignore_missing)
    return {"deleted": True, "name": req.name}


@app.post("/documents/upsert", tags=["Qdrant (Database)"])
@timed
async def upsert_documents(req: UpsertRequest) -> dict:
    """Embed and upsert documents into a Qdrant collection."""
    store = get_vector_store()
    embedder = get_embed_client()
    texts = [doc.text for doc in req.documents]
    vectors = embedder.embed_documents(texts)
    if len(vectors) != len(req.documents):
        raise HTTPException(status_code=500, detail="Embedding count mismatch")
    ids = []
    payloads = []
    for doc, _ in zip(req.documents, vectors):
        point_id = doc.id or str(uuid.uuid4())
        ids.append(point_id)
        payloads.append({"text": doc.text, **doc.metadata})
    store.ensure_collection(req.collection, dim=DEFAULT_VECTOR_SIZE)
    store.upsert(name=req.collection, vectors=vectors, payloads=payloads, ids=ids)
    return {"upserted": len(ids)}


@app.get("/history", tags=["Redis (history)"])
@timed
async def list_chat_ids() -> dict:
    """Список всех chat_id в Redis."""
    history = get_history_store()
    return {"chat_ids": history.list_chat_ids()}


@app.get("/history/{chat_id}", tags=["Redis (history)"])
@timed
async def get_chat_history(chat_id: str, limit: int = 50) -> dict:
    """История сообщений для указанного chat_id."""
    history = get_history_store()
    messages = history.get(chat_id, limit=limit)
    return {"chat_id": chat_id, "messages": messages}


@app.delete("/history/{chat_id}", tags=["Redis (history)"])
@timed
async def reset_chat_history(chat_id: str) -> dict:
    """Сброс истории для одного чата."""
    history = get_history_store()
    existed = history.delete(chat_id)
    return {"chat_id": chat_id, "deleted": existed}


@app.delete("/history", tags=["Redis (history)"])
@timed
async def reset_all_history() -> dict:
    """Сброс истории всех чатов в Redis."""
    history = get_history_store()
    deleted = history.delete_all()
    return {"deleted_count": deleted}
