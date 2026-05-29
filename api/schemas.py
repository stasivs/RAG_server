from typing import Annotated, Any, Dict, List, Optional

from pydantic import BaseModel, Field

# Длительность обработки запроса на сервере (секунды). default — заглушка до подстановки в @timed.
RequestDurationSeconds = Annotated[
    float,
    Field(
        default=0.0,
        ge=0,
        description="Время обработки запроса на сервере, с. (в ответе подставляется декоратором timed).",
    ),
]


class CollectionCreateRequest(BaseModel):
    """Request body for creating a Qdrant collection."""
    name: str
    vector_size: int = 1024
    m: int = 16
    ef_construct: int = 200


class CollectionDropRequest(BaseModel):
    """Request body for deleting a Qdrant collection."""
    name: str
    ignore_missing: bool = True


class CollectionInfo(BaseModel):
    """Collection info used for listing."""
    name: str
    points_count: int


class CollectionsListResponse(BaseModel):
    """Response for listing collections."""
    collections: List[CollectionInfo]
    request_duration_s: RequestDurationSeconds


class Document(BaseModel):
    """Single text document with optional id and arbitrary metadata."""
    id: Optional[str] = None
    text: str = Field(...)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UpsertRequest(BaseModel):
    """Batch upsert request for documents into a given collection."""
    collection: str
    documents: List[Document]


class SearchRequest(BaseModel):
    """Vector search request over a collection."""
    collection: str
    query: str
    top_k: int = 5
    filters: Optional[Dict[str, Any]] = None


class SearchResult(BaseModel):
    """Single scored hit from Qdrant."""
    id: str
    score: float
    payload: Dict[str, Any]


class SearchResponse(BaseModel):
    """Wrapper for a list of search results."""
    results: List[SearchResult]
    request_duration_s: RequestDurationSeconds


class ChatHistoryRequest(BaseModel):
    """Chat with history (no vector search). Requires chat_id."""
    chat_id: str
    query: str
    temperature: float = 0.1


class ChatSearchRequest(BaseModel):
    """Query with vector search (no history)."""
    query: str
    collection: str
    top_k: int = 5
    temperature: float = 0.1


class LLMAnswer(BaseModel):
    """Structured LLM answer with separated thinking."""
    role: str = "assistant"
    think: str = ""
    answer: str


class ChatHistoryResponse(BaseModel):
    """Response for chat_history."""
    chat_id: str
    answer: LLMAnswer
    contexts: List[Dict[str, Any]] = []
    request_duration_s: RequestDurationSeconds


class ChatSearchResponse(BaseModel):
    """Response for chat_search."""
    answer: LLMAnswer
    contexts: List[Dict[str, Any]]
    sources: List[str] = []
    request_duration_s: RequestDurationSeconds


class EvaluateAnswerRequest(BaseModel):
    """Request for evaluating a student answer."""
    question: str
    answer: str
    collection: str = "lectures"
    top_k: int = 5
    grading_prompt: Optional[str] = None
    temperature: float = 0.0


class EvaluateAnswerResponse(BaseModel):
    """Structured grading result."""
    recall_score: float
    recall_explanation: str
    precision_score: float
    precision_explanation: str
    final_score: float
    source_texts: List[Dict[str, Any]] = []
    request_duration_s: RequestDurationSeconds


class GenerateEtalonRequest(BaseModel):
    """Request for generating a reference (etalon) answer using RAG."""
    question: str
    collection: str = "lectures"
    top_k: int = 5
    system_prompt: Optional[str] = None
    user_prompt_template: Optional[str] = None
    temperature: float = 0.0


class GenerateEtalonResponse(BaseModel):
    """Response containing reference answer and RAG contexts."""
    etalon_answer: str
    contexts: List[Dict[str, Any]]
    sources: List[str]
    request_duration_s: RequestDurationSeconds


class ChatIdsListResponse(BaseModel):
    """List of all chat_id in history store."""
    chat_ids: List[str]
    request_duration_s: RequestDurationSeconds


class ChatHistoryMessagesResponse(BaseModel):
    """History messages for one chat."""
    chat_id: str
    messages: List[Dict[str, Any]]
    request_duration_s: RequestDurationSeconds
