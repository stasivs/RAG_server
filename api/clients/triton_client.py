"""Client for calling Triton HTTP embedding model with HF tokenization."""

from typing import List, Optional

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException
from transformers import AutoTokenizer
from urllib.parse import urlparse


class EmbedClient:
    """Synchronous embedding client for Triton and Hugging Face tokenizer."""

    @staticmethod
    def _normalize_endpoint(endpoint: str) -> str:
        """Normalize Triton endpoint URL without scheme."""
        ep = (endpoint or "").strip()
        if not ep:
            return ep
        parsed = urlparse(ep)
        if parsed.scheme in ("http", "https"):
            hostport = parsed.netloc
            path = (parsed.path or "").lstrip("/")
            return f"{hostport}/{path}".rstrip("/") if path else hostport
        return ep.rstrip("/")

    def __init__(
        self,
        endpoint: str,
        model_name: str = "multilingual-e5-large",
        tokenizer_name: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        """Initialise HTTP client and tokenizer for the embedding model."""
        normalized = self._normalize_endpoint(endpoint)
        self.endpoint = normalized
        self.client = httpclient.InferenceServerClient(url=normalized)
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name)

    def _encode(self, texts: List[str], max_batch_size: int = 16) -> List[List[float]]:
        """Tokenize texts and call Triton in batches."""
        if not texts:
            return []

        embeddings: List[List[float]] = []
        for i in range(0, len(texts), max_batch_size):
            batch = texts[i : i + max_batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )

            inputs = []
            for key in ("input_ids", "attention_mask"):
                arr = encoded[key].astype(np.int64)
                infer_input = httpclient.InferInput(key, arr.shape, datatype="INT64")
                infer_input.set_data_from_numpy(arr)
                inputs.append(infer_input)

            outputs = [httpclient.InferRequestedOutput("sentence_embedding")]
            result = self.client.infer(model_name=self.model_name, inputs=inputs, outputs=outputs)
            embeddings.extend(result.as_numpy("sentence_embedding").tolist())

        return embeddings

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Encode user queries (prepended with ``query:`` prefix)."""
        return self._encode([f"query: {q}" for q in queries])

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Encode documents for indexing (prepended with ``document:`` prefix)."""
        return self._encode([f"document: {d}" for d in documents])
