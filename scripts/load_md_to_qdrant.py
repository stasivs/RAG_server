"""Loader that chunks markdown files and uploads them to Qdrant."""

import argparse
import re
import uuid
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Iterator
import numpy as np

from tqdm import tqdm

from api.clients.triton_client import EmbedClient
from api.clients.qdrant_client import VectorStore
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Параметры загрузки в Qdrant."""

    input_path: str = "app/data/lectures_all.md"
    qdrant_url: str = "http://localhost:6333"
    triton_url: str = "http://localhost:8002"
    collection_name: str = "lectures"
    embedding_model: str = "multilingual-e5-large"
    tokenizer_name: str = "intfloat/multilingual-e5-large"
    vector_size: int = 1024
    chunk_size: int = 1500
    chunk_overlap: int = 300
    min_chunk_length: int = 200
    batch_size: int = 32


@dataclass
class Chunk:
    """Один текстовый чанк, подготовленный к отправке в Qdrant."""

    text: str
    source: str
    chunk_idx: int


class MarkdownParser:
    def __init__(self, config: Config, root: Path | None = None):
        """Разбирает markdown-файлы, режет их на чанки и запоминает корень."""
        self.config = config
        self.root = root
        self.embedder: EmbedClient | None = None

    def load_embedder(self) -> EmbedClient:
        if self.embedder is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self.embedder = EmbedClient(
                endpoint=self.config.triton_url,
                model_name=self.config.embedding_model,
                tokenizer_name=self.config.tokenizer_name,
            )
        return self.embedder

    def clean_text(self, text: str) -> str:
        """Очищает markdown: убирает картинки, ссылки и лишние переносы."""
        t = text.replace("\r", "\n")
        lines = []
        for line in t.splitlines():
            stripped = line.strip()
            if stripped.startswith("SOURCE:"):
                continue
            if stripped and set(stripped) == {"="}:
                continue
            lines.append(line)

        t = "\n".join(lines)
        t = re.sub(r"-\s*\n", "", t)
        t = re.sub(r"!\[.*?\]\(.*?\)", "", t)
        t = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", t)
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()

    def split_paragraphs_with_spans(self, text: str) -> list[tuple[str, int, int]]:
        paras = []
        last = 0

        for match in re.finditer(r"\n\s*\n+", text):
            raw = text[last:match.start()]
            if raw.strip():
                start = last + len(raw) - len(raw.lstrip())
                end = last + len(raw.rstrip())
                paras.append((raw.strip(), start, end))
            last = match.end()

        raw = text[last:]
        if raw.strip():
            start = last + len(raw) - len(raw.lstrip())
            end = last + len(raw.rstrip())
            paras.append((raw.strip(), start, end))

        return paras

    def cosine(self, a: list[float], b: list[float]) -> float:
        v1 = np.asarray(a, dtype=np.float32)
        v2 = np.asarray(b, dtype=np.float32)

        norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm_product == 0.0:
            return 0.0

        return float(np.dot(v1, v2) / norm_product)

    def chunk_text(self, text: str) -> list[tuple[str, int, int]]:
        """Семантический чанкинг текста на фрагменты."""
        embedder = self.load_embedder()
        if not text:
            return []

        paras = self.split_paragraphs_with_spans(text)
        if not paras:
            return []

        para_texts = [p[0] for p in paras]


        vectors: list[list[float]] = []
        bs = max(1, self.config.batch_size)
        for i in range(0, len(para_texts), bs):
            batch = para_texts[i: i + bs]
            if hasattr(embedder, "embed_passages"):
                vecs = embedder.embed_passages(batch)  # type: ignore[attr-defined]
            else:
                vecs = embedder.embed_documents(batch)
            vectors.extend(vecs)


        threshold = 0.78
        breaks = [False] * len(paras)
        breaks[0] = True

        for i in range(1, len(paras)):
            sim = self.cosine(vectors[i - 1], vectors[i])
            if sim < threshold:
                breaks[i] = True


        out: list[tuple[str, int, int]] = []
        current_indices: list[int] = []
        current_len = 0

        def flush_current() -> None:
            nonlocal current_indices, current_len
            if not current_indices:
                return
            start = paras[current_indices[0]][1]
            end = paras[current_indices[-1]][2]
            chunk = "\n\n".join(paras[j][0] for j in current_indices).strip()
            if len(chunk) >= self.config.min_chunk_length:
                out.append((chunk, start, end))
            current_indices = []
            current_len = 0

        for i, (p_text, p_start, p_end) in enumerate(paras):
            if breaks[i] and current_indices:
                flush_current()

            p_len = len(p_text)


            if p_len > self.config.chunk_size:
                flush_current()
                step = self.config.chunk_size
                for s in range(0, p_len, step):
                    e = min(s + self.config.chunk_size, p_len)
                    piece = p_text[s:e].strip()
                    if len(piece) >= self.config.min_chunk_length:
                        out.append((piece, p_start + s, p_start + e))
                continue


            extra = (2 if current_indices else 0)
            if current_len + extra + p_len <= self.config.chunk_size:
                current_indices.append(i)
                current_len += extra + p_len
            else:
                flush_current()
                current_indices = [i]
                current_len = p_len

        flush_current()
        return out

    def parse_file(self, file_path: Path) -> Iterator[Chunk]:
        """Читает файл и возвращает последовательность чанков."""
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return

        logger.info(f"Reading: {file_path}")
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        clean = self.clean_text(text)

        if not clean:
            logger.warning("Empty file after cleaning")
            return

        chunks = self.chunk_text(clean)
        logger.info(f"Created {len(chunks)} chunks")

        if self.root is not None:
            try:
                source_path = file_path.relative_to(self.root)
            except ValueError:
                source_path = file_path
        else:
            source_path = file_path

        for idx, (chunk_text, _, _) in enumerate(chunks):
            yield Chunk(
                text=chunk_text,
                source=str(source_path),
                chunk_idx=idx,
            )


class QdrantLoader:
    def __init__(self, config: Config):
        """Обёртка над VectorStore для батчевой загрузки чанков."""
        self.config = config
        self.client = VectorStore(url=config.qdrant_url)
        self.embedder: EmbedClient | None = None

    def load_embedder(self) -> EmbedClient:
        if self.embedder is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self.embedder = EmbedClient(
                endpoint=self.config.triton_url,
                model_name=self.config.embedding_model,
                tokenizer_name=self.config.tokenizer_name,
            )
        return self.embedder

    def ensure_collection(self, recreate: bool = False) -> None:
        collection_name = self.config.collection_name
        collections = [c.name for c in self.client.client.get_collections().collections]
        exists = collection_name in collections

        if exists and recreate:
            logger.info(f"Deleting collection: {collection_name}")
            self.client.client.delete_collection(collection_name)
            exists = False

        if not exists:
            logger.info(f"Creating collection: {collection_name}")
            self.client.ensure_collection(collection_name, dim=self.config.vector_size)

    def upload_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        embedder = self.load_embedder()
        texts = [c.text for c in chunks]
        embeddings = embedder.embed_documents(texts)

        ids = [str(uuid.uuid4()) for _ in chunks]
        payloads = [
            {
                "text": chunk.text,
                "source": chunk.source,
                "chunk_idx": chunk.chunk_idx,
            }
            for chunk in chunks
        ]

        self.client.upsert(
            name=self.config.collection_name,
            vectors=embeddings,
            payloads=payloads,
            ids=ids,
        )
        return len(chunks)

    def load_from_iterator(self, chunk_iter: Iterator[Chunk], recreate: bool = False) -> int:
        """Загружает все чанки из итератора в Qdrant батчами."""
        self.ensure_collection(recreate=recreate)

        batch: list[Chunk] = []
        total = 0
        chunks_list = list(chunk_iter)

        for chunk in tqdm(chunks_list, desc="Uploading to Qdrant"):
            batch.append(chunk)
            if len(batch) >= self.config.batch_size:
                total += self.upload_chunks(batch)
                batch = []

        if batch:
            total += self.upload_chunks(batch)

        logger.info(f"Uploaded {total} chunks to '{self.config.collection_name}'")
        return total


def main():
    """CLI-вход: читает аргументы, подготавливает чанки и грузит их в Qdrant."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="app/data/lectures_all.md",
        help="Путь до файла .md или директории, внутри которой искать все .md файлы",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("TRITON_MODEL", "e5"),
    )
    parser.add_argument("--collection", default="lectures")
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--chunk-overlap", type=int, default=600)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--triton-url", default=os.getenv("TRITON_HTTP_URL", "localhost:8002"))
    args = parser.parse_args()

    config = Config(
        input_path=args.input,
        qdrant_url=args.qdrant_url,
        triton_url=args.triton_url,
        collection_name=args.collection,
        embedding_model=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
    )

    input_path = Path(config.input_path)
    root_for_sources: Path | None = input_path if input_path.is_dir() else input_path.parent

    md_parser = MarkdownParser(config, root=root_for_sources)
    qdrant_loader = QdrantLoader(config)

    if input_path.is_dir():
        md_files = sorted(p for p in input_path.rglob("*.md") if p.is_file())
        if not md_files:
            logger.error(f"No markdown files found under directory: {input_path}")
            return

        logger.info(f"Found {len(md_files)} markdown files under {input_path}")

        def iter_all_chunks() -> Iterator[Chunk]:
            for md_path in md_files:
                yield from md_parser.parse_file(md_path)

        chunks_iter = iter_all_chunks()
    else:
        chunks_iter = md_parser.parse_file(input_path)

    qdrant_loader.load_from_iterator(chunks_iter, recreate=args.recreate)


if __name__ == "__main__":
    main()