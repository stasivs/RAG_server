"""Load questions from Excel column C into Qdrant collection."""

import argparse
import logging
import os
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm
from openpyxl import load_workbook

from api.clients.qdrant_client import VectorStore
from api.clients.triton_client import EmbedClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Config:
    input_path: str = "lectures/real_answers.xlsx"
    qdrant_url: str = "http://localhost:6333"
    triton_url: str = "http://localhost:8002"
    collection_name: str = "questions"
    embedding_model: str = "multilingual-e5-large"
    tokenizer_name: str = "intfloat/multilingual-e5-large"
    vector_size: int = 1024
    batch_size: int = 32


@dataclass
class Question:
    text: str
    row_idx: int
    source: str


class XlsxQuestionReader:
    """Read question texts from column C in the first worksheet."""

    def __init__(self, xlsx_path: Path):
        self.xlsx_path = xlsx_path

    @staticmethod
    def _clean_question_text(text: str) -> str:
        # Remove junk markdown lines like: [images-52.png](/user_uploads/...)
        cleaned = re.sub(r"(?m)^\s*\[[^\]]*images-[^\]]*\]\([^)]+\)\s*$", "", text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def iter_questions(self) -> Iterator[Question]:
        if not self.xlsx_path.exists():
            raise FileNotFoundError(f"File not found: {self.xlsx_path}")

        workbook = load_workbook(self.xlsx_path, read_only=True, data_only=True)
        try:
            sheet = workbook.worksheets[0]
            for row_idx, row in enumerate(
                sheet.iter_rows(min_row=2, min_col=3, max_col=3, values_only=True),
                start=2,
            ):
                question_text = row[0]
                if question_text is None:
                    continue

                text = self._clean_question_text(str(question_text))
                if not text:
                    continue

                yield Question(text=text, row_idx=row_idx, source=str(self.xlsx_path))
        finally:
            workbook.close()


class QuestionsLoader:
    def __init__(self, config: Config):
        self.config = config
        self.store = VectorStore(url=config.qdrant_url)
        self.embedder: EmbedClient | None = None

    def load_embedder(self) -> EmbedClient:
        if self.embedder is None:
            logger.info("Loading embedding model: %s", self.config.embedding_model)
            self.embedder = EmbedClient(
                endpoint=self.config.triton_url,
                model_name=self.config.embedding_model,
                tokenizer_name=self.config.tokenizer_name,
            )
        return self.embedder

    def ensure_collection(self, recreate: bool = False) -> None:
        collection_name = self.config.collection_name
        collections = [item.name for item in self.store.client.get_collections().collections]
        exists = collection_name in collections

        if exists and recreate:
            logger.info("Deleting collection: %s", collection_name)
            self.store.client.delete_collection(collection_name)
            exists = False

        if not exists:
            logger.info("Creating collection: %s", collection_name)
            self.store.ensure_collection(collection_name, dim=self.config.vector_size)

    def upload_batch(self, batch: list[Question]) -> int:
        if not batch:
            return 0

        embedder = self.load_embedder()
        texts = [item.text for item in batch]
        vectors = embedder.embed_documents(texts)
        ids = [str(uuid.uuid4()) for _ in batch]
        payloads = [
            {
                "text": item.text,
                "row_idx": item.row_idx,
                "source": item.source,
            }
            for item in batch
        ]

        self.store.upsert(
            name=self.config.collection_name,
            vectors=vectors,
            payloads=payloads,
            ids=ids,
        )
        return len(batch)

    def upload(self, questions: Iterator[Question], recreate: bool = False) -> int:
        self.ensure_collection(recreate=recreate)

        total = 0
        batch: list[Question] = []
        all_questions = list(questions)
        logger.info("Prepared %d questions for upload", len(all_questions))

        for question in tqdm(all_questions, desc="Uploading questions to Qdrant"):
            batch.append(question)
            if len(batch) >= self.config.batch_size:
                total += self.upload_batch(batch)
                batch = []

        if batch:
            total += self.upload_batch(batch)

        logger.info("Uploaded %d questions to '%s'", total, self.config.collection_name)
        return total


def main() -> None:
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=defaults.input_path)
    parser.add_argument("--model", default=os.getenv("TRITON_MODEL", defaults.embedding_model))
    parser.add_argument("--collection", default=defaults.collection_name)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", defaults.qdrant_url))
    parser.add_argument("--triton-url", default=os.getenv("TRITON_HTTP_URL", defaults.triton_url))
    args = parser.parse_args()

    config = Config(
        input_path=args.input,
        qdrant_url=args.qdrant_url,
        triton_url=args.triton_url,
        collection_name=args.collection,
        embedding_model=args.model,
        batch_size=args.batch_size,
    )

    reader = XlsxQuestionReader(Path(config.input_path))
    loader = QuestionsLoader(config)
    loader.upload(reader.iter_questions(), recreate=args.recreate)


if __name__ == "__main__":
    main()
