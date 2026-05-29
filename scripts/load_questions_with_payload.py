"""Load open questions from CSV/XLSX into Qdrant."""

import argparse
import logging
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.clients.qdrant_client import VectorStore
from api.clients.triton_client import EmbedClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class Config:
    input_path: str = "lectures/open_questions.xlsx"

    qdrant_url: str = "http://localhost:6333"
    triton_url: str = "http://localhost:8002"

    collection_name: str = "svt_questions"

    embedding_model: str = "multilingual-e5-large"
    tokenizer_name: str = "intfloat/multilingual-e5-large"

    vector_size: int = 1024
    batch_size: int = 32


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class Question:
    text: str
    answer: str

    course: str
    module: str
    topic: str
    subtopic: str

    source: str
    row_idx: int


# ============================================================
# READER
# ============================================================

class QuestionsReader:
    """
    Reads questions from CSV or XLSX.

    Required columns:
        Вопрос
        Ответ
        Course
        Module
        Topic
        Subtopic
    """

    REQUIRED_COLUMNS = {
        "Вопрос",
        "Ответ",
        "Course",
        "Module",
        "Topic",
        "Subtopic",
    }

    def __init__(self, file_path: Path):
        self.file_path = file_path

    @staticmethod
    def clean_text(text: str) -> str:
        text = text.replace("\r", " ")
        text = text.replace("\n", " ")
        return " ".join(text.split()).strip()

    def load_dataframe(self) -> pd.DataFrame:

        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        suffix = self.file_path.suffix.lower()

        if suffix == ".xlsx":
            df = pd.read_excel(self.file_path)

        elif suffix == ".csv":
            df = pd.read_csv(self.file_path)

        else:
            raise ValueError(
                f"Unsupported file format: {suffix}"
            )

        missing = self.REQUIRED_COLUMNS - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        return df

    def iter_questions(self) -> Iterator[Question]:

        df = self.load_dataframe()

        for idx, row in df.iterrows():

            question = row.get("Вопрос")
            answer = row.get("Ответ")

            if pd.isna(question):
                continue

            question = self.clean_text(str(question))

            if not question:
                continue

            answer_text = ""
            if not pd.isna(answer):
                answer_text = self.clean_text(str(answer))

            yield Question(
                text=question,
                answer=answer_text,

                course=self.clean_text(str(row.get("Course", ""))),
                module=self.clean_text(str(row.get("Module", ""))),
                topic=self.clean_text(str(row.get("Topic", ""))),
                subtopic=self.clean_text(str(row.get("Subtopic", ""))),

                source=str(self.file_path),
                row_idx=idx + 2,
            )


# ============================================================
# LOADER
# ============================================================

class QuestionsLoader:

    def __init__(self, config: Config):

        self.config = config

        self.store = VectorStore(
            url=config.qdrant_url
        )

        self.embedder: EmbedClient | None = None

    def load_embedder(self) -> EmbedClient:

        if self.embedder is None:

            logger.info(
                "Loading embedding model: %s",
                self.config.embedding_model
            )

            self.embedder = EmbedClient(
                endpoint=self.config.triton_url,
                model_name=self.config.embedding_model,
                tokenizer_name=self.config.tokenizer_name,
            )

        return self.embedder

    def ensure_collection(
        self,
        recreate: bool = False
    ) -> None:

        collection_name = self.config.collection_name

        collections = [
            item.name
            for item in self.store.client.get_collections().collections
        ]

        exists = collection_name in collections

        if exists and recreate:

            logger.info(
                "Deleting collection: %s",
                collection_name
            )

            self.store.client.delete_collection(
                collection_name
            )

            exists = False

        if not exists:

            logger.info(
                "Creating collection: %s",
                collection_name
            )

            self.store.ensure_collection(
                collection_name,
                dim=self.config.vector_size,
            )

    def upload_batch(
        self,
        batch: list[Question]
    ) -> int:

        if not batch:
            return 0

        embedder = self.load_embedder()

        texts = [
            item.text
            for item in batch
        ]

        vectors = embedder.embed_documents(texts)

        ids = [
            str(uuid.uuid4())
            for _ in batch
        ]

        payloads = []

        for item in batch:

            payloads.append(
                {
                    # Основной текст
                    "text": item.text,

                    # Ответ
                    "answer": item.answer,

                    # Метаданные курса
                    "course": item.course,
                    "module": item.module,
                    "topic": item.topic,
                    "subtopic": item.subtopic,

                    # Служебное
                    "source": item.source,
                    "row_idx": item.row_idx,
                }
            )

        self.store.upsert(
            name=self.config.collection_name,
            vectors=vectors,
            payloads=payloads,
            ids=ids,
        )

        return len(batch)

    def upload(
        self,
        questions: Iterator[Question],
        recreate: bool = False
    ) -> int:

        self.ensure_collection(
            recreate=recreate
        )

        total = 0

        batch: list[Question] = []

        all_questions = list(questions)

        logger.info(
            "Prepared %d questions for upload",
            len(all_questions)
        )

        for question in tqdm(
            all_questions,
            desc="Uploading questions to Qdrant"
        ):

            batch.append(question)

            if len(batch) >= self.config.batch_size:

                total += self.upload_batch(batch)

                batch = []

        if batch:
            total += self.upload_batch(batch)

        logger.info(
            "Uploaded %d questions to '%s'",
            total,
            self.config.collection_name,
        )

        return total


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    defaults = Config()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=defaults.input_path,
        help="Path to XLSX or CSV file"
    )

    parser.add_argument(
        "--model",
        default=os.getenv(
            "TRITON_MODEL",
            defaults.embedding_model
        )
    )

    parser.add_argument(
        "--collection",
        default=defaults.collection_name
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size
    )

    parser.add_argument(
        "--recreate",
        action="store_true"
    )

    parser.add_argument(
        "--qdrant-url",
        default=os.getenv(
            "QDRANT_URL",
            defaults.qdrant_url
        )
    )

    parser.add_argument(
        "--triton-url",
        default=os.getenv(
            "TRITON_HTTP_URL",
            defaults.triton_url
        )
    )

    args = parser.parse_args()

    config = Config(
        input_path=args.input,

        qdrant_url=args.qdrant_url,
        triton_url=args.triton_url,

        collection_name=args.collection,

        embedding_model=args.model,

        batch_size=args.batch_size,
    )

    reader = QuestionsReader(
        Path(config.input_path)
    )

    loader = QuestionsLoader(config)

    loader.upload(
        reader.iter_questions(),
        recreate=args.recreate
    )


if __name__ == "__main__":
    main()