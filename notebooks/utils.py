import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests
import pandas as pd
from tqdm.auto import tqdm


@dataclass
class ApiConfig:
    base_url: str
    collection: str = "lectures"
    top_k: int = 5


def build_base_dataframe(
    exam_baseline_path: str,
    real_answers_path: str,
) -> pd.DataFrame:
    """Собирает датафрейм с колонками query, answer, etalon_answer, score_recall, score_precision."""
    exam_df = pd.read_excel(exam_baseline_path)
    real_df = pd.read_excel(real_answers_path)

    rows = []
    for i in range(1, 6):
        q_col = f"Вопрос {i}"
        a_col = f"Ответ {i}"
        r_col = f"Оценка полнота {i}"
        p_col = f"Оценка коррект {i}"
        if q_col not in exam_df.columns or a_col not in exam_df.columns:
            continue
        subset = exam_df[[q_col, a_col, r_col, p_col]].copy()
        subset.columns = ["query", "answer", "score_recall", "score_precision"]
        rows.append(subset)

    merged = pd.concat(rows, ignore_index=True)
    merged = merged.dropna(subset=["query", "answer"])

    real_subset = real_df[["Вопрос", "Ответ"]].copy()
    real_subset.rename(columns={"Вопрос": "query", "Ответ": "etalon_answer"}, inplace=True)

    joined = merged.merge(real_subset, on="query", how="left")
    return joined[["query", "answer", "etalon_answer", "score_recall", "score_precision"]]


def generate_llm_etalon_answers(
    df: pd.DataFrame,
    cfg: ApiConfig,
    *,
    system_prompt: Optional[str] = None,
    user_prompt_template: Optional[str] = None,
    show_progress: bool = False,
    max_workers: int = 8,
    timeout: float = 360.0,
    retries: int = 3,
) -> tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """Возвращает датафрейм с llm_etalon_answer и сырые ответы."""
    rows = list(df.iterrows())
    results: Dict[int, Dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _call_generate_etalon,
                cfg,
                int(idx),
                str(row["query"]),
                system_prompt,
                user_prompt_template,
                timeout,
                retries,
            ): int(idx)
            for idx, row in rows
        }

        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(futures))

        for fut in iterator:
            i = futures[fut]
            results[i] = fut.result()

    df = df.copy()
    df["llm_etalon_answer"] = pd.Series({idx: v.get("etalon_answer") for idx, v in results.items()})
    return df, results


def evaluate_answers_with_rag(
    df: pd.DataFrame,
    cfg: ApiConfig,
    *,
    grading_prompt: Optional[str] = None,
    show_progress: bool = False,
    max_workers: int = 8,
    timeout: float = 360.0,
    retries: int = 3,
) -> tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """Возвращает датафрейм без rag-колонок и сырые ответы."""
    rows = list(df.iterrows())
    results: Dict[int, Dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _call_evaluate_answer,
                cfg,
                int(idx),
                str(row["query"]),
                str(row["answer"]),
                grading_prompt,
                timeout,
                retries,
            ): int(idx)
            for idx, row in rows
        }

        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(futures))

        for fut in iterator:
            i = futures[fut]
            results[i] = fut.result()

    df = df.copy()
    return df, results


def _call_generate_etalon(
    cfg: ApiConfig,
    idx: int,
    question: str,
    system_prompt: Optional[str],
    user_prompt_template: Optional[str],
    timeout: float,
    retries: int,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "question": question,
        "collection": cfg.collection,
        "top_k": cfg.top_k,
        "temperature": 0.0,
        "system_prompt": system_prompt,
        "user_prompt_template": user_prompt_template,
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{cfg.base_url}/benchmark/generate_etalon",
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "etalon_answer": data.get("etalon_answer", ""),
                "contexts": data.get("contexts", []),
                "sources": data.get("sources", []),
            }
        except requests.exceptions.Timeout as e:
            last_err = e
            if attempt < retries - 1:
                continue
            break
        except Exception as e:
            last_err = e
            break

    return {
        "etalon_answer": "",
        "contexts": [],
        "sources": [],
        "error": str(last_err) if last_err is not None else "Unknown error",
    }


def _call_evaluate_answer(
    cfg: ApiConfig,
    idx: int,
    question: str,
    answer: str,
    grading_prompt: Optional[str],
    timeout: float,
    retries: int,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "question": question,
        "answer": answer,
        "collection": cfg.collection,
        "top_k": cfg.top_k,
        "temperature": 0.0,
        "grading_prompt": grading_prompt,
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{cfg.base_url}/evaluate_answer",
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.Timeout as e:
            last_err = e
            if attempt < retries - 1:
                continue
            break
        except Exception as e:
            last_err = e
            break

    return {
        "recall_score": None,
        "recall_explanation": "",
        "precision_score": None,
        "precision_explanation": "",
        "final_score": None,
        "source_texts": [],
        "error": str(last_err) if last_err is not None else "Unknown error",
    }
