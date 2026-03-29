from pathlib import Path

import json
import re
import pandas as pd
import streamlit as st


DEFAULT_CSV = Path(__file__).resolve().parent.parent / "lectures" / "exam_benchmark.csv"

st.set_page_config(
    page_title="Сравнение оценок: преподаватель vs RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; max-width: 1400px; }
    .question-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        color: #fff;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        font-size: 1.05rem;
        border-left: 4px solid #4fc3f7;
    }
    .answer-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .answer-card.student { border-left: 4px solid #6366f1; }
    .answer-card.etalon { border-left: 4px solid #059669; }
    .answer-card.rag { border-left: 4px solid #d97706; }
    .score-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #e2e8f0;
    }
    .score-row:last-child { border-bottom: none; }
    .score-match { color: #059669; font-weight: 600; }
    .score-diff { color: #dc2626; font-weight: 600; }
    .section-title {
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }
    .explanation-box {
        background: #f1f5f9;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        font-size: 0.9rem;
        color: #475569;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_md_table(content: str) -> pd.DataFrame:
    """Парсит Markdown-таблицу в DataFrame (первая строка — заголовки, затем строки)."""
    lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()
    rows = []
    for ln in lines:
        if re.match(r"^[\|\s\-:]+$", ln):
            continue
        cells = [c.strip() for c in ln.split("|")]
        if cells and cells[0] == "" and cells[-1] == "":
            cells = cells[1:-1]
        rows.append(cells)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows[1:], columns=rows[0])


@st.cache_data
def load_benchmark(path: str) -> pd.DataFrame:
    """Загружает бенчмарк из CSV по пути."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.suffix.lower() == ".md":
        with open(path, "r", encoding="utf-8") as f:
            return _load_md_table(f.read())
    return _load_csv(str(path))


def safe_str(val) -> str:
    if pd.isna(val):
        return "—"
    return str(val).strip()


def _parse_sources_json(raw) -> dict:
    """Парсит JSON источников. Значение может быть строка или объект {text, score}."""
    if pd.isna(raw) or not str(raw).strip():
        return {}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        out = {}
        for k, v in data.items():
            if isinstance(v, str):
                out[k] = {"text": v, "score": None}
            elif isinstance(v, dict) and "text" in v:
                out[k] = {"text": v["text"], "score": v.get("score")}
            else:
                out[k] = {"text": str(v), "score": None}
        return out
    except (json.JSONDecodeError, TypeError):
        return {}


def _render_md_block(title: str, body: str) -> None:
    """Заголовок и тело в Markdown."""
    st.markdown(f"**{title}**")
    text = safe_str(body)
    st.markdown(text if text != "—" else "*нет данных*")


def render_row(df: pd.DataFrame, idx: int) -> None:
    """Отрисовка: 1) Вопрос 2) Ответ студента 3) SBS препода/LLM (оценка + ответ) 4) Пояснения 5) Источники."""
    row = df.iloc[idx]
    t_recall = row.get("score_recall")
    t_prec = row.get("score_precision")
    r_recall = row.get("rag_recall")
    r_prec = row.get("rag_precision")

    st.markdown("**Вопрос:**")
    st.markdown(safe_str(row["query"]) if safe_str(row["query"]) != "—" else "*—*")

    _render_md_block("Ответ студента", row["answer"])

    st.markdown("---")
    col_teach, col_llm = st.columns(2)
    with col_teach:
        st.markdown("**Преподаватель**")
        st.markdown(f"**Полнота:** {safe_str(t_recall)}  ·  **Точность:** {safe_str(t_prec)}")
        _render_md_block("Эталонный ответ", row["etalon_answer"])
    with col_llm:
        st.markdown("**LLM (RAG)**")
        st.markdown(f"**Полнота:** {safe_str(r_recall)}  ·  **Точность:** {safe_str(r_prec)}")
        _render_md_block("Эталонный ответ", row["llm_etalon_answer"])
        st.caption("Эталонный ответ не применяется в оценке RAG модели. Он здесь **только для примера**.")

    st.markdown("---")
    st.subheader("Пояснения LLM")
    st.markdown("**Полнота (recall):**")
    st.markdown(safe_str(row.get("rag_recall_explanation")) or "*—*")
    st.markdown("**Точность (precision):**")
    st.markdown(safe_str(row.get("rag_precision_explanation")) or "*—*")

    st.markdown("---")
    st.subheader("Источники")

    rag_sources = _parse_sources_json(row.get("rag_sources_json"))
    etalon_sources = _parse_sources_json(row.get("llm_etalon_sources_json"))

    if etalon_sources:
        with st.expander("Источники для эталонного ответа RAG (llm_etalon_sources)", expanded=False):
            for name, item in sorted(etalon_sources.items()):
                label = f"{name}"
                if item.get("score") is not None:
                    label += f" (score: {item['score']:.4f})"
                with st.expander(label, expanded=False):
                    st.markdown(item["text"])

    if rag_sources:
        with st.expander("Источники для оценки RAG (rag_sources)", expanded=False):
            for name, item in sorted(rag_sources.items()):
                label = f"{name}"
                if item.get("score") is not None:
                    label += f" (score: {item['score']:.4f})"
                with st.expander(label, expanded=False):
                    st.markdown(item["text"])

    if not etalon_sources and not rag_sources:
        st.caption("Нет данных об источниках для этой записи.")


def main():
    st.title("Сравнение выдачи: преподаватель vs RAG")
    st.caption("Навигация по строкам. Тексты в Markdown, источники внизу.")

    try:
        df = load_benchmark(str(DEFAULT_CSV))
    except FileNotFoundError as e:
        st.error(str(e))
        return

    n = len(df)
    if n == 0:
        st.error("В файле нет строк.")
        return

    if "benchmark_idx" not in st.session_state:
        st.session_state.benchmark_idx = 0
    if "benchmark_idx_text" not in st.session_state:
        st.session_state.benchmark_idx_text = str(st.session_state.benchmark_idx)

    def _sync_idx_text() -> None:
        st.session_state.benchmark_idx_text = str(st.session_state.benchmark_idx)

    def _go_prev() -> None:
        st.session_state.benchmark_idx = max(0, int(st.session_state.benchmark_idx) - 1)
        _sync_idx_text()

    def _go_next() -> None:
        st.session_state.benchmark_idx = min(n - 1, int(st.session_state.benchmark_idx) + 1)
        _sync_idx_text()

    def _on_idx_text_change() -> None:
        raw_idx = (st.session_state.get("benchmark_idx_text") or "").strip()
        if raw_idx.isdigit():
            new_idx = max(0, min(n - 1, int(raw_idx)))
            st.session_state.benchmark_idx = new_idx
            _sync_idx_text()

    _, col_center, _ = st.columns([1, 2, 1])
    with col_center:
        st.markdown("**Индекс запроса (q_idx)**")
        col_prev, col_input, col_next = st.columns([1, 3, 1])

        with col_prev:
            st.button("←", use_container_width=True, on_click=_go_prev)

        with col_input:
            st.text_input(
                label="",
                key="benchmark_idx_text",
                label_visibility="collapsed",
                placeholder=f"0..{n - 1}",
                on_change=_on_idx_text_change,
            )

        with col_next:
            st.button("→", use_container_width=True, on_click=_go_next)

    idx = st.session_state.benchmark_idx

    st.markdown("---")
    render_row(df, idx)


if __name__ == "__main__":
    # streamlit run notebooks/SBS.py
    main()
    