from __future__ import annotations

import hashlib
from html import escape
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

from rag_assistant.data import DatasetResult, load_dataset
from rag_assistant.llm import FALLBACK_ANSWER, answer_question
from rag_assistant.vector_store import DEFAULT_EMBEDDING_MODEL, FaissDatasetIndex


st.set_page_config(
    page_title="Lattice — Dataset AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="auto",
)


def initialize_state() -> None:
    defaults: dict[str, Any] = {
        "theme": "dark",
        "page": "Chat",
        "chats": [],
        "active_chat_id": None,
        "dataset": None,
        "dataset_digest": None,
        "upload_version": 0,
        "chat_clear_version": 0,
        "vector_index": None,
        "index_status": "empty",
        "query_log": [],
        "feedback": {},
        "top_k": 5,
        "similarity_threshold": 0.25,
        "temperature": 0.0,
        "provider": "Groq",
        "llm_model": "llama-3.3-70b-versatile",
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "evaluation_results": None,
        "chat_title": "New conversation",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state.chats:
        create_chat()
    if not st.session_state.active_chat_id:
        st.session_state.active_chat_id = st.session_state.chats[-1]["id"]


def create_chat() -> None:
    chat = {
        "id": str(uuid.uuid4()),
        "title": "New conversation",
        "messages": [],
    }
    st.session_state.chats.append(chat)
    st.session_state.active_chat_id = chat["id"]


def active_chat() -> dict[str, Any]:
    return next(
        chat
        for chat in st.session_state.chats
        if chat["id"] == st.session_state.active_chat_id
    )


def inject_styles() -> None:
    css = (ROOT / "styles.css").read_text(encoding="utf-8")
    if st.session_state.theme == "light":
        css += (
            "\n.stApp { color-scheme: light; --page: #f5f7fb; "
            "--surface: rgba(255,255,255,.9); --surface-raised: #fff; "
            "--surface-soft: rgba(255,255,255,.76); --line: rgba(46,61,93,.12); "
            "--text: #182033; --muted: #64708a; --accent: #565de0; "
            "--accent-strong: #454bc5; --cyan: #177d99; --success: #16835d; "
            "--shadow: 0 16px 42px rgba(42,57,91,.08); "
            "background: radial-gradient(ellipse at 68% 0%, rgba(109,117,226,.12), "
            "transparent 35rem), #f5f7fb; }\n"
            '[data-testid="stSidebar"] { background: rgba(250,251,254,.92); }\n'
            ".hero-panel { background: linear-gradient(125deg,#fff,#f2f4ff); }\n"
        )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def provider_ready(provider: str) -> bool:
    if provider == "Groq":
        return bool(os.getenv("GROQ_API_KEY"))
    if provider == "Hugging Face":
        return bool(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    endpoint = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        from urllib.request import urlopen

        with urlopen(f"{endpoint}/api/version", timeout=1):
            return True
    except OSError:
        return False


def run_question(question: str, replace_message: int | None = None) -> None:
    chat = active_chat()
    if not question.strip():
        return
    if replace_message is None:
        chat["messages"].append({"role": "user", "content": question})
        if chat["title"] == "New conversation":
            chat["title"] = question[:42] + ("…" if len(question) > 42 else "")

    sources: list[dict[str, Any]] = []
    retrieval_seconds = 0.0
    answer = FALLBACK_ANSWER
    error: str | None = None
    index = st.session_state.vector_index
    if index is None:
        error = "Upload and index a dataset before asking questions."
    elif index.model_name != st.session_state.embedding_model:
        error = "The embedding model changed. Re-index the dataset in Model Settings first."
    else:
        try:
            started = time.perf_counter()
            sources, _ = index.search(
                question,
                top_k=st.session_state.top_k,
                threshold=st.session_state.similarity_threshold,
            )
            retrieval_seconds = time.perf_counter() - started
            if sources:
                answer = answer_question(
                    question=question,
                    sources=sources,
                    provider=st.session_state.provider,
                    model=st.session_state.llm_model,
                    temperature=st.session_state.temperature,
                )
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            answer = "I couldn't complete that request. Check Model Settings and try again."

    message = {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "question": question,
        "retrieval_seconds": retrieval_seconds,
        "error": error,
    }
    if replace_message is None:
        chat["messages"].append(message)
    else:
        chat["messages"][replace_message] = message
    st.session_state.query_log.append(
        {
            "question": question,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "retrieval_seconds": retrieval_seconds,
            "source_count": len(sources),
            "provider": st.session_state.provider,
            "error": error,
        }
    )


def render_sources(sources: list[dict[str, Any]], message_key: str) -> None:
    with st.expander(f"Sources · {len(sources)} retrieved record(s)"):
        if not sources:
            st.caption("No dataset records met the configured similarity threshold.")
            return
        for source in sources:
            st.markdown(
                f"**{source['source_id']}** · cosine similarity "
                f"`{source['similarity']:.3f}`"
            )
            st.markdown(source["text"])
            st.divider()


def render_message(message: dict[str, Any], index: int, chat_id: str) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            return
        st.markdown(message["content"])
        if message.get("error"):
            st.warning(message["error"])
        render_sources(message.get("sources", []), f"{chat_id}-{index}")
        with st.expander("Copy response"):
            st.code(message["content"], language=None)
        buttons = st.columns([1, 1, 6])
        if buttons[0].button("Helpful", key=f"up-{chat_id}-{index}"):
            st.session_state.feedback[f"{chat_id}-{index}"] = "helpful"
            st.toast("Thanks for the feedback.")
        if buttons[1].button("Not helpful", key=f"down-{chat_id}-{index}"):
            st.session_state.feedback[f"{chat_id}-{index}"] = "not helpful"
            st.toast("Thanks — we'll use that feedback.")
        if message.get("question") and buttons[2].button(
            "Regenerate", key=f"regen-{chat_id}-{index}"
        ):
            with st.spinner("Retrieving records and generating a grounded answer…"):
                run_question(message["question"], replace_message=index)
            st.rerun()


def chat_page() -> None:
    chat = active_chat()
    if not chat["messages"]:
        dataset_ready = (
            st.session_state.vector_index is not None
            and st.session_state.vector_index.model_name
            == st.session_state.embedding_model
        )
        st.markdown(
            """
            <section class="hero-panel">
              <div class="eyebrow">Your dataset workspace</div>
              <h1>Answers, grounded in<br>your data.</h1>
              <p>Ask natural-language questions about an indexed CSV or JSON dataset.
              Every answer is paired with the records and similarity scores that informed it.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### A few ways to get started")
        prompts = [
            "Summarize what is in this dataset",
            "What patterns or differences stand out?",
            "Which records best answer my question?",
        ]
        cols = st.columns(3)
        for col, prompt in zip(cols, prompts):
            if col.button(prompt, key=f"prompt-{prompt}", disabled=not dataset_ready):
                with st.spinner("Searching indexed records and drafting a grounded response…"):
                    run_question(prompt)
                st.rerun()
        if st.session_state.vector_index is None:
            st.info("Start by opening **Dataset Explorer** and uploading a CSV or JSON file.")
        elif not dataset_ready:
            st.warning("The embedding model changed. Re-index the dataset in Model Settings to continue.")
    else:
        if (
            st.session_state.vector_index is not None
            and st.session_state.vector_index.model_name
            != st.session_state.embedding_model
        ):
            st.warning("The embedding model changed. Re-index the dataset in Model Settings to continue.")
        for index, message in enumerate(chat["messages"]):
            render_message(message, index, chat["id"])

    prompt = st.chat_input(
        "Ask a question about your indexed dataset…",
        disabled=st.session_state.vector_index is None,
    )
    if prompt:
        with st.spinner("Retrieving relevant records and drafting a grounded response…"):
            run_question(prompt)
        st.rerun()


def _index_uploaded_dataset(uploaded: Any) -> None:
    contents = uploaded.getvalue()
    digest = hashlib.sha256(contents).hexdigest()
    if digest == st.session_state.dataset_digest:
        return
    st.session_state.vector_index = None
    st.session_state.dataset = None
    st.session_state.index_status = "processing"
    st.session_state.dataset_digest = digest
    st.session_state.evaluation_results = None
    try:
        with st.status("Preparing dataset and semantic index…", expanded=True) as status:
            result: DatasetResult = load_dataset(contents, uploaded.name)
            st.write(f"Parsed {result.stats['records_read']} records.")
            st.write("Removed empty and duplicate rows; keeping original source IDs.")
            st.write(f"Generating embeddings with `{st.session_state.embedding_model}`…")
            index = FaissDatasetIndex(
                result.documents, model_name=st.session_state.embedding_model
            )
            st.write("Added actual record embeddings to a FAISS cosine-similarity index.")
            status.update(label="Dataset indexed and ready.", state="complete")
        st.session_state.dataset = {
            "name": uploaded.name,
            "format": uploaded.name.rsplit(".", 1)[-1].upper(),
            "frame": result.frame,
            "documents": result.documents,
            "stats": result.stats,
        }
        st.session_state.vector_index = index
        st.session_state.index_status = "indexed"
        st.toast("Dataset indexed successfully.")
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        st.session_state.index_status = "error"
        st.session_state.dataset_digest = None
        st.error(f"Could not process this dataset: {exc}")


def dataset_page() -> None:
    st.markdown('<div class="eyebrow">Workspace / Data</div>', unsafe_allow_html=True)
    st.title("Dataset Explorer")
    st.write("Upload tabular data to clean it, generate embeddings, and build a searchable index.")
    uploaded = st.file_uploader(
        "Drop a CSV or JSON file here",
        type=["csv", "json"],
        help="Rows are embedded locally using Sentence Transformers and indexed in FAISS.",
        key=f"dataset_upload_{st.session_state.upload_version}",
    )
    if uploaded is not None:
        _index_uploaded_dataset(uploaded)

    dataset = st.session_state.dataset
    if not dataset:
        st.markdown(
            '<div class="glass-card"><strong>Nothing indexed yet</strong><br>'
            '<span>Upload your own file or download the sample to explore the workflow. '
            'The sample is provided as a file, not silently loaded as user data.</span></div>',
            unsafe_allow_html=True,
        )
        sample_path = ROOT / "data" / "sample_dataset.csv"
        st.download_button(
            "Download sample CSV",
            data=sample_path.read_bytes(),
            file_name="sample_dataset.csv",
            mime="text/csv",
        )
        return

    stats = dataset["stats"]
    a, b, c, d = st.columns(4)
    a.metric("Records read", stats["records_read"])
    b.metric("Valid records", stats["valid_records"])
    c.metric("Invalid / empty rows", stats["empty_records"])
    d.metric("Duplicates removed", stats["duplicate_records"])
    st.caption(f"{len(dataset['documents'])} searchable chunks indexed.")
    index_is_current = (
        st.session_state.vector_index.model_name == st.session_state.embedding_model
    )
    index_label = (
        "Loaded · embedded · FAISS indexed"
        if index_is_current
        else f"Index uses {st.session_state.vector_index.model_name} · re-index required"
    )
    st.markdown(
        f'<span class="status-pill"><span class="status-dot"></span>'
        f'{escape(index_label)}</span> &nbsp; '
        f'**{escape(dataset["name"])}** · {escape(dataset["format"])} · '
        f'{escape(st.session_state.vector_index.model_name)}',
        unsafe_allow_html=True,
    )
    st.progress(100, text="Index is built" if index_is_current else "Re-index required")
    missing = stats["missing_by_column"]
    st.markdown("#### Data quality")
    st.write(
        "Missing values by column: "
        + (
            ", ".join(f"`{column}`: {count}" for column, count in missing.items())
            if missing
            else "None detected."
        )
    )
    st.markdown("#### Records")
    search = st.text_input("Search preview", placeholder="Filter visible rows…")
    frame = dataset["frame"]
    if search:
        mask = frame.astype(str).apply(
            lambda column: column.str.contains(search, case=False, na=False)
        ).any(axis=1)
        frame = frame.loc[mask]
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption(
        f"Showing {len(frame)} of {stats['valid_records']} indexed records. "
        "Source IDs preserve their original file row/record positions."
    )
    st.markdown("#### Column information")
    details = [
        {
            "Column": column,
            "Non-missing values": int(dataset["frame"][column].notna().sum()),
            "Missing values": int(dataset["frame"][column].isna().sum()),
            "Data type": str(dataset["frame"][column].dtype),
        }
        for column in dataset["frame"].columns
        if column != "Source"
    ]
    st.dataframe(pd.DataFrame(details), hide_index=True, use_container_width=True)
    confirm_key = f"confirm_clear_{st.session_state.upload_version}"
    if st.checkbox("I understand this clears the indexed dataset", key=confirm_key):
        if st.button("Clear dataset and index", type="secondary"):
            st.session_state.dataset = None
            st.session_state.dataset_digest = None
            st.session_state.vector_index = None
            st.session_state.index_status = "empty"
            st.session_state.upload_version += 1
            st.rerun()


def analytics_page() -> None:
    st.markdown('<div class="eyebrow">Workspace / Insights</div>', unsafe_allow_html=True)
    st.title("Retrieval analytics")
    dataset = st.session_state.dataset
    log = st.session_state.query_log
    retrievals = [entry["retrieval_seconds"] for entry in log]
    average_ms = (sum(retrievals) / len(retrievals) * 1000) if retrievals else None
    first, second, third, fourth = st.columns(4)
    first.metric("Dataset records", dataset["stats"]["valid_records"] if dataset else "—")
    second.metric("Indexed chunks", len(dataset["documents"]) if dataset else "—")
    third.metric("Questions asked", len(log))
    fourth.metric("Avg. retrieval time", f"{average_ms:.1f} ms" if average_ms is not None else "—")

    st.markdown("#### Retrieval configuration")
    index = st.session_state.vector_index
    embedding = escape(
        index.model_name if index else st.session_state.embedding_model
    )
    vector_status = (
        "Online · FAISS"
        if index and index.model_name == st.session_state.embedding_model
        else "Index stale · re-index required"
        if index
        else "Not indexed"
    )
    llm_status = (
        f"{st.session_state.provider} · {escape(st.session_state.llm_model)} · ready"
        if provider_ready(st.session_state.provider)
        else f"{st.session_state.provider} · credentials or service unavailable"
    )
    left, right = st.columns(2)
    with left:
        st.markdown(f'<div class="glass-card"><b>Embedding model</b><br>{embedding}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="glass-card"><b>Vector database</b><br>{vector_status}</div>', unsafe_allow_html=True)
    with right:
        st.markdown(f'<div class="glass-card"><b>LLM provider</b><br>{llm_status}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="glass-card"><b>Retrieval settings</b><br>'
            f'Top-K {st.session_state.top_k} · threshold '
            f'{st.session_state.similarity_threshold:.2f}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Recent questions")
    if not log:
        st.info("No questions have been asked in this session yet.")
        return
    history = pd.DataFrame(log[-50:]).iloc[::-1]
    chart = pd.DataFrame(
        {
            "Question": [f"Q{index + 1}" for index in range(len(log))],
            "Retrieval (ms)": [entry["retrieval_seconds"] * 1000 for entry in log],
        }
    ).set_index("Question")
    st.bar_chart(chart, color="#858afa")
    st.dataframe(
        history.rename(
            columns={
                "timestamp": "Time (UTC)",
                "question": "Question",
                "retrieval_seconds": "Retrieval seconds",
                "source_count": "Sources",
                "provider": "Provider",
                "error": "Error",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def settings_page() -> None:
    st.markdown('<div class="eyebrow">Workspace / Configuration</div>', unsafe_allow_html=True)
    st.title("Model settings")
    st.write("Choose the language model and retrieval settings. Credentials stay in environment variables.")
    providers = ["Groq", "Ollama", "Hugging Face"]
    defaults = {
        "Groq": "llama-3.3-70b-versatile",
        "Ollama": "llama3.2",
        "Hugging Face": "Qwen/Qwen2.5-72B-Instruct",
    }
    previous_provider = st.session_state.provider
    provider = st.selectbox(
        "LLM provider",
        providers,
        index=providers.index(st.session_state.provider),
        key="provider_setting",
    )
    if provider != previous_provider:
        st.session_state.llm_model = defaults[provider]
    st.session_state.provider = provider
    model = st.text_input(
        "Model identifier",
        value=st.session_state.llm_model,
        help="Use a model available to the selected provider.",
        key=f"model-{provider}",
    )
    st.session_state.llm_model = model.strip()
    key_names = {
        "Groq": "GROQ_API_KEY",
        "Ollama": "Ollama service",
        "Hugging Face": "HUGGINGFACEHUB_API_TOKEN",
    }
    ready = provider_ready(provider)
    st.markdown(
        f'<span class="status-pill"><span class="status-dot" '
        f'style="background:{"var(--success)" if ready else "#d7a55b"}"></span>'
        f'{key_names[provider]} · {"available" if ready else "not configured"}</span>',
        unsafe_allow_html=True,
    )
    if not ready and provider != "Ollama":
        st.info(f"Set `{key_names[provider]}` in `.env`, then restart the app. The key is never entered or displayed here.")
    elif provider == "Ollama" and not ready:
        st.warning("The Ollama service did not respond. Start it and verify OLLAMA_BASE_URL.")
    if provider == "Ollama":
        st.caption(
            "Ollama is called at OLLAMA_BASE_URL (default http://localhost:11434). "
            "The selected model must already be available there."
        )

    st.markdown("#### Retrieval")
    st.session_state.top_k = st.slider(
        "Records to retrieve (Top-K)", min_value=1, max_value=20,
        value=int(st.session_state.top_k),
    )
    st.session_state.similarity_threshold = st.slider(
        "Minimum cosine similarity",
        min_value=-0.1,
        max_value=0.9,
        value=float(st.session_state.similarity_threshold),
        step=0.01,
        help="Only actual FAISS cosine scores at or above this threshold are sent to the LLM.",
    )
    st.session_state.temperature = st.slider(
        "Response temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.temperature),
        step=0.05,
        help="Lower values encourage more consistent answers.",
    )
    st.markdown("#### Embedding model")
    embedding_options = [
        DEFAULT_EMBEDDING_MODEL,
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    ]
    if st.session_state.embedding_model not in embedding_options:
        embedding_options.insert(0, st.session_state.embedding_model)
    st.session_state.embedding_model = st.selectbox(
        "Sentence Transformer",
        embedding_options,
        index=embedding_options.index(st.session_state.embedding_model),
    )
    st.caption("Changing this selection requires rebuilding the current dataset index.")
    index = st.session_state.vector_index
    if (
        st.session_state.dataset
        and index
        and index.model_name != st.session_state.embedding_model
    ):
        st.warning(
            f"The current dataset index uses `{index.model_name}`. "
            "Re-index it to use the selected model."
        )
        if st.button("Re-index dataset with selected model", type="primary"):
            try:
                with st.spinner("Generating embeddings and rebuilding the FAISS index…"):
                    rebuilt = FaissDatasetIndex(
                        st.session_state.dataset["documents"],
                        model_name=st.session_state.embedding_model,
                    )
                st.session_state.vector_index = rebuilt
                st.toast("Dataset re-indexed with the selected model.")
                st.rerun()
            except (ValueError, RuntimeError, OSError, ImportError) as exc:
                st.error(f"Could not rebuild the index: {exc}")


def evaluation_page() -> None:
    st.markdown('<div class="eyebrow">Workspace / Quality</div>', unsafe_allow_html=True)
    st.title("Evaluation dashboard")
    st.write(
        "Ten evaluation prompts are provided against the bundled sample catalog. "
        "Run them against your currently indexed dataset and configured real LLM to record actual outputs."
    )
    cases = json.loads((ROOT / "tests" / "evaluation_cases.json").read_text(encoding="utf-8"))
    if st.session_state.vector_index is None:
        st.info("Upload and index the bundled sample CSV to run these evaluation cases.")
    if not provider_ready(st.session_state.provider):
        st.warning("Configure the selected provider before running live answer evaluations.")
    if st.button(
        "Run 10 live evaluations",
        type="primary",
        disabled=(
            st.session_state.vector_index is None
            or st.session_state.vector_index.model_name != st.session_state.embedding_model
            or not provider_ready(st.session_state.provider)
        ),
    ):
        results = []
        progress = st.progress(0, text="Running live retrieval and generation…")
        for position, case in enumerate(cases, start=1):
            sources, retrieval_time = st.session_state.vector_index.search(
                case["question"],
                top_k=st.session_state.top_k,
                threshold=st.session_state.similarity_threshold,
            )
            try:
                answer = answer_question(
                    case["question"],
                    sources,
                    st.session_state.provider,
                    st.session_state.llm_model,
                    st.session_state.temperature,
                )
                error = None
            except (RuntimeError, ValueError) as exc:
                answer = "Evaluation failed."
                error = str(exc)
            source_ids = [source["source_id"] for source in sources]
            expected_source = case["expected_source"]
            if case["unsupported"]:
                grounded = answer == FALLBACK_ANSWER
            else:
                retrieved_text = " ".join(
                    source["text"].lower() for source in sources
                )
                grounded = (
                    expected_source in source_ids
                    and case["expected_answer"].lower() in retrieved_text
                    and case["expected_answer"].lower() in answer.lower()
                )
            results.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "expected_answer": case["expected_answer"],
                    "actual_answer": answer,
                    "expected_source": expected_source or "No source expected",
                    "actual_sources": ", ".join(
                        f"{source['source_id']} ({source['similarity']:.3f})"
                        for source in sources
                    )
                    or "No records retrieved",
                    "grounded": grounded,
                    "retrieval_ms": round(retrieval_time * 1000, 2),
                    "error": error,
                }
            )
            st.session_state.query_log.append(
                {
                    "question": case["question"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "retrieval_seconds": retrieval_time,
                    "source_count": len(sources),
                    "provider": st.session_state.provider,
                    "error": error,
                }
            )
            progress.progress(position / len(cases), text=f"Evaluated {position} of {len(cases)}")
        st.session_state.evaluation_results = results
    results = st.session_state.evaluation_results
    if results:
        passed = sum(result["grounded"] for result in results)
        st.metric("Grounding checks passed", f"{passed} / {len(results)}")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
        st.download_button(
            "Download evaluation results",
            data=json.dumps(results, ensure_ascii=False, indent=2),
            file_name="evaluation-results.json",
            mime="application/json",
        )
    else:
        st.caption("Results remain unrun until you execute the evaluation; no answers or metrics are fabricated.")


def documentation_page() -> None:
    st.markdown('<div class="eyebrow">Workspace / Help</div>', unsafe_allow_html=True)
    st.title("Getting started")
    st.markdown(
        """
        1. **Configure a model provider.** Copy `.env.example` to `.env`; set a Groq or
           Hugging Face token, or start Ollama locally and pull a model.
        2. **Upload a dataset.** Open Dataset Explorer and choose a CSV or JSON records file.
        3. **Wait for indexing.** Each valid row is embedded with Sentence Transformers
           and stored in an in-memory FAISS cosine-similarity index.
        4. **Ask questions.** Only retrieved rows above the similarity threshold go to the
           selected LLM. Expand each answer's Sources section to inspect record IDs and scores.
        5. **Evaluate.** Upload `data/sample_dataset.csv` and run the ten live evaluation prompts.

        **Privacy:** Uploaded data and conversations are held in Streamlit session memory.
        Retrieved context is sent to the provider you select. Groq and Hugging Face credentials
        are read only from environment variables. Ollama requests go to your configured local URL.

        **Grounding limit:** This app supplies only retrieved context and explicitly instructs
        the model to abstain when evidence is missing. Similarity thresholds are configurable;
        review sources for important decisions. Language models cannot be mathematically
        guaranteed to follow instructions in every response.
        """
    )
    st.markdown("For setup, testing, and provider configuration, see [README.md](README.md).")


def main() -> None:
    initialize_state()
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><span class="brand-mark">✦</span>'
            '<span>Lattice <small style="font-weight:500;color:var(--muted)">AI</small></span></div>',
            unsafe_allow_html=True,
        )
        if st.button("＋  New chat", use_container_width=True, type="primary"):
            create_chat()
            st.session_state.page = "Chat"
            st.rerun()
        st.markdown("**Workspace**")
        pages = ["Chat", "Dataset Explorer", "Analytics", "Model Settings", "Evaluation", "Documentation"]
        selected = st.radio(
            "Navigation",
            pages,
            index=pages.index(st.session_state.page),
            label_visibility="collapsed",
        )
        st.session_state.page = selected
        if len(st.session_state.chats) > 1:
            chat_options = [chat["id"] for chat in reversed(st.session_state.chats)]
            label_by_id = {chat["id"]: chat["title"] for chat in st.session_state.chats}
            current_index = chat_options.index(st.session_state.active_chat_id)
            selected_chat = st.selectbox(
                "Conversation history",
                chat_options,
                index=current_index,
                format_func=lambda chat_id: label_by_id[chat_id],
            )
            st.session_state.active_chat_id = selected_chat
        st.divider()
        theme = st.toggle("Light appearance", value=st.session_state.theme == "light")
        st.session_state.theme = "light" if theme else "dark"
        if st.session_state.dataset:
            st.caption(f"Indexed · {st.session_state.dataset['stats']['valid_records']} records")
        else:
            st.caption("No dataset indexed")
        if st.session_state.query_log:
            st.caption(f"{len(st.session_state.query_log)} questions this session")
        if active_chat()["messages"]:
            with st.expander("Conversation controls"):
                confirm_key = f"confirm_clear_chat_{st.session_state.chat_clear_version}"
                if st.checkbox("I understand this clears the current chat", key=confirm_key):
                    if st.button("Clear current conversation", key="clear-current-chat"):
                        active_chat()["messages"] = []
                        active_chat()["title"] = "New conversation"
                        st.session_state.chat_clear_version += 1
                        st.rerun()

    inject_styles()
    page = st.session_state.page
    if page == "Chat":
        chat_page()
    elif page == "Dataset Explorer":
        dataset_page()
    elif page == "Analytics":
        analytics_page()
    elif page == "Model Settings":
        settings_page()
    elif page == "Evaluation":
        evaluation_page()
    else:
        documentation_page()


if __name__ == "__main__":
    main()
