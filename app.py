"""Локальный интерфейс DocMind AI. Запускайте через streamlit run app.py."""

from pathlib import Path
from threading import RLock

import streamlit as st
from chromadb.errors import ChromaError

from docmind import __version__, ollama
from docmind.__main__ import source_label
from docmind.documents import MAX_BYTES, DocumentError
from docmind.embeddings import Embedder, EmbeddingError
from docmind.rag import answer_question
from docmind.search import search_documents
from docmind.storage import ChromaStore
from docmind.uploads import index_upload

st.set_page_config(page_title="DocMind AI · Чат", page_icon=":material/auto_stories:",
                   initial_sidebar_state="expanded")

Message = tuple[str, str, tuple[str, ...]]


@st.cache_resource(show_spinner=False)
def resources(root: Path) -> tuple[ChromaStore, Embedder, RLock]:
    # Одна модель и один индекс на процесс. Вкладки используют их по очереди.
    return ChromaStore(root), Embedder(), RLock()


def display(message: Message) -> None:
    role, text, sources = message
    avatar = ":material/person:" if role == "user" else ":material/auto_stories:"
    with st.chat_message(role, avatar=avatar):
        # Не интерпретируем данные документов и ответы как Markdown с внешними ссылками.
        st.text(text)
        if sources:
            with st.expander(f"Источники · {len(sources)}", expanded=True):
                for source in sources:
                    st.text(source)


def show_error(error: Exception) -> None:
    if isinstance(error, (DocumentError, EmbeddingError, ollama.OllamaError, ValueError)):
        st.error(str(error))
    else:
        st.error("Проверьте доступ к data/, свободное место и закройте другие процессы DocMind.")


def sidebar(store: ChromaStore, model: Embedder, lock: RLock) -> int:
    st.markdown("### :material/auto_stories: DocMind AI")
    st.caption(f"Локальная библиотека  ·  v{__version__}")
    stats = st.empty()
    file = st.file_uploader("Добавить документ", type=["pdf", "docx", "txt"],
                            max_upload_size=20, help="Один файл до 20 МиБ")
    if st.button("Индексировать", icon=":material/add:", type="primary", width="stretch",
                 disabled=file is None, key="index"):
        try:
            if file.size > MAX_BYTES:
                raise DocumentError("Максимальный размер файла — 20 МиБ.")
            with st.spinner("Читаю документ и создаю индекс…"), lock:
                count = index_upload(file.name, file.getvalue(), store, model)
            st.success(f"Добавлено фрагментов — {count}" if count else "Документ уже в индексе.")
        except (DocumentError, EmbeddingError, ValueError, ChromaError, OSError, RuntimeError) as exc:
            show_error(exc)

    with stats.container(), lock:
        docs, chunks = st.columns(2)
        docs.metric("Документы", len(store.active))
        chunks.metric("Фрагменты", store.count())
    st.divider()
    top_k = st.slider("Фрагментов для поиска · Top-K", 1, 20, 5,
                      help="Сколько ближайших фрагментов отобрать до ограничения контекста.")
    status, refresh = st.columns([4, 1], vertical_alignment="center")
    refresh.button("↻", key="refresh", help="Проверить Ollama", width="stretch")
    try:
        ollama.check_model()
    except ollama.OllamaError as exc:
        status.badge("Ollama недоступна", color="orange", icon=":material/error:")
        st.caption(str(exc))
    else:
        status.badge("Ollama готова", color="green", icon=":material/check_circle:")
    st.caption(ollama.DEFAULT_MODEL)
    return top_k


def main() -> None:
    history: list[Message] = st.session_state.setdefault("messages", [])
    try:
        store, model, lock = resources(Path("data").resolve())
        with st.sidebar:
            top_k = sidebar(store, model, lock)
    except (OSError, RuntimeError, ChromaError, ValueError) as exc:
        show_error(exc)
        return

    heading, clear = st.columns([2, 1], vertical_alignment="center")
    heading.subheader("Чат по документам")
    if clear.button("Очистить чат", icon=":material/delete_sweep:", key="clear",
                    width="stretch", disabled=not history):
        history.clear()
        st.rerun()

    if not history:
        st.space("large")
        st.html("""
        <div style="background:linear-gradient(115deg,#e4f6ed,#edf4fc);border-radius:24px;
                    padding:clamp(22px,5vw,44px);color:#163d40">
          <svg width="54" height="54" viewBox="0 0 54 54" fill="none" aria-hidden="true">
            <rect width="54" height="54" rx="16" fill="#08776B"/>
            <g stroke="white" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round">
              <path d="M12 16Q20 14 27 19Q34 14 42 16V37Q34 35 27 40Q20 35 12 37Z M27 19V40"/>
              <path d="M17 23L22 24M17 29L22 30M32 24L37 23M32 30L37 29"/>
            </g>
          </svg>
          <div style="font-size:clamp(24px,4vw,34px);font-weight:700;letter-spacing:-.8px;
                      margin:18px 0 6px">Что найти в документах?</div>
          Ответы с указанием источников. Все данные остаются на вашем компьютере.
        </div>""")
        if not store.active:
            st.info("Добавьте файл на боковой панели и нажмите «Индексировать».")
        else:
            st.caption("Задайте конкретный вопрос, например «Какие сроки указаны в договоре?»")
    for message in history:
        display(message)

    question = st.chat_input("Задайте вопрос по документам", disabled=not store.active,
                             max_chars=1000)
    if not question or not question.strip():
        return
    history.append(("user", question.strip(), ()))
    display(history[-1])
    try:
        with st.spinner("Ищу фрагменты…"), lock:
            hits = search_documents(question, store, model, top_k)
        with st.spinner("Составляю ответ и проверяю источники…"):
            answer = answer_question(question, hits)
        if answer:
            sources = tuple(f"{hit.path} · {source_label(hit.block)} · Чанк {hit.number}"
                            for hit in answer.sources)
            history.append(("assistant", answer.text, sources))
        else:
            history.append(("assistant", "В документах недостаточно данных. Уточните вопрос.", ()))
    except (EmbeddingError, ollama.OllamaError, ChromaError, OSError, RuntimeError, ValueError) as exc:
        history.pop()
        show_error(exc)
        return
    st.rerun()


main()
