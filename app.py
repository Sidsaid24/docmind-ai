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

Message = tuple[str, str, tuple[tuple[str, str], ...]]


def release_resources(resources: tuple[ChromaStore, Embedder, RLock]) -> None:
    store, _, lock = resources
    with lock:
        store.close()


@st.cache_resource(show_spinner=False, on_release=release_resources)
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
            for number, (label, excerpt) in enumerate(sources, 1):
                with st.expander(f"Источник {number} · Показать фрагмент"):
                    st.text(label)
                    st.text(excerpt)


def show_error(error: Exception) -> None:
    if isinstance(error, (DocumentError, EmbeddingError, ollama.OllamaError, ValueError)):
        st.error(str(error))
    else:
        st.error("Проверьте доступ к data/, свободное место и закройте другие процессы DocMind.")


def upload_documents(store: ChromaStore, model: Embedder, lock: RLock) -> None:
    files = st.file_uploader("Добавить документы", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True, max_upload_size=20,
                             help="До 20 МиБ на файл. Файлы обрабатываются по очереди.")
    if not st.button("Индексировать", icon=":material/add:", type="primary", width="stretch",
                     disabled=not files, key="index"):
        return
    for pos, file in enumerate(files, 1):
        st.text(f"{pos}/{len(files)} · {file.name}")
        try:
            if file.size > MAX_BYTES:
                raise DocumentError("Максимальный размер файла — 20 МиБ.")
            with st.spinner("Читаю документ и создаю индекс…"), lock:
                count = index_upload(file.name, file.getvalue(), store, model)
            st.success(f"Добавлено фрагментов — {count}" if count else "Документ уже в индексе.")
        except (DocumentError, EmbeddingError, ValueError, ChromaError, OSError, RuntimeError) as exc:
            show_error(exc)


def library(store: ChromaStore, counts: dict[str, int]) -> None:
    if notice := st.session_state.pop("removed", None):
        st.success(notice)
    if not counts:
        return
    with st.expander("Документы в индексе", icon=":material/folder_open:"):
        with st.container(height="content" if len(counts) <= 3 else 260):
            for key, count in counts.items():
                st.text(key)
                st.caption(f"{Path(key).suffix[1:].upper()} · Фрагментов — {count}")
        target = st.selectbox("Убрать из индекса", list(counts), index=None,
                              placeholder="Выберите документ", key="target")
        if target:
            st.warning("Удалить выбранный документ из индекса? Файл останется на диске.")
            st.text(target)
            if st.button("Подтвердить удаление", key=f"remove_{store.active[target]}",
                         icon=":material/delete:", width="stretch"):
                store.remove(target)
                st.session_state.removed = "Документ удалён из индекса. Файл сохранён."
                st.rerun()


def sidebar(store: ChromaStore, model: Embedder, lock: RLock) -> tuple[int, list[str], bool, bool]:
    st.markdown("### :material/auto_stories: DocMind AI")
    st.caption(f"Локальная библиотека  ·  v{__version__}")
    stats = st.empty()
    upload_documents(store, model, lock)
    with lock:
        counts = store.document_counts()
        with stats.container():
            docs, chunks = st.columns(2)
            docs.metric("Документы", len(counts))
            chunks.metric("Фрагменты", sum(counts.values()))
        library(store, counts)
    st.divider()
    selected = st.session_state.get("scope", [])
    if any(key not in counts for key in selected):
        st.session_state.scope = [key for key in selected if key in counts]
        st.session_state.scope_lost = not st.session_state.scope
        if st.session_state.scope:
            st.info("Недоступные документы исключены из выбора.")
    sources = st.multiselect("Искать в документах", list(counts), key="scope",
                             placeholder="Выберите документы" if st.session_state.get("scope_lost")
                             else "Вся библиотека", disabled=not counts)
    if sources:
        st.session_state.scope_lost = False
    elif st.session_state.get("scope_lost"):
        st.warning("Выбранные документы больше недоступны. Выберите документы заново.")
        if st.button("Искать по всей библиотеке", key="use_all", disabled=not counts):
            st.session_state.scope_lost = False
            st.rerun()
    mode = st.radio("Режим", ["Ответ", "Поиск"], horizontal=True,
                    help="Поиск показывает фрагменты без обращения к Ollama.")
    method = st.radio("Метод поиска", ["Гибридный", "Семантический"], horizontal=True,
                      help="Гибридный поиск учитывает и смысл, и совпадения слов, чисел и терминов.")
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
    return top_k, sources, mode == "Поиск", method == "Гибридный"


def main() -> None:
    history: list[Message] = st.session_state.setdefault("messages", [])
    try:
        store, model, lock = resources(Path("data").resolve())
        with st.sidebar:
            top_k, selected, search_only, hybrid = sidebar(store, model, lock)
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

    blocked = not store.active or st.session_state.get("scope_lost", False)
    question = st.chat_input("Задайте вопрос по документам", disabled=blocked,
                             max_chars=1000)
    if blocked or not question or not question.strip():
        return
    history.append(("user", question.strip(), ()))
    display(history[-1])
    try:
        with st.spinner("Ищу фрагменты…"), lock:
            hits = search_documents(question, store, model, top_k, sources=selected,
                                    hybrid=hybrid, expand=not search_only)
        if search_only:
            results = [
                f"{hit.path} · {source_label(hit.block)} · Чанк {hit.number}\n{hit.block.text}"
                for hit in hits
            ]
            history.append(("assistant", "\n\n".join(results) or "Фрагменты не найдены.", ()))
            st.rerun()
        with st.spinner("Составляю ответ и проверяю источники…"):
            answer = answer_question(question, hits)
        if answer:
            sources = tuple((f"{hit.path} · {source_label(hit.block)} · Чанк {hit.number} "
                             f"· Срез [{hit.start}:{hit.end}]", hit.block.text)
                            for hit in answer.sources)
            history.append(("assistant", answer.text, sources))
        else:
            history.append(("assistant", "В выбранных документах недостаточно подтверждённых данных. Уточните вопрос или проверьте фрагменты в режиме «Поиск».", ()))
    except (EmbeddingError, ollama.OllamaError, ChromaError, OSError, RuntimeError, ValueError) as exc:
        history.pop()
        show_error(exc)
        return
    st.rerun()


main()
