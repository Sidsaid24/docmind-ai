from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("chromadb")
from streamlit.testing.v1 import AppTest

from docmind import embeddings, ollama, rag, search, storage, uploads
from docmind.documents import DocumentError
from docmind.models import TextBlock

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.chdir(tmp_path)
    store = Mock(root=tmp_path / "data", active={})
    store.count.side_effect = lambda: len(store.active)
    monkeypatch.setattr(storage, "ChromaStore", Mock(return_value=store))
    monkeypatch.setattr(embeddings, "Embedder", Mock())
    monkeypatch.setattr(ollama, "check_model", Mock())
    monkeypatch.setattr(uploads, "index_upload", Mock())
    monkeypatch.setattr(search, "search_documents", Mock(return_value=[]))
    monkeypatch.setattr(rag, "answer_question", Mock(return_value=None))
    return AppTest.from_file(str(APP), default_timeout=10)


def test_upload(app: AppTest) -> None:
    def add(name: str, data: bytes, store: Mock, model: Mock) -> int:
        assert data == b"example"
        store.active[name] = "v1"
        return 1

    uploads.index_upload.side_effect = add
    app.run()
    assert not app.exception
    assert app.chat_input[0].disabled and app.button(key="index").disabled
    app.file_uploader[0].set_value(("demo.txt", b"example", "text/plain")).run()
    app.button(key="index").click().run()
    assert not app.exception and app.success
    assert [m.value for m in app.metric] == ["1", "1"]
    assert not app.chat_input[0].disabled
    uploads.index_upload.side_effect = None
    uploads.index_upload.return_value = 0
    app.button(key="index").click().run()
    assert "уже" in app.success[0].value
    uploads.index_upload.side_effect = DocumentError("Ошибка документа")
    app.button(key="index").click().run()
    assert "Ошибка документа" in app.error[0].value


def test_chat(app: AppTest) -> None:
    storage.ChromaStore.return_value.active["demo.txt"] = "v1"
    hit = search.SearchResult("demo.txt", "doc", "chunk", 2, 0, 5, TextBlock("Ответ", line=4), .9)
    search.search_documents.return_value = [hit]
    rag.answer_question.return_value = rag.Answer("Ответ", (hit,))
    app.run()
    app.slider[0].set_value(3).run()
    app.chat_input[0].set_value("Вопрос").run()
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert search.search_documents.call_args.args[-1] == 3
    assert any("demo.txt · Строка 4 · Чанк 2" in t.value for t in app.text)
    app.run()
    assert len(app.chat_message) == 2
    embeddings.Embedder.assert_called_once()
    rag.answer_question.assert_called_once()
    app.button(key="clear").click().run()
    assert not app.chat_message and app.metric[0].value == "1"


def test_unavailable(app: AppTest) -> None:
    storage.ChromaStore.return_value.active["demo.txt"] = "v1"
    offline = ollama.OllamaError("Запустите Ollama")
    ollama.check_model.side_effect = offline
    rag.answer_question.side_effect = offline
    app.run()
    assert any("Запустите" in c.value for c in app.caption)
    app.chat_input[0].set_value("Когда?").run()
    assert app.error[0].value == "Запустите Ollama"
    ollama.check_model.side_effect = rag.answer_question.side_effect = None
    app.button(key="refresh").click().run()
    app.chat_input[0].set_value("Когда?").run()
    assert any("недостаточно" in t.value for t in app.text)
    assert not app.expander


def test_local_web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Сквозная проверка в отдельной базе с настоящими E5 и Qwen."""
    import os

    if os.getenv("DOCMIND_TEST_RAG") != "1":
        pytest.skip("Нужны локальные E5 и Ollama")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ui = AppTest.from_file(str(APP), default_timeout=150).run()
    data = "В клубе «Лира» телескоп выдают на 17 дней.".encode()
    ui.file_uploader[0].set_value(("Клуб.txt", data, "text/plain")).run()
    ui.button(key="index").click().run()
    assert not ui.exception and ui.metric[0].value == "1"
    ui.chat_input[0].set_value("На сколько дней выдают телескоп в клубе «Лира»?").run()
    assert not ui.exception and not ui.error
    assert any("17" in t.value for t in ui.text)
    assert any("Клуб.txt · Строка 1" in t.value for t in ui.text)
