"""Регрессия поиска значения в большом бланке DOCX с подписями под полями."""

import json
import os
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from docx import Document

pytest.importorskip("chromadb")

from docmind.embeddings import Embedder
from docmind.indexing import index_document
from docmind.lexical import bm25
from docmind.models import TextBlock
from docmind.rag import Answer, INPUT_BYTES, SYSTEM, _context, answer_question
from docmind.search import SearchResult, search_documents, with_neighbors
from docmind.storage import ChromaStore

QUESTION = "какая тема проекта?"
TITLE = ("Разработка распределённой системы автоматического контроля состояния насосного "
         "оборудования и прогнозирования отказов на основе анализа спектров вибрации "
         "и температуры подшипников в условиях переменной нагрузки на производственных "
         "линиях водоочистного комплекса")
LIMITS = (1, 3, 5, 10, 20)


def form(root: Path) -> Path:
    doc = Document()
    for value, label in [
        ("Институт прикладных наук", "наименование организации"),
        ("Север", "код проекта"),
        ("2026", "год начала проекта"),
        ("Инженерный", "наименование факультета"),
        ("Кафедра автоматики", "наименование подразделения"),
        ("Мария Зорина", "автор проекта"),
        ("Денис Котов", "руководитель проекта"),
        ("Практическая работа", "тип проекта"),
        ("Магистратура", "уровень образования"),
        (TITLE, "наименование темы"),
        ("Лаборатория датчиков", "место выполнения проекта"),
        ("Апрель", "дата защиты проекта"),
        ("Ирина Ветрова", "рецензент проекта"),
        ("Очная", "форма обучения"),
    ]:
        doc.add_paragraph(value)
        doc.add_paragraph(label)
    for i in range(1, 41):
        doc.add_paragraph(f"Раздел {i}. Программа проверки показаний измерительных приборов.")
        doc.add_paragraph(f"Этап {i} предусматривает калибровку датчиков и сверку протоколов.")
    path = root / "Заявка.docx"
    doc.save(path)
    return path


@pytest.mark.skipif(os.getenv("DOCMIND_TEST_E5") != "1", reason="Нужна локальная E5")
def test_form_matrix(tmp_path: Path) -> None:
    path = form(tmp_path)
    model = Embedder()
    errors = []
    with closing(ChromaStore(tmp_path)) as store:
        index_document(path, store, model)
        lexical = bm25(QUESTION, lambda: store.scan(None), 20)
        print("BM25", [key.split(":")[-1] for key in lexical])
        for hybrid in (False, True):
            for k in LIMITS:
                seeds = search_documents(QUESTION, store, model, k, hybrid=hybrid)
                hits = search_documents(QUESTION, store, model, k, hybrid=hybrid, expand=True)
                prompt, used = _context(QUESTION, hits)
                print(hybrid, k, "seed", [h.number for h in seeds],
                      "neighbors", [h.number for h in with_neighbors(seeds, store)],
                      "context", [(h.number, len(t)) for t, h in used],
                      "bytes", len((SYSTEM + prompt).encode()), flush=True)
                assert len((SYSTEM + prompt).encode()) <= INPUT_BYTES
                if TITLE not in prompt:
                    errors.append((hybrid, k, "context"))
                if os.getenv("DOCMIND_TEST_RAG") == "1":
                    answer = answer_question(QUESTION, hits)
                    refs = [(h.path, h.block.paragraph) for h in answer.sources] if answer else []
                    print("answer", answer.text if answer else "-", refs, flush=True)
                    if not answer or TITLE != answer.text or refs != [(path.name, 19)]:
                        errors.append((hybrid, k, "answer"))
    assert not errors, errors


def paragraph(number: int, text: str) -> SearchResult:
    return SearchResult("test.docx", "id", str(number), number, 0, len(text),
                        TextBlock(text, paragraph=number), .9)


def test_inflection_and_generic_caption() -> None:
    from docmind.lexical import lexical_terms

    assert lexical_terms("тема") == lexical_terms("темы")
    assert lexical_terms("КТ-12 RX-407 2026") == ["кт-12", "rx-407", "2026"]
    query = "Какая кафедра университета?"
    caption = paragraph(8, "название кафедры")
    value = paragraph(7, "Кафедра цифрового моделирования")
    distractors = [paragraph(1, "Отдел выдачи справок"), paragraph(2, "код университета")]
    prompt, used = _context(query, distractors + [caption, value])
    assert used == [(value.block.text, value)]
    assert "справок" not in prompt
    assert _context(query, [caption])[1] == []


def test_long_field_priority() -> None:
    distractors = [paragraph(i, "Длинное описание " * 40) for i in range(1, 16)]
    value = paragraph(19, TITLE)
    caption = paragraph(20, "наименование темы")
    for question in (QUESTION, "Какое наименование темы проекта?"):
        prompt, used = _context(question, distractors + [caption, value])
        assert TITLE in prompt and used == [(TITLE, value)]
        assert len((SYSTEM + prompt).encode()) <= INPUT_BYTES
        raw = '{"answer":"наименование темы","quotes":["наименование темы"]}'
        with patch("docmind.ollama.generate", return_value=raw):
            assert answer_question(question, [caption, value]) is None
        short = TITLE.split(" и ")[0]
        raw = json.dumps({"answer": short, "quotes": [short]})
        with patch("docmind.ollama.generate", return_value=raw):
            assert answer_question(question, [caption, value]) == Answer(TITLE, (value,))
    oversized = paragraph(19, "Учебная программа " * 200)
    assert not _context(QUESTION, [oversized, caption])[1]
