"""Идентификаторы в конкурирующих коротких и длинных фрагментах."""
import json
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("chromadb")
from docmind import lexical, rag, search
from docmind.models import TextBlock


def retrieve(query: str, texts: list[str], k: int, hybrid: bool = False) -> list[search.SearchResult]:
    store = Mock()
    store.read_snapshot.return_value = nullcontext()
    store.lexical_search.side_effect = lambda q, k, sources: lexical.bm25(q, lambda: store.scan(sources), k)
    scope = ["short.txt", "short.docx", "long.pdf"]
    keys = [str(i) for i in range(len(texts))]
    meta = [dict(source=scope[2 if i == len(texts)-1 else i % 2], document_id=key,
                 chunk_id=key, number=1, start=0, end=len(texts[i]), page=1)
            for i, key in enumerate(keys)]

    def query_store(vector: object, limit: int, sources: list[str]) -> dict:
        assert sources == scope
        return dict(ids=[keys[:limit]], documents=[texts[:limit]], metadatas=[meta[:limit]],
                    distances=[[.07 + .001*i for i in range(len(keys[:limit]))]])

    store.query.side_effect = query_store
    store.scan.side_effect = lambda sources: iter(zip(keys, texts, strict=True))
    store.fetch.return_value = []
    hits = search.search_documents(query, store, Mock(), k, hybrid=hybrid, sources=scope)
    assert all(h.path in scope for h in hits)
    if hybrid:
        store.scan.assert_called_with(scope)
    else:
        store.scan.assert_not_called()
    return hits


@pytest.mark.parametrize("hybrid", [False, True])
def test_long_source(hybrid: bool) -> None:
    texts = [f"Рабочее давление станции RX-{n} составляет 200 кПа."
             for n in (4002, 4001, 4004, 4008, 4005, 4007, 4010)]
    target = "Рабочее давление станции RX-4003 составляет 259 кПа. " + "Показания датчика. " * 35
    for k in (1, 3, 5, 10, 20):
        hits = retrieve("Какое рабочее давление у станции rx-4003?", texts + [target], k, hybrid)
        assert hits[0].path == "long.pdf" and hits[0].block == TextBlock(target, page=1)


@pytest.mark.parametrize("code", ["AB-125", "TX-458", "DOC-2026-015", "ISO-9001"])
def test_boundaries(code: str) -> None:
    texts = [f"Срок {other} 3 дня" for other in (code + "0", "X" + code, code + "-2", code + "/1")]
    texts += [f"Примечание {code}. Срок другого договора 3 дня.", f"Срок {code.lower()} 7 дней."]
    assert retrieve(f"Срок {code}?", texts, 1)[0].block.text == texts[-1]


def test_comparison() -> None:
    texts = ["Мощность AB-126 90 Вт", "Мощность AB-125 50 Вт", "Мощность AB-125 51 Вт",
             "Мощность TX-458 35 Вт"]
    hits = retrieve("Сравни мощность AB-125 и TX-458", texts, 2)
    assert [h.block.text for h in hits] == [texts[1], texts[3]]


@pytest.mark.parametrize("question", ["Срок поставки?", "Срок AB-127?", "Срок AB-125?"])
def test_no_promotion(question: str) -> None:
    texts = ["Срок поставки 7 дней", "Архив AB-125"]
    assert retrieve(question, texts, 1)[0].block.text == texts[0]


@pytest.mark.parametrize("quote,answer", [("AB-126: 75 Вт", "75 Вт"),
                                          ("75 Вт", "AB-126: 75 Вт"), ("75 Вт", "75 Вт")])
def test_wrong_code(quote: str, answer: str) -> None:
    hits = retrieve("Мощность AB-125?", ["AB-125 в архиве. AB-126: 75 Вт"], 1)
    with patch.object(rag.ollama, "generate", return_value=json.dumps(dict(answer=answer, quotes=[quote]))):
        assert rag.answer_question("Мощность AB-125?", hits) is None


def test_incidental_subject() -> None:
    texts = ["Рабочее давление станции 45 кПа", "Архив станции AB-125"]
    assert retrieve("Какое рабочее давление станции AB-125?", texts, 1)[0].block.text == texts[0]


def test_right_quote_after_wrong_station() -> None:
    hits = retrieve("Мощность AB-125?", ["AB-126: 75 Вт", "AB-125: 75 Вт"], 2)
    with patch.object(rag.ollama, "generate", return_value=json.dumps(dict(answer="75 Вт", quotes=["75 Вт"]))):
        answer = rag.answer_question("Мощность AB-125?", hits)
        assert answer and answer.sources == (hits[1],)


def test_comparison_requires_both_sources() -> None:
    question = "Сравни мощность AB-125 и TX-458"
    hits = retrieve(question, ["Мощность AB-125 50 Вт", "Мощность TX-458 35 Вт"], 2)
    with patch.object(rag.ollama, "generate") as generate:
        generate.return_value = json.dumps(dict(answer="50 Вт", quotes=["50 Вт"]))
        assert rag.answer_question(question, hits) is None
        generate.return_value = json.dumps(dict(answer="50 Вт и 35 Вт", quotes=["50 Вт", "35 Вт"]))
        assert rag.answer_question(question, hits).sources == tuple(hits)


def validate(question: str, hits: list[search.SearchResult], answer: str,
             quotes: list[str]) -> rag.Answer | None:
    raw = json.dumps(dict(answer=answer, quotes=quotes))
    with patch.object(rag.ollama, "generate", return_value=raw):
        return rag.answer_question(question, hits)


def test_adjacent_evidence() -> None:
    question = "Какова мощность насоса AX-101?"
    text = "Проверен насос AX-101. Его мощность составляет 450 Вт."
    hits = retrieve(question, [text], 1)
    for quote in (text, "450 Вт"):
        assert validate(question, hits, "450 Вт", [quote]).sources == tuple(hits)
    for other in ("Насос AX-101. Его сосед AX-102 имеет мощность 450 Вт.",
                  "Насос AX-101 и AX-102. Его мощность 450 Вт.",
                  "Насос AX-101. Другой насос имеет мощность 450 Вт."):
        assert validate(question, retrieve(question, [other], 1), "450 Вт", ["450 Вт"]) is None


def test_docx_heading() -> None:
    from dataclasses import replace
    question = "Какое рабочее давление у насоса BC-202?"
    heading = search.SearchResult("a.docx", "d", "h", 1, 0, 12, TextBlock("Насос BC-202", paragraph=1), .9)
    detail = replace(heading, number=2, chunk_id="v", block=TextBlock("Рабочее давление 165 кПа.", paragraph=2))
    assert validate(question, [detail, heading], "165 кПа", ["165 кПа"]).sources == (detail,)
    for other in (replace(detail, path="b.docx"), replace(detail, document_id="b"),
                  replace(detail, number=3), replace(detail, block=TextBlock("165 кПа", paragraph=3))):
        assert validate(question, [heading, other], "165 кПа", ["165 кПа"]) is None


@pytest.mark.parametrize("answer", ["AB-125 35 Вт, TX-458 50 Вт", "AB-125 50 кВт, TX-458 35 Вт",
                                    "AB-125 50 Вт, TX-458 35 кг", "AB-125 50 Вт"])
def test_object_values(answer: str) -> None:
    question = "Сравни мощности AB-125 и TX-458"
    texts = ["Мощность AB-125 50 Вт", "Мощность TX-458 35 Вт"]
    hits = retrieve(question, texts, 2)
    assert validate(question, hits, answer, texts) is None
    assert validate(question, hits, "TX-458 35 Вт, AB-125 50 Вт", texts)


def test_equal_values() -> None:
    question = "Сравни мощности AB-125 и TX-458"
    hits = retrieve(question, ["Мощность AB-125 50 Вт", "Мощность TX-458 50 Вт"], 2)
    assert validate(question, hits, "Оба 50 Вт", ["50 Вт", "50 Вт"]).sources == tuple(hits)
    assert validate(question, hits[:1], "Оба 50 Вт", ["50 Вт"]) is None


def test_plain_question() -> None:
    question = "Какова мощность?"
    hits = retrieve(question, ["Мощность составляет 50 Вт."], 1)
    assert validate(question, hits, "50 Вт", ["50 Вт"])
    assert validate(question, hits, "51 Вт", ["50 Вт"]) is None


def test_conflicting_values() -> None:
    question = "Мощность AB-125?"
    hits = retrieve(question, ["Мощность AB-125 50 Вт", "Мощность AB-125 35 Вт"], 2)
    assert validate(question, hits, "50 Вт", ["50 Вт"]) is None


def test_adjacent_property() -> None:
    question = "Мощность AB-125?"
    hits = retrieve(question, ["Насос AB-125. Мощность составляет 5,5 кВт."], 1)
    assert validate(question, hits, "5.5 кВт", ["5,5 кВт"])
    assert validate(question, hits, "5.5 Вт", ["5,5 кВт"]) is None
