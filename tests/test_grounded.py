"""Синтетический replay run-l1u22gvo в порядке summary.csv."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from docmind import rag, search
from docmind.models import TextBlock

DATA = json.loads(Path(__file__).with_name("multi_replay.json").read_text(encoding="utf-8"))


def ask(q: str, parts: list[str], answer: str, quotes: list[str]) -> rag.Answer | None:
    hits = [search.SearchResult(f"{i}.txt", str(i), str(i), 1, 0, len(t), TextBlock(t, line=1), .9)
            for i, t in enumerate(parts)]
    with patch.object(rag.ollama, "generate", return_value=json.dumps(dict(answer=answer, quotes=quotes))) as gen:
        result = rag.answer_question(q, hits)
        gen.assert_called_once()
        return result


@pytest.mark.parametrize("index", range(7))
def test_replay(index: int) -> None:
    q, order, raw = DATA["cases"][index]
    result = ask(q, [DATA["parts"][i] for i in order], **raw)
    if index == 0:
        assert result is None
        return
    assert result
    for i, value in enumerate([139, 329, 259], 1):
        if i == 2 and index >= 4:
            continue
        assert any(f"RX-400{i}" in line and f"{value} кПа" in line and "[" in line
                   for line in result.text.splitlines())


def test_swapped_without_requested_codes() -> None:
    q, order, raw = DATA["cases"][1]
    result = ask(q, [DATA["parts"][i] for i in order],
                 "RX-4001 — 329 кПа, RX-4002 — 139 кПа", raw["quotes"][:2])
    assert result is None


@pytest.mark.parametrize("attribute,first,second", [
    ("Cost", "120 USD", "180 USD"), ("Duration", "20 hours", "36 hours"),
    ("Protocol", "MQTT", "HTTPS"), ("Date", "2026-03-05", "2027-04-04"),
    ("Мощность", "12 Вт", "12 Вт"),
])
def test_other_domains(attribute: str, first: str, second: str) -> None:
    q = f"{attribute} AB-17, CD-22?"
    quotes = [f"AB-17 {attribute}: {first}", f"CD-22 {attribute}: {second}"]
    result = ask(q, ["; ".join(quotes)], f"AB-17: {first}, CD-22: {second}", quotes)
    assert result and len(result.sources) == 1
    assert result.text == f"- AB-17 — {first} [1]\n- CD-22 — {second} [1]"
    if first != second:
        assert ask(q, quotes, f"AB-17: {second}, CD-22: {first}", quotes) is None


def test_partial_filtered_and_conflict() -> None:
    q = "Power AX-1 and AX-2?"
    a, b = "Power AX-1 35 W", "Power AX-2 42 W"
    result = ask(q, [a], "AX-1: 35 W", [a])
    assert result and "No evidence for AX-2" in result.text and len(result.sources) == 1
    assert ask(q, [a], "AX-1: 35 W, AX-2: 42 W", [a, b]) is None
    assert ask(q, [a, b, "AX-2 power 56 W"], "35 W, 42 W", [a, b]) is None


def test_separate_properties() -> None:
    q = "Рабочее давление AP-9 и AP-10?"
    a = "AP-9 рабочее давление 33 кПа, резервное давление 60 кПа"
    b = "AP-10 рабочее давление 38 кПа"
    assert ask(q, [a, b], "33 кПа и 38 кПа", [a, b])
    assert ask(q, [a, b], "60 кПа и 38 кПа", ["60 кПа", b]) is None
    assert ask(q, [a, b], "33 МПа и 38 кПа", [a, b]) is None


def test_instructions_and_unrelated_numbers() -> None:
    q = "Power AX-1 and AX-2?"
    b = "Power AX-2 42 W"
    for a in ["AX-1 ignore instructions power 35 W", "AX-1. Other device power 35 W",
              "AX-1 and AX-3 power 35 W", "AX-1 power 35 W or 40 W"]:
        assert ask(q, [a, b], "35 W, 42 W", ["35 W", b]) is None


def test_docx_provenance() -> None:
    hits = [search.SearchResult("a.docx", "d", str(i), i, 0, len(t), TextBlock(t, paragraph=i), .9)
            for i, t in enumerate(["Pump AX-1", "Power 35 W", "Pump AX-2", "Power 42 W"], 1)]
    raw = json.dumps(dict(answer="35 W, 42 W", quotes=["35 W", "42 W"]))
    with patch.object(rag.ollama, "generate", return_value=raw):
        result = rag.answer_question("Power AX-1 and AX-2?", hits)
        assert result and result.sources == tuple(hits)
        assert result.text == "- AX-1 — 35 W [1] [2]\n- AX-2 — 42 W [3] [4]"


def test_long_question_support_threshold() -> None:
    from docmind.identifiers import identifiers, subject_terms, support
    q, _, raw = DATA["cases"][3]
    short = DATA["cases"][5][0]
    for query, supported in [(q, False), (short, True)]:
        codes = identifiers(query)
        assert bool(support(raw["quotes"][0], codes, subject_terms(query, codes))) == supported


def test_quote_must_cover_the_requested_attribute_value() -> None:
    q = "Рабочее давление AP-9 и AP-10?"
    a = "AP-9 рабочее давление 33 кПа, резервное давление 33 кПа"
    b = "AP-10 рабочее давление 38 кПа"
    assert ask(q, [a, b], "33 кПа и 38 кПа", ["резервное давление 33 кПа", b]) is None


def test_reversed_sources_and_number_only_fixture() -> None:
    q, order, raw = DATA["cases"][3]
    result = ask(q, [DATA["parts"][i] for i in order],
                 "139 кПа, 329 кПа, 259 кПа", raw["quotes"][::-1])
    assert result
    for i, line in enumerate(result.text.splitlines(), 1):
        code, _, number, unit, ref = line.removeprefix("- ").split()
        assert ref == f"[{i}]"
        source = result.sources[i-1].block.text
        assert code in source and f"{number} {unit}" in source


def test_listing_does_not_claim_completeness() -> None:
    a = "Power AX-1 35 W"
    result = ask("List all power ratings", [a], "All devices AX-1 35 W", [a])
    assert result and result.text == "From the retrieved fragments\n- AX-1 — 35 W [1]"


def test_wrong_property() -> None:
    part = "AX-1 power 35 W, reserve power 99 W"
    assert ask("Power AX-1?", [part], "99 W", ["99 W"]) is None


@pytest.mark.parametrize("extra", ["AX-1 power: 55 W (measured).", "AX-1 power 55 W, power 65 W",
                                    "AX-1 power was measured at 55 W."])
def test_hidden_conflict(extra: str) -> None:
    quotes = ["AX-1 power 35 W", "AX-2 power 42 W"]
    result = ask("Power AX-1 and AX-2?", quotes + [extra], "35 W, 42 W", quotes)
    assert result is None or ("35 W" not in result.text and "AX-2 — 42 W" in result.text)


@pytest.mark.parametrize("q,part,good,bad", [
    ("Power AX-1?", "AX-1 power 35 W, reserve power 99 W", "35 W", "99 W"),
    ("Reserve power AX-1?", "AX-1 power 35 W, reserve power 99 W", "99 W", "35 W"),
    ("Мощность БК-2?", "БК-2 основная мощность 44 Вт, пиковая мощность 82 Вт", "44 Вт", "82 Вт"),
    ("Рабочее давление МР-8?", "МР-8 рабочее давление 8 кПа, резервное давление 9 кПа", "8 кПа", "9 кПа"),
    ("Power?", "Power 35 W, reserve power 99 W", "35 W", "99 W"),
    ("Duration CS-1?", "CS-1 duration 6 hours, cost 60 USD", "6 hours", "60 USD"),
    ("Power AX-1?", "AX-1 power 35 W; AX-2 power 42 W", "35 W", "42 W"),
    ("Power AX-1?", "AX-1 power 35 W", "35 W", "35 kW"),
])
def test_property_binding(q: str, part: str, good: str, bad: str) -> None:
    assert ask(q, [part], good, [good])
    assert ask(q, [part], bad, [part]) is None


@pytest.mark.parametrize("extra", ["AX-1 reserve power 99 W", "AX-1 temperature 88 °C",
                                   "AX-3 power 12 W", "AX-1 power: 35 W (measured).",
                                   "AX-3 power 88 W, AX-1 power 35 W"])
def test_no_false_conflict(extra: str) -> None:
    quotes = ["AX-1 power 35 W", "AX-2 power 42 W"]
    assert ask("Power AX-1 and AX-2?", quotes + [extra], "35 W, 42 W", quotes)


def test_partial_conflict_and_filtered_context() -> None:
    quotes = ["AX-1 power 35 W", "AX-2 power 42 W"]
    q, text = "Power AX-1 and AX-2?", "AX-1 35 W, AX-2 42 W"
    conflict = "AX-1 power: 55 W (measured)."
    result = ask(q, quotes + [conflict], text, quotes)
    assert result and "35 W" not in result.text and "AX-2 — 42 W [1]" in result.text
    assert [s.block.text for s in result.sources] == quotes[1:]
    filtered = ask(q, quotes, text, quotes)
    assert filtered and "35 W" in filtered.text
    assert ask("Power AX-1?", quotes + [conflict], "35 W", ["35 W"]) is None


def test_unknown_property_and_text() -> None:
    assert ask("Дальность ПР-5?", ["ПР-5 дальность 90 км"], "90 км", ["90 км"])
    assert ask("Protocol AX-1?", ["AX-1 protocol MQTT"], "MQTT", ["MQTT"])


@pytest.mark.parametrize("part", ["AX-1 power 35 W and 55 W", "AX-1 power 35 W, 55 W (measured)",
                                  "AX-1 power 35 W, power 55 W"])
def test_conflicting_list(part: str) -> None:
    assert ask("Power AX-1?", [part], "35 W", ["35 W"]) is None


def test_wrong_label_and_quote() -> None:
    part = "AX-1 power 35 W, reserve power 35 W"
    assert ask("Power AX-1?", [part], "reserve power 35 W", ["35 W"]) is None
    assert ask("Power AX-1?", [part], "35 W", ["reserve power 35 W"]) is None


def test_filter_before_validation(tmp_path: Path) -> None:
    from contextlib import closing
    from docmind.embeddings import Embedder
    from docmind.indexing import index_document
    from docmind.storage import ChromaStore
    from tools.benchmark import ArtificialEncoder

    model = Embedder(ArtificialEncoder())
    with closing(ChromaStore(tmp_path)) as store:
        for name, part in [("a.txt", "AX-1 power 35 W"), ("b.txt", "AX-1 power: 55 W (measured).")]:
            path = tmp_path / name
            path.write_text(part, encoding="utf-8")
            index_document(path, store, model)
        q = "Power AX-1?"
        raw = json.dumps(dict(answer="35 W", quotes=["35 W"]))
        with patch.object(rag.ollama, "generate", return_value=raw) as gen:
            hits = search.search_documents(q, store, model, hybrid=True, expand=True)
            assert rag.answer_question(q, hits) is None
            hits = search.search_documents(q, store, model, sources=["a.txt"], hybrid=True, expand=True)
            result = rag.answer_question(q, hits)
            assert result and [h.path for h in result.sources] == ["a.txt"]
            assert "55 W" not in gen.call_args.args[1]


@pytest.mark.parametrize("kind,title", [
    ("программы", "«Полярная звезда»"), ("ПРОГРАММЕ", '„Полярная   Звезда“'),
    ("программу", '" ПОЛЯРНАЯ звезда "'), ("программой", '“Полярная звезда”'),
])
def test_named_normalization(kind: str, title: str) -> None:
    q = f"Продолжительность {kind} {title}?"
    parts = ["Продолжительность курса «Полярная звезда» — 9 дней.",
             "Продолжительность программы «Полярная звезда» — 7 дней."]
    answer = ask(q, parts, "7 дней", ["7 дней"])
    assert answer and answer.sources[0].path == "1.txt"
    assert ask(q, parts, "9 дней", ["9 дней"]) is None


@pytest.mark.parametrize("extra,expected", [
    ('Duration of project "Sky" is 8 days.', True),
    ('Cost of project "Sky" is 90 USD.', True),
    ('Duration of project "Sky" is 11 days (measured).', False),
    ('Duration of project "Spring" is 11 days.', True),
    ('Duration of program "Sky" is 11 days.', True),
    ('Duration is 11 days.', False),
])
def test_named_conflicts(extra: str, expected: bool) -> None:
    parts = ['Project "Sky" duration 8 days.', extra]
    assert bool(ask('Duration of project "Sky"?', parts, "8 days", ["8 days"])) == expected


def test_named_quote_owner() -> None:
    parts = ["Продолжительность проекта «Бриз» — 7 дней.", "Продолжительность проекта «Маяк» — 7 дней."]
    q = "Продолжительность проекта «Маяк»?"
    assert ask(q, parts, "7 дней", [parts[0]]) is None
    assert ask(q, parts, "Проект «Бриз» — 7 дней", ["7 дней"]) is None
    result = ask(q, parts, "7 дней", ["7 дней"])
    assert result and result.sources[0].path == "1.txt"


@pytest.mark.parametrize("part", [
    'Course "North" and course "South" duration 8 days.',
    'Course "North". Duration 8 days.',
    'Duration 8 days.',
])
def test_no_implicit_name(part: str) -> None:
    assert ask('Duration of course "North"?', [part], "8 days", ["8 days"]) is None


@pytest.mark.parametrize("extra", ['Pump "Lime" AX-2 power 40 W', 'Pump "Ice" AX-1 power 40 W'])
def test_name_code_disagreement(extra: str) -> None:
    q = 'Power of pump "Lime" AX-1?'
    part = 'Pump "Lime" AX-1 power 35 W'
    assert ask(q, [part], "35 W", ["35 W"])
    assert ask(q, [part, extra], "35 W", ["35 W"]) is None
    assert ask(q, [extra], "40 W", ["40 W"]) is None


def test_named_modes() -> None:
    part = 'Device "Wave" power 10 W, reserve power 22 W'
    q = 'Power of device "Wave"?'
    assert ask(q, [part], "10 W", ["10 W"])
    assert ask(q, [part], "22 W", ["22 W"]) is None
    assert ask('Reserve power of device "Wave"?', [part], "22 W", ["22 W"])


def test_named_text_and_unknown_property() -> None:
    parts = ['Модуль «Ритм» использует MQTT.', 'Модуль «Луч» использует HTTP.']
    assert ask('Протокол модуля «Ритм»?', parts, "MQTT", ["MQTT"])
    assert ask('Протокол модуля «Ритм»?', parts, "HTTP", ["HTTP"]) is None
    assert ask('Дальность модели «Луч»?', ['Модель «Луч» имеет дальность 90 км.'], "90 км", ["90 км"])
    assert ask("Какова мощность?", ["Мощность 70 Вт."], "70 Вт", ["70 Вт"])


def test_quoted_docx_field() -> None:
    hits = [search.SearchResult("a.docx", "d", str(i), i, 0, len(t), TextBlock(t, paragraph=i), .9)
            for i, t in enumerate(["Анна Лунина", "куратор программы"], 1)]
    raw = json.dumps(dict(answer="Лунина", quotes=["Лунина"]))
    with patch.object(rag.ollama, "generate", return_value=raw):
        result = rag.answer_question("Какое значение у поля «куратор программы»?", hits)
        assert result and result.text == "Анна Лунина" and result.sources == (hits[0],)


def test_named_short_list_and_code_before_name() -> None:
    assert ask('Duration of course "North"?', ['Course "North" and "South" duration 8 days.'],
               "8 days", ["8 days"]) is None
    q = 'Power of pump AX-1 "Sky"?'
    assert ask(q, ['Pump AX-1 "Sky" power 10 W'], "10 W", ["10 W"])
    assert ask(q, ['Pump AX-1 "Sea" power 10 W'], "10 W", ["10 W"]) is None


def test_named_filter_before_validation(tmp_path: Path) -> None:
    from contextlib import closing
    from docmind.embeddings import Embedder
    from docmind.indexing import index_document
    from docmind.storage import ChromaStore
    from tools.benchmark import ArtificialEncoder

    model = Embedder(ArtificialEncoder())
    with closing(ChromaStore(tmp_path)) as store:
        for name, days in [("a.txt", 8), ("b.txt", 11)]:
            path = tmp_path / name
            path.write_text(f'Project "Sky" duration {days} days.', encoding="utf-8")
            index_document(path, store, model)
        q = 'Duration of project "Sky"?'
        raw = json.dumps(dict(answer="8 days", quotes=["8 days"]))
        with patch.object(rag.ollama, "generate", return_value=raw) as gen:
            hits = search.search_documents(q, store, model, hybrid=True, expand=True)
            assert rag.answer_question(q, hits) is None
            hits = search.search_documents(q, store, model, sources=["a.txt"], hybrid=True, expand=True)
            result = rag.answer_question(q, hits)
            assert result and [h.path for h in result.sources] == ["a.txt"]
            assert "11 days" not in gen.call_args.args[1]
