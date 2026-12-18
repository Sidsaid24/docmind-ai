"""Проверки снимка без чтения пользовательских данных и загрузки моделей."""

import heapq
import random
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from docmind import lexical, lexical_index, lexical_single
from docmind.lexical_index import IndexBudgetExceeded, LexicalIndex

Rows = list[tuple[str, str, str]]
ROWS = [("z", "a", "Ёж ёж RX-4003 кафедра"), ("x", "b", "ток ток ток"),
        ("b", "b", "C++ C# CAN-FD 1,25"), ("e", "c", ""),
        ("a", "a", "Ёж ёж RX-4003 кафедра"), ("j", "c", "rx-40030 ток DOC-2026-015")]


def compare(rows: Rows, index: LexicalIndex, query: str, k: int, scope: list[str] | None) -> None:
    def scan() -> Iterator[tuple[str, str]]:
        return ((key, text) for key, version, text in rows if scope is None or version in scope)

    hits = index.search(query, k, scope).hits
    for module, algorithm in ((lexical, lexical.bm25), (lexical_single, lexical_single.bm25_single_pass)):
        scores = []

        def capture(limit: int, pairs: Iterator[tuple[float, str]]) -> list[tuple[float, str]]:
            best = heapq.nsmallest(limit, pairs)
            scores.extend(-value for value, _ in best)
            return best

        with patch.object(module, "heapq", SimpleNamespace(nsmallest=capture)):
            keys = algorithm(query, scan, k)
        assert [key for key, _ in hits] == keys
        assert [value for _, value in hits] == pytest.approx(scores, rel=1e-12, abs=0)


@pytest.mark.parametrize("k", [1, 3, 5, 10, 20, 40])
@pytest.mark.parametrize("scope", [None, [], ["a"], ["b", "c"], ["c", "a", "a"]])
def test_scores_and_scopes(k: int, scope: list[str] | None) -> None:
    index = LexicalIndex.build(iter(ROWS))
    for query in ("", "и в на", "?!", "нет", "ёж ёж кафедры", "ток",
                  "RX-4003", "DOC-2026-015", "CAN-FD C++ C# 1.25", "ёж ток"):
        compare(ROWS, index, query, k, scope)
    assert index.search("ёж", 1).hits[0][0] == "a"


@pytest.mark.parametrize("seed", [1, 42, 242])
def test_random(seed: int) -> None:
    rng = random.Random(seed)
    vocabulary = "C++ RX-1 RX-10 ток вода ёж кафедра кафедры 0,1 CAN-FD".split()
    for n in (0, 1, 129, 300):
        rows = [(str(i), str(i % 4), "частый " + " ".join(rng.choices(vocabulary, k=rng.randrange(40))))
                for i in range(n)]
        if rows:
            rows.append(("rare", "0", "редкий"))
        index = LexicalIndex.build(rows)
        for q in ["редкий частый", "вода ёж RX-1 0.1 ток", "нет", "частый частый"]:
            for scope in (None, ["0", "3"] if n > 3 else None):
                compare(rows, index, q, rng.choice([1, 3, 20, 40]), scope)


def test_one_scan_no_access_after_build() -> None:
    store = Mock()
    store.collection.get.return_value = iter(ROWS)
    store.scan.side_effect = store.collection.get
    with patch.object(lexical, "lexical_terms", wraps=lexical.lexical_terms) as terms:
        index = LexicalIndex.build(store.scan())
        assert terms.call_count == len(ROWS)
        store.scan.side_effect = store.collection.get.side_effect = AssertionError("повторный доступ")
        terms.reset_mock()
        questions = ["ёж", "ёж", "ток", "RX-4003"]
        for q in questions:
            assert index.search(q, 5).hits
        assert [call.args[0] for call in terms.call_args_list] == questions
        store.scan.assert_called_once()
        store.collection.get.assert_called_once()


def test_independent_and_empty() -> None:
    left = LexicalIndex.build([("x", "a", "ток")])
    right = LexicalIndex.build([("x", "a", "вода")])
    assert left.search("ток", 5).hits and not right.search("ток", 5).hits
    assert not LexicalIndex.build([("x", "a", "")]).search("ток", 5).hits
    with pytest.raises(ValueError):
        left.search("ток", 5, ["missing"])


@pytest.mark.parametrize("bad", [("z", "b", "дубль"), ("", "a", "x"), ("key", "", "x"),
                                 ("key", "a", None), ("bad",), "bad"])
def test_bad_row(bad: object) -> None:
    with pytest.raises(ValueError):
        LexicalIndex.build([*ROWS, bad])


def test_failure_never_publishes() -> None:
    def broken() -> Iterator[tuple[str, str, str]]:
        yield from ROWS
        raise OSError("read")

    old = current = LexicalIndex.build(ROWS)
    with pytest.raises(OSError):
        current = LexicalIndex.build(broken())
    with pytest.raises(IndexBudgetExceeded):
        current = LexicalIndex.build(ROWS, budget=old.structure_bytes // 2)
    with pytest.raises(IndexBudgetExceeded):
        current = LexicalIndex.build(ROWS, temporary_budget=300)
    assert current is old and current.search("ток", 1).hits


def test_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lexical_index, "_UINT_MAX", 1)
    with pytest.raises(OverflowError):
        LexicalIndex.build([("k", "a", "ток ток")])
    with pytest.raises(OverflowError):
        LexicalIndex.build([(str(i), "a", "") for i in range(3)])


def test_query_budget_keeps_snapshot() -> None:
    index = LexicalIndex.build([("k", "a", "ток")], temporary_budget=2048)
    with pytest.raises(IndexBudgetExceeded):
        index.search("ток " * 50, 5)
    assert index.search("ток", 5).hits
