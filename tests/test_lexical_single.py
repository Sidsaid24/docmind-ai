"""Сравнение с неизменённым двухпроходным BM25, без моделей и ChromaDB."""
import heapq
import random
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from docmind import lexical, lexical_single
from docmind.lexical_single import MatchBudgetExceeded, bm25_single_pass


def equivalent(rows: list[tuple[str, str]], query: str, limit: int) -> list[str]:
    results = []
    for module, algorithm in [(lexical, lexical.bm25), (lexical_single, bm25_single_pass)]:
        scores = []

        def capture(k: int, candidates: Iterator[tuple[float, str]]) -> list[tuple[float, str]]:
            scores.extend(candidates)
            return heapq.nsmallest(k, scores)

        with patch.object(module, "heapq", SimpleNamespace(nsmallest=capture)):
            keys = algorithm(query, lambda: iter(rows), limit)
        results.append((keys, dict((key, -value) for value, key in scores)))
    (reference, expected), (single, actual) = results
    assert single == reference
    assert actual == pytest.approx(expected, rel=1e-12, abs=0)
    return single


@pytest.mark.parametrize("query", ["", "???", "и в на", "нет", "ёж ёж", "кафедры",
                                  "RX-4003 CAN-FD", "C++ C# 1.25", "25", "DOC-2026-015"])
@pytest.mark.parametrize("limit", [1, 3, 5, 10, 20, 40])
def test_equivalence(query: str, limit: int) -> None:
    rows = [("z", "Ёж ёж кафедра RX-4003"), ("a", "Ёж ёж кафедра RX-4003"),
            ("d", "rx-40030 125 CAN-FD"), ("e", "C++ 1,25 C# DOC-2026-015"), ("x", "")]
    keys = equivalent(rows, query, limit)
    if query == "ёж ёж":
        assert keys == ["a", "z"][:limit]


@pytest.mark.parametrize("seed", [12, 42, 75])
def test_random_corpora(seed: int) -> None:
    rng = random.Random(seed)
    vocabulary = "C++ CAN-FD 12,5 Кафедра кафедры RX-1 RX-10 ток вода ёж 8".split()
    for n in (0, 1, 17, 129):
        rows = [(str(i), "частый " + " ".join(rng.choices(vocabulary, k=rng.randrange(45))))
                for i in range(n)]
        if rows:
            rows.append(("rare", "редкий"))
        for query in ("редкий частый", "вода ёж 12.5 RX-1 C++", "нет", "частый частый"):
            equivalent(rows, query, rng.choice([1, 5, 20, 40]))


@pytest.mark.parametrize("query,passes", [("и", 0), ("", 0), ("ток", 1), ("нет", 1)])
def test_one_shot(query: str, passes: int) -> None:
    rows = [("z", "ток ток"), ("b", "вода"), ("a", "ток")]
    reader = Mock(return_value=iter(rows))
    with patch.object(lexical, "lexical_terms", wraps=lexical.lexical_terms) as terms:
        keys = bm25_single_pass(query, reader, 5)
    assert reader.call_count == passes
    assert [c.args[0] for c in terms.call_args_list[2:]] == [t for _, t in rows] * passes
    assert keys == (["z", "a"] if query == "ток" else [])


def test_no_partial_results() -> None:
    def broken() -> Iterator[tuple[str, str]]:
        yield "a", "ток"
        raise OSError("read")

    with pytest.raises(OSError, match="read"):
        bm25_single_pass("ток", broken, 1)
    reader = Mock(side_effect=lambda: ((str(i), "ток") for i in range(100)))
    with pytest.raises(MatchBudgetExceeded):
        bm25_single_pass("ток", reader, 1, budget_bytes=1024)
    assert reader.call_count == 1
    assert bm25_single_pass("нет", reader, 1, budget_bytes=0) == []
