"""Жизненный цикл одного снимка BM25. Вызывается под блокировкой ChromaStore."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import TYPE_CHECKING

from . import lexical, lexical_single
from .lexical_index import IndexBudgetExceeded, LexicalIndex

if TYPE_CHECKING:
    from .storage import ChromaStore


@dataclass
class LexicalStats:
    # Счётчики за жизнь хранилища и причины без текстов, путей и запросов.
    builds: int = 0
    hits: int = 0
    misses: int = 0
    invalidations: Counter[str] = field(default_factory=Counter)
    fallbacks: Counter[str] = field(default_factory=Counter)
    structure_bytes: int = 0
    # Последнее лексическое обращение, включая неудачные попытки.
    algorithm: str = "none"
    cache: str = "empty"
    build_ms: float = 0
    search_ms: float = 0
    postings: int = 0
    scans: int = 0
    get_calls: int = 0
    chunk_tokenizations: int = 0
    fallback_reasons: tuple[str, ...] = ()


class LexicalCache:
    def __init__(self) -> None:
        self.index: LexicalIndex | None = None
        self.blocked = False
        self.stats = LexicalStats()

    def invalidate(self, reason: str) -> None:
        if self.index is not None or self.blocked:
            self.stats.invalidations[reason] += 1
        self.index = None
        self.blocked = False
        self.stats.structure_bytes = 0

    def _build(self, store: "ChromaStore") -> None:
        snapshot = store.active.copy()
        expected = set(snapshot.values())
        seen: set[str] = set()

        def rows() -> Iterator[tuple[str, str, str]]:
            self.stats.scans += 1
            for key, text in store.scan(None):
                version, sep, number = key.rpartition(":")
                if not sep or version not in expected or not number.isdecimal():
                    raise ValueError("Повреждён идентификатор чанка в ChromaDB.")
                seen.add(version)
                self.stats.chunk_tokenizations += 1
                yield key, version, text

        start = perf_counter_ns()
        try:
            candidate = LexicalIndex.build(rows())
            store.verify_snapshot(snapshot)
            if seen != expected:
                raise ValueError("В индексе отсутствуют чанки активной версии документа.")
            self.index = candidate
            self.stats.builds += 1
            self.stats.structure_bytes = candidate.structure_bytes
        except IndexBudgetExceeded:
            store.verify_snapshot(snapshot)
            self.blocked = True
        finally:
            self.stats.build_ms = (perf_counter_ns() - start) / 1e6

    def _fallback(self, reason: str) -> None:
        self.stats.fallbacks[reason] += 1
        self.stats.fallback_reasons += (reason,)

    def search(self, store: "ChromaStore", query: str, limit: int,
               sources: list[str] | None) -> list[str]:
        stats = self.stats
        stats.algorithm = "none"
        stats.cache = "empty"
        stats.fallback_reasons = ()
        stats.build_ms = stats.search_ms = 0
        stats.scans = stats.get_calls = stats.chunk_tokenizations = stats.postings = 0
        versions = store._versions(sources) if sources else None
        if not store.active:
            return []
        if self.index is not None:
            stats.hits += 1
            stats.cache = "hit"
        elif not self.blocked:
            stats.misses += 1
            stats.cache = "miss"
            self._build(store)
        else:
            stats.cache = "blocked"

        def scan() -> Iterator[tuple[str, str]]:
            stats.scans += 1
            for pair in store.scan(sources):
                stats.chunk_tokenizations += 1
                yield pair

        start = perf_counter_ns()
        try:
            if self.index is not None:
                try:
                    result = self.index.search(query, limit, versions)
                except IndexBudgetExceeded:
                    self._fallback("query_budget")
                else:
                    stats.algorithm = "inverted"
                    stats.postings = result.postings_read
                    return [key for key, _ in result.hits]
            else:
                self._fallback("build_budget")
            # Новый обход запускается после выхода из except, без удержания
            # временных буферов предыдущей попытки через traceback.
            try:
                keys = lexical_single.bm25_single_pass(query, scan, limit)
            except lexical_single.MatchBudgetExceeded:
                self._fallback("match_budget")
            else:
                stats.algorithm = "single_pass"
                return keys
            keys = lexical.bm25(query, scan, limit)
            stats.algorithm = "reference"
            return keys
        finally:
            stats.search_ms = (perf_counter_ns() - start) / 1e6
