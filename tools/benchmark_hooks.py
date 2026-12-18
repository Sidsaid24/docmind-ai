"""Локальные измерители для однопоточного benchmark. Выйдя из блока, снимаем обёртки."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

from docmind import indexing, ollama, rag, search
from docmind.embeddings import Embedder
from docmind.lexical_index import LexicalIndex
from docmind.models import TextChunk
from docmind.storage import ChromaStore
from tools.benchmark_metrics import Metrics, Monitor


def capture_ollama(metrics: Metrics, result: dict[str, object]) -> None:
    for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration",
                "prompt_eval_count", "eval_count"):
        value = result.get(key)
        if type(value) is not int or value < 0:
            value = None
        if key.endswith("_count"):
            metrics.record("ollama_" + key, value, "tokens")
        else:
            metrics.record("ollama_" + key, None if value is None else value / 1e6)


@contextmanager
def observe(metrics: Metrics, monitor: Monitor, store: ChromaStore,
            model: Embedder) -> Iterator[None]:
    def timed(fn: Callable, name: str) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if name not in ("metadata_refresh", "inverted_search"):
                monitor.check()
            with metrics.time(name):
                result = fn(*args, **kwargs)
            if name == "bm25":
                stats = store.lexical.stats
                metrics.record("bm25_algorithm_" + stats.algorithm, 1, "flag")
                metrics.record("bm25_cache_" + stats.cache, 1, "flag")
                metrics.record("bm25_build", stats.build_ms)
                metrics.record("bm25_search", stats.search_ms)
                metrics.record("bm25_structure", stats.structure_bytes, "bytes")
                for key in ("builds", "hits", "misses", "postings", "scans", "get_calls", "chunk_tokenizations"):
                    metrics.record("bm25_" + key, getattr(stats, key), "count")
                for reason, count in stats.invalidations.items():
                    metrics.record("bm25_invalidations_" + reason, count, "count")
                for reason, count in stats.fallbacks.items():
                    metrics.record("bm25_fallbacks_" + reason, count, "count")
            return result
        return wrapper

    chunk_document = indexing.chunk_document
    post = ollama._post
    generate = ollama.generate
    answer = rag.answer_question
    generated_at = None

    def chunks(*args: Any, **kwargs: Any) -> Iterator[TextChunk]:
        # Засекаем только next(), а не время ожидания между пакетами E5 и Chroma.
        iterator = chunk_document(*args, **kwargs)
        elapsed = 0
        count = 0
        while True:
            start = perf_counter_ns()
            item = next(iterator, None)
            elapsed += perf_counter_ns() - start
            if item is None:
                metrics.record("chunking", elapsed / 1e6)
                metrics.record("chunks", count, "chunks")
                return
            count += 1
            yield item

    def request(endpoint: str, *args: Any, **kwargs: Any) -> dict:
        monitor.check()
        with metrics.time("ollama_" + endpoint):
            result = post(endpoint, *args, **kwargs)
        if endpoint == "chat":
            capture_ollama(metrics, result)
        return result

    def generation(*args: Any, **kwargs: Any) -> str:
        nonlocal generated_at
        result = generate(*args, **kwargs)
        generated_at = perf_counter_ns()
        return result

    def validation(*args: Any, **kwargs: Any) -> rag.Answer | None:
        nonlocal generated_at
        generated_at = None
        try:
            result = answer(*args, **kwargs)
        except ollama.OllamaError:
            if generated_at is not None:
                metrics.record("validation", None, status="error")
            raise
        if generated_at is not None:
            metrics.record("validation", (perf_counter_ns() - generated_at) / 1e6)
        return result

    # Один агрегат за запрос вместо строки отчёта для каждого кандидата.
    original_result = search._result
    original_search = search._search
    result_ns = 0

    def result_item(*args: Any, **kwargs: Any) -> search.SearchResult:
        nonlocal result_ns
        start = perf_counter_ns()
        item = original_result(*args, **kwargs)
        result_ns += perf_counter_ns() - start
        return item

    def assembled(*args: Any, **kwargs: Any) -> list[search.SearchResult]:
        nonlocal result_ns
        result_ns = 0
        hits = original_search(*args, **kwargs)
        metrics.record("result_items", result_ns / 1e6)
        return hits

    fetch = store.fetch

    def fetched(*args: Any, **kwargs: Any) -> Iterator:
        # fetch — генератор. Время потребителя между next() исключено.
        iterator = fetch(*args, **kwargs)
        elapsed = 0
        while True:
            start = perf_counter_ns()
            item = next(iterator, None)
            elapsed += perf_counter_ns() - start
            if item is None:
                metrics.record("fetch_chunks", elapsed / 1e6)
                return
            yield item

    with ExitStack() as stack:
        stack.enter_context(patch.object(store, "fetch", fetched))
        stack.enter_context(patch.object(search, "_result", result_item))
        stack.enter_context(patch.object(search, "_search", assembled))
        for obj, attr, name in [
            (indexing, "load_document", "extract"),
            (model, "_batch", "embedding_batch"),
            (store.collection, "upsert", "chroma_upsert"),
            (store, "_refresh", "metadata_refresh"),
            (LexicalIndex, "search", "inverted_search"),
            (search, "_rerank", "rerank"),
            (store, "query", "chroma_query"),
            (store, "lexical_search", "bm25"), (search, "fuse", "rrf"),
            (search, "with_neighbors", "neighbors"), (rag, "_context", "context"),
        ]:
            stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), name)))
        stack.enter_context(patch.object(indexing, "chunk_document", chunks))
        stack.enter_context(patch.object(ollama, "_post", request))
        stack.enter_context(patch.object(ollama, "generate", generation))
        stack.enter_context(patch.object(rag, "answer_question", validation))
        yield


def counters(store: ChromaStore) -> dict[str, int]:
    stats = store.lexical.stats
    return dict(metadata_checks=store.metadata_checks, builds=stats.builds,
                hits=stats.hits, misses=stats.misses,
                invalidations=sum(stats.invalidations.values()), fallbacks=sum(stats.fallbacks.values()),
                **{"invalidations_" + k: v for k, v in stats.invalidations.items()},
                **{"fallbacks_" + k: v for k, v in stats.fallbacks.items()})


@contextmanager
def operation(metrics: Metrics, store: ChromaStore, name: str) -> Iterator[None]:
    """Дельты только для одной внешней операции, включая выход из read_snapshot."""
    before = counters(store)
    start = len(metrics.rows)
    with metrics.time(name):
        yield
    elapsed = sum(row["value"] for row in metrics.rows[start:]
                  if row["metric"] == "metadata_refresh" and row["status"] == "ok")
    metrics.record(name + "_metadata_ms", elapsed)
    for key, value in counters(store).items():
        metrics.record(name + "_" + key + "_total", value, "count")
        metrics.record(name + "_" + key + "_delta", value - before.get(key, 0), "count")
