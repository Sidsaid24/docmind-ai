"""Профилирование рабочего BM25 на проверенной копии синтетического индекса."""
import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter_ns
from types import ModuleType, SimpleNamespace
from typing import TextIO
from unittest.mock import patch

from chromadb.errors import ChromaError

from docmind import __version__, indexing, lexical, lexical_single
from docmind.documents import DocumentError
from docmind.embeddings import Embedder, EmbeddingError
from docmind.storage import ChromaStore
from docmind.lexical_index import IndexBudgetExceeded, LexicalIndex
from tools import benchmark, benchmark_diagnostics as diag
from tools.benchmark_corpus import SEED, create_document
from tools.benchmark_metrics import MIB, Metrics, Monitor, StopRun, _command, system_memory

RUNS = {3: "run-zuvg8mt2", 10: "run-fm9ub2y_", 50: "run-azx7bg81", 100: "run-bcac6s2h"}
LIMIT = 20  # max(20, 2 * Top-K) при Top-K=5


class Profile:
    """Один монотонный таймер. Каждый интервал относится ровно к одной стадии."""

    def __init__(self) -> None:
        self.times: Counter[tuple[int, str]] = Counter()
        self.pages: list[dict] = []
        self.calls = self.chunks = self.phase = 0
        self.stage = "setup"
        self.last = 0

    def switch(self, stage: str, phase: int | None = None) -> None:
        now = perf_counter_ns()
        self.times[self.phase, self.stage] += now - self.last
        self.last, self.stage = now, stage
        if phase is not None:
            self.phase = phase

    def row(self) -> dict:
        if self.phase == 1:  # Нет совпадений, формула IDF не выполнялась.
            self.times[1, "scan"] += self.times.pop((1, "idf"), 0)
        return dict(total_ns=sum(self.times.values()), passes=self.phase,
                    pass_ns=[sum(v for (p, _), v in self.times.items() if p == n)
                             for n in range(1, self.phase + 1)],
                    exclusive_ns={f"{p}_{s}": t for (p, s), t in self.times.items()},
                    get_calls=len(self.pages), chunks=self.chunks, lexical_calls=self.calls,
                    pages=self.pages)


def scan(store: ChromaStore, versions: list[str], size: int, monitor: Monitor,
         profile: Profile | None = None) -> Iterator[tuple[str, str]]:
    """Пагинация ChromaStore._pages с изменяемым размером, включая пустую последнюю страницу."""
    if profile:
        profile.switch("scan", 1 if not profile.phase else 2)
    offset = 0
    while versions:
        monitor.check()
        if size == 1024 and isinstance(monitor, DiagnosticMonitor) and monitor.samples[-1].get("large_page_ok") is False:
            raise StopRun("memory_1024")
        if profile:
            profile.switch("read")
            start = profile.last
        page = store.collection.get(where={"version": {"$in": versions}}, limit=size,
                                    offset=offset, include=["documents"])
        if profile:
            profile.switch("scan")
            profile.pages.append(dict(pass_no=profile.phase, offset=offset, rows=len(page["ids"]),
                                      ns=profile.last-start))
        for pair in zip(page["ids"], page["documents"], strict=True):
            if profile:
                profile.chunks += 1
            yield pair
            if profile:
                profile.switch("scan")
        if len(page["ids"]) < size:
            break
        offset += size
    if profile and profile.phase == 1:
        profile.switch("idf")


def profile_query(store: ChromaStore, versions: list[str], size: int, query: str,
                  monitor: Monitor) -> tuple[list[str], dict]:
    """Обёртки действуют только в однопоточном диагностическом процессе."""
    timer = Profile()
    original_terms, original_tokens = lexical.lexical_terms, lexical.tokens

    def tokens(text: str) -> list[str]:
        timer.switch("tokenize")
        result = original_tokens(text)
        timer.switch("normalize_terms")
        return result

    def terms(text: str) -> list[str]:
        timer.calls += 1
        words = original_terms(text)
        timer.switch(("setup", "df", "score")[timer.phase])
        return words

    def counter(*args: list[str]) -> Counter:
        if not args:  # Инициализация DF до первого прохода.
            return Counter()
        timer.switch("tf")
        result = Counter(*args)
        timer.switch("score")
        return result

    def select(limit: int, scores: Iterable[tuple[float, str]]) -> list[tuple[float, str]]:
        # nsmallest потребляет ленивый scores(). Считаем только время между выдачами.
        def candidates() -> Iterator[tuple[float, str]]:
            for item in scores:
                timer.switch("select")
                yield item
                timer.switch("score")
            timer.switch("select")

        timer.switch("select", 2)
        return heapq.nsmallest(limit, candidates())

    with (patch.object(lexical, "tokens", tokens), patch.object(lexical, "lexical_terms", terms),
          patch.object(lexical, "Counter", counter),
          patch.object(lexical, "heapq", SimpleNamespace(nsmallest=select))):
        timer.last = start = perf_counter_ns()
        keys = lexical.bm25(query, lambda: scan(store, versions, size, monitor, timer), LIMIT)
        timer.switch("done")
        row = timer.row()
        assert row["total_ns"] == timer.last - start
    return keys, row


def corpus_stats(rows: Iterable[tuple[str, str]]) -> dict:
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    count = length = maximum = key_bytes = 0
    for key, text in rows:
        words = lexical.lexical_terms(text)
        count += 1
        length += len(words)
        maximum = max(maximum, len(words))
        key_bytes += sys.getsizeof(key)
        tf.update(words)
        df.update(set(words))
    pairs = sum(df.values())
    # Два uint32 на вхождение, длина и номер версии на чанк, смещения терминов.
    arrays = 8 * pairs + 8 * count + 4 * (len(df) + 1)
    overhead = (sys.getsizeof(df) + sum(sys.getsizeof(t) for t in df)
                + len(df) * sys.getsizeof(0) + key_bytes + sys.getsizeof([None] * count))
    return dict(chunks=count, tokens=length, vocabulary=len(df), pairs=pairs,
                avg_length=length/count if count else None, max_length=maximum,
                tf_histogram=dict(Counter(tf.values())), df_histogram=dict(Counter(df.values())),
                estimated_arrays_bytes=arrays, estimated_python_bytes=overhead)


def provenance() -> dict:
    root = benchmark.ROOT
    paths = [root / "pyproject.toml", *root.glob("docmind/*.py"), *root.glob("tools/benchmark*.py")]
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain", "-uall"],
                                         cwd=root, text=True).splitlines()
    except (OSError, subprocess.SubprocessError):
        return dict(head=None, changes=None, sha256=digest, files=files)
    # Не записываем имена посторонних локальных файлов.
    return dict(head=head, changes=dict(Counter(line[:2] for line in status)),
                source_changes=[line for line in status if line[3:] in files],
                sha256=digest, files=files)


@contextmanager
def exclusive(directory: Path) -> Iterator[None]:
    """Блокировка ОС освобождается и при аварийном завершении процесса."""
    lock = directory.parent / ".bm25.lock"
    if lock.is_symlink():
        raise StopRun("unsafe_lock")
    with lock.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise StopRun("busy") from exc
        yield


def enough_memory(monitor: Monitor) -> bool:
    """Для 1024 нужны подтверждённый запас свободной RAM и отсутствие роста Swap."""
    if monitor.samples[-1]["swap_delta_bytes"] != 0:
        return False
    if sys.platform == "darwin":
        raw = _command("/usr/bin/vm_stat") or ""
        pages = re.search(r"Pages free:\s+(\d+)", raw)
        size = re.search(r"page size of (\d+)", raw)
        return bool(pages and size and int(pages[1]) * int(size[1]) >= 256 * MIB
                    and system_memory()["pressure_level"] == 1)
    try:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return False
    return free >= 256 * MIB


class DiagnosticMonitor(Monitor):
    """Проверяем запас для крупных страниц вне измеряемого потока."""

    def __init__(self, directory: Path, large_pages: bool) -> None:
        super().__init__(directory, 512, 2048)
        self.guard_pressure = sys.platform == "darwin"
        self.large_pages = large_pages

    def sample(self) -> None:
        super().sample()
        if self.large_pages:
            self.samples[-1]["large_page_ok"] = enough_memory(self)

    def check(self) -> None:
        super().check()
        if self.thread.ident and not self.done.is_set() and not self.thread.is_alive():
            raise StopRun("monitor_error")


def record(metrics: Metrics, row: dict) -> None:
    metrics.record("bm25_profile", row["total_ns"]/1e6)
    for name, duration in row["exclusive_ns"].items():
        metrics.record("own_" + name, duration/1e6)
    for i, duration in enumerate(row["pass_ns"], 1):
        metrics.record(f"pass_{i}", duration/1e6)
    for key in ("passes", "get_calls", "chunks", "lexical_calls"):
        metrics.record(key, row[key], "count")
    for n in range(1, row["passes"] + 1):
        pages = [p for p in row["pages"] if p["pass_no"] == n and p["rows"]]
        for label, page in zip(("first", "middle", "last"), (pages[0], pages[len(pages)//2], pages[-1])):
            metrics.record(f"page_{n}_{label}", page["ns"]/1e6)


Scan = Callable[[], Iterator[tuple[str, str]]]
Algorithm = Callable[[str, Scan, int], list[str]]


def counted_search(module: ModuleType, algorithm: Algorithm, query: str, reader: Scan,
                   limit: int) -> dict:
    """Отдельный вызов для счётчиков и оценок. Не входит в замер задержки."""
    counts = dict(passes=0, chunks=0, lexical_calls=0)
    scores: list[float] = []
    original = lexical.lexical_terms

    def counted_scan() -> Iterator[tuple[str, str]]:
        counts["passes"] += 1
        for row in reader():
            counts["chunks"] += 1
            yield row

    def terms(text: str) -> list[str]:
        counts["lexical_calls"] += 1
        return original(text)

    def select(k: int, pairs: Iterable[tuple[float, str]]) -> list[tuple[float, str]]:
        selected = heapq.nsmallest(k, pairs)
        scores.extend(-value for value, _ in selected)
        return selected

    with (patch.object(lexical, "lexical_terms", terms),
          patch.object(module, "heapq", SimpleNamespace(nsmallest=select))):
        keys = algorithm(query, counted_scan, limit)
    if len(keys) != len(scores):
        raise ValueError("missing_scores")
    return dict(**counts, keys=keys, scores=scores)


def build_index(store: ChromaStore, size: int, monitor: Monitor, metrics: Metrics) -> LexicalIndex:
    metrics.phase = monitor.stage = f"inverted_build_{size}"
    counts = Counter()
    versions = store._versions(None)
    active = set(versions)

    def rows() -> Iterator[tuple[str, str, str]]:
        counts["passes"] += 1
        for key, text in scan(store, versions, size, monitor):
            version, sep, number = key.rpartition(":")
            if not sep or version not in active or not number.isdecimal():
                raise ValueError("invalid_version")
            counts["chunks"] += 1
            yield key, version, text

    original_get = store.collection.get
    original_terms = lexical.lexical_terms

    def get(**kwargs: object) -> dict:
        counts["get_calls"] += 1
        return original_get(**kwargs)

    def terms(text: str) -> list[str]:
        counts["chunk_tokenizations"] += 1
        return original_terms(text)

    with (patch.object(store.collection, "get", get), patch.object(lexical, "lexical_terms", terms),
          metrics.time("build_ms")):
        index = LexicalIndex.build(rows())
    for name in ("passes", "chunks", "get_calls", "chunk_tokenizations"):
        metrics.record(name, counts[name], "count")
    metrics.record("structure_bytes", index.structure_bytes, "bytes")
    metrics.record("temporary_bytes", index.build_temporary_bytes, "bytes")
    return index


def index_observation(index: LexicalIndex, store: ChromaStore, scope: list[str] | None,
                      query: str, monitor: Monitor, metrics: Metrics, phase: str) -> dict:
    metrics.phase = monitor.stage = f"inverted_{phase}"
    monitor.check()
    with metrics.time("bm25_plain"):
        result = index.search(query, LIMIT, scope)
    latency = metrics.rows[-1]["value"]
    # Счётчики отдельного контрольного вызова. Не сохраняем аргументы в Mock.
    calls = Counter()
    original = lexical.lexical_terms

    def terms(text: str) -> list[str]:
        calls["lexical_calls"] += 1
        if text != query:
            calls["chunk_tokenizations"] += 1
        return original(text)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise ValueError("unexpected_corpus_access")

    with (patch.object(store, "scan", forbidden), patch.object(store.collection, "get", forbidden),
          patch.object(lexical, "lexical_terms", terms)):
        check = index.search(query, LIMIT, scope)
    if check != result or calls["chunk_tokenizations"] or calls["lexical_calls"] != 1:
        raise ValueError("unexpected_index_work")
    keys = [key for key, _ in result.hits]
    return dict(algorithm="inverted", phase=phase, latency_ms=latency, plain_keys=keys, keys=keys,
                scores=[score for _, score in result.hits], passes=0, chunks=0, get_calls=0,
                lexical_calls=calls["lexical_calls"], chunk_tokenizations=0,
                postings_read=result.postings_read, temporary_bytes=result.temporary_bytes)


def compare(store: ChromaStore, selected: list[str], size: int, query: str, expected: list[str],
            monitor: Monitor, metrics: Metrics, log: TextIO, iteration: int, chunks: int,
            index: LexicalIndex | None = None, filtered: bool = False) -> None:
    algorithms = [("reference", lexical, lexical.bm25),
                  ("single_pass", lexical_single, lexical_single.bm25_single_pass)]
    if iteration % 2:
        algorithms.reverse()
    phase = metrics.phase
    rows = {}
    if index is not None:
        row = index_observation(index, store, selected if filtered else None, query, monitor, metrics, phase)
        row.update(iteration=iteration, size=size, collection_chunks=chunks, versions=len(selected))
        rows["inverted"] = row
    for name, _, algorithm in algorithms:
        monitor.check()
        metrics.phase = monitor.stage = f"{name}_{phase}"
        with metrics.time("bm25_plain"):
            keys = algorithm(query, lambda: scan(store, selected, size, monitor), LIMIT)
        rows[name] = dict(algorithm=name, phase=phase, iteration=iteration, size=size,
                          collection_chunks=chunks, versions=len(selected),
                          latency_ms=metrics.rows[-1]["value"], plain_keys=keys)

    for name, module, algorithm in algorithms:
        monitor.check()
        monitor.stage = f"counts_{name}_{phase}"
        profile = Profile()
        result = counted_search(module, algorithm, query,
                                lambda: scan(store, selected, size, monitor, profile), LIMIT)
        rows[name].update(result, get_calls=len(profile.pages))
        if index is not None:
            rows[name]["chunk_tokenizations"] = result["lexical_calls"] - 2

    ref, new = rows["reference"], rows["single_pass"]
    ranking = all(row["keys"] == row["plain_keys"] == expected for row in rows.values())
    equal = ranking and all(
        math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)
        for name, row in rows.items() if name != "reference"
        for a, b in zip(ref["scores"], row["scores"], strict=True)
    )
    for name, row in rows.items():
        del row["plain_keys"]
        metrics.phase = f"{name}_{phase}"
        for field in ("passes", "chunks", "lexical_calls", "get_calls"):
            metrics.record(field, row[field], "count")
        if index is not None:
            metrics.record("chunk_tokenizations", row["chunk_tokenizations"], "count")
            if name == "inverted":
                metrics.record("postings_read", row["postings_read"], "count")
                metrics.record("temporary_bytes", row["temporary_bytes"], "bytes")
        metrics.record("same_ranking", int(ranking), "flag")
        metrics.record("same_scores", int(equal), "flag")
        print(json.dumps(dict(**row, same_ranking=ranking, same_scores=equal)), file=log, flush=True)
    if not equal or new["passes"] > 1:
        raise ValueError("comparison_mismatch")


def measure(store: ChromaStore, args: argparse.Namespace, monitor: Monitor,
            metrics: Metrics, env: dict, directory: Path) -> None:
    sources = sorted(store.active)
    versions = store._versions(None)
    queries = [("identifier", "Какое рабочее давление у станции RX-4003?", None),
               ("common", "контур температура", None), ("rare", "BX-001", None),
               ("missing", "ZZZ-999999", None), ("single", "давление", sources[:1]),
               ("subset", "давление", sources[:max(2, len(sources)//2)])]
    if args.compare_index:
        queries.insert(1, ("repeat", queries[0][1], None))
        queries.insert(2, ("different", "Рабочее давление RX-4001", None))
    env["query_order"] = queries
    monitor.stage = "statistics"
    stats = corpus_stats(scan(store, versions, 128, monitor))
    env["chunks"] = stats["chunks"]
    (directory / "corpus.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    control_id = next(scan(store, store._versions(sources[:1]), 128, monitor))[0]
    # Стандартный алгоритм и стандартная пагинация служат эталоном.
    expected = {}
    for name, query, scope in queries:
        monitor.check()
        monitor.stage = "reference_" + name
        metrics.phase = name
        with metrics.time("reference_128"):
            expected[name] = lexical.bm25(query, lambda: store.scan(scope), LIMIT)

    filename = "comparison.jsonl" if args.compare else "queries.jsonl"
    if args.compare_index:
        filename = "index_comparison.jsonl"
    with (directory / filename).open("x", encoding="utf-8") as log:
        for size in args.pages:
            monitor.check()
            if size == 1024 and not enough_memory(monitor):
                env["skipped_pages"] = [size]
                continue
            index = build_index(store, size, monitor, metrics) if args.compare_index else None
            if index is not None and index.chunks != stats["chunks"]:
                raise ValueError("index_size_mismatch")
            for i in range(args.repeats + 1):
                phase = "first" if not i else "warm"
                # Одинаковая первая страница при разном числе реальных версий фильтра.
                for count in sorted({1, len(sources)//2, len(sources)}):
                    monitor.check()
                    metrics.phase = monitor.stage = f"filter_{count}_{size}_{phase}"
                    subset = store._versions(sources[:count])
                    with metrics.time("filter_get"):
                        page = store.collection.get(where={"version": {"$in": subset}},
                                                    ids=[control_id], include=["documents"])
                    if page["ids"] != [control_id]:
                        raise ValueError("filter_mismatch")
                    metrics.record("filter_rows", len(page["ids"]), "count")
                for name, query, scope in queries:
                    monitor.check()
                    metrics.phase = monitor.stage = f"{name}_{size}_{phase}"
                    selected = store._versions(scope)
                    if args.compare or args.compare_index:
                        compare(store, selected, size, query, expected[name], monitor, metrics, log,
                                i, stats["chunks"], index, scope is not None)
                        continue
                    with metrics.time("bm25_plain"):
                        plain = lexical.bm25(query, lambda: scan(store, selected, size, monitor), LIMIT)
                    monitor.check()
                    keys, row = profile_query(store, selected, size, query, monitor)
                    row.update(name=name, iteration=i, size=size, versions=len(selected),
                               same_ranking=keys == plain == expected[name], candidates=len(keys))
                    print(json.dumps(row), file=log, flush=True)
                    record(metrics, row)
                    if not row["same_ranking"]:
                        raise ValueError("ranking_mismatch")
            del index  # Не держим предыдущий снимок при построении следующего.


def run(args: argparse.Namespace) -> int:
    directory = benchmark.new_run()
    print(directory.relative_to(benchmark.ROOT), flush=True)
    monitor = DiagnosticMonitor(directory, 1024 in args.pages)
    metrics = Metrics()
    source = None if args.smoke else RUNS[args.size]
    env = dict(profile=vars(args), source=source, python=platform.python_version(),
               machine=platform.machine(), os=platform.system(), release=platform.release(),
               docmind=__version__, seed=SEED, git=provenance(), limit=LIMIT,
               swap_mib=512, reserve_mib=2048, models=[],
               packages={name: benchmark.package_version(name) for name in
                         ("chromadb", "numpy", "pypdf", "python-docx", "torch",
                          "sentence-transformers", "transformers")})
    status = "failed"
    try:
        with exclusive(directory), monitor.watch():
            if monitor.samples[0]["swap_bytes"] is None:
                raise StopRun("swap_unavailable")
            benchmark.check_run(directory)
            if source:
                monitor.stage = "copy"
                original = directory.parent / source
                cases = diag.validated_copy(original, directory, monitor, expected_size=args.size)
            monitor.check()
            with closing(ChromaStore(directory)) as store:
                monitor.stage = "verify"
                if source:
                    diag.catalog(original, cases, store)
                else:
                    folder = directory / "documents"
                    folder.mkdir()
                    model = Embedder(benchmark.ArtificialEncoder())
                    for n in range(1, 4):
                        monitor.check()
                        path, _ = create_document(folder, n, small=True)
                        indexing.index_document(path, store, model)
                measure(store, args, monitor, metrics, env, directory)
        monitor.check()
        status = "completed"
    except StopRun as exc:
        status = f"stopped:{exc}"
    except KeyboardInterrupt:
        status = "interrupted"
    except IndexBudgetExceeded as exc:
        status = "stopped:index_budget"
        print(exc, file=sys.stderr)
    except lexical_single.MatchBudgetExceeded as exc:
        status = "stopped:match_budget"
        print(exc, file=sys.stderr)
    except (OSError, ValueError, RuntimeError, ChromaError, MemoryError, KeyError, TypeError, OverflowError,
            DocumentError, EmbeddingError) as exc:
        status = "error:" + type(exc).__name__
        print(f"Ошибка на этапе {monitor.stage}. Проверьте профиль и доступ к копии.", file=sys.stderr)
    finally:
        metrics.write(directory, env, monitor, status)
    print(status, monitor.stage)
    if env.get("skipped_pages"):
        print("Размер 1024 пропущен. Недостаточно подтверждённого запаса памяти.")
    return int(status != "completed")


def options(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--size", type=int, choices=RUNS)
    mode.add_argument("--smoke", action="store_true")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-index", action="store_true", help="Сравнить три реализации BM25")
    comparison.add_argument("--compare", action="store_true", help="Сопоставить эталон и один проход")
    parser.add_argument("--pages", nargs="+", type=int, choices=(128, 256, 512, 1024), default=[128])
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= (2 if args.smoke else 100) or len(set(args.pages)) != len(args.pages):
        parser.error("Проверьте число повторов и исключите повторяющиеся размеры страниц.")
    if args.smoke:
        args.size = 3
    return args


if __name__ == "__main__":
    sys.exit(run(options()))
