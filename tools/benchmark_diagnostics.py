"""Явная диагностика копии синтетического индекса. По умолчанию без генерации."""
import argparse
import heapq
import json
import re
import shutil
import tempfile
from collections.abc import Iterable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docmind import lexical, ollama, rag, search
from docmind.chunking import chunk_document
from docmind.documents import load_document
from docmind.embeddings import Embedder, cosine_similarity
from docmind.storage import ChromaStore
from tools import benchmark
from tools.benchmark_corpus import Case, create_document
from tools.benchmark_hooks import observe
from tools.benchmark_metrics import Metrics, Monitor, StopRun, disk_size


def validated_copy(source: Path, output: Path, monitor: Monitor, *,
                   expected_size: int | None = None) -> list[Case]:
    benchmark.check_run(source)
    benchmark.check_run(output)
    if source == output or any(output.iterdir()):
        raise StopRun("unsafe_destination")
    env = source / "environment.json"
    if env.is_symlink() or not env.is_file():
        raise StopRun("unsafe_profile")
    environment = json.loads(env.read_text(encoding="utf-8"))
    profile = environment["profile"]
    if expected_size is not None and (environment.get("seed") != 42 or profile["size"] != expected_size):
        raise StopRun("profile_mismatch")
    if profile.get("real") is not True or profile["size"] not in ((3, 10) if expected_size is None else (3, 10, 50, 100)):
        raise StopRun("unsupported_profile")
    cases = []
    # Проверяем байты до парсинга. Не используем имена из метаданных как пути.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for i in range(1, profile["size"] + 1):
            monitor.check()
            ref, case = create_document(Path(tmp), i, small=False)
            path = source / "documents" / ref.name
            if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                    or path.stat().st_size != ref.stat().st_size or path.read_bytes() != ref.read_bytes()):
                raise StopRun("non_synthetic_document")
            cases.append(case)
    size, _ = disk_size(source / "chroma")
    if size is None or shutil.disk_usage(output).free < size + monitor.reserve:
        raise StopRun("disk_reserve")
    if any(p.is_symlink() or p.is_junction() or (p.is_file() and p.stat().st_nlink != 1)
           for p in (source / "chroma").rglob("*")):
        raise StopRun("unsafe_index")
    monitor.check()
    shutil.copytree(source / "chroma", output / "chroma")
    return cases


def catalog(source: Path, cases: list[Case], store: ChromaStore) -> dict[str, dict]:
    """Тексты для отчёта только из проверенного корпуса, метаданные сверяем целиком."""
    result = {}
    if set(store.active) != {"documents/" + case.source for case in cases}:
        raise StopRun("foreign_sources")
    for case in cases:
        path = "documents/" + case.source
        for c in chunk_document(load_document(source / path)):
            key = f"{store.active[path]}:{c.number}"
            result[key] = dict(path=path, number=c.number, chunk_id=c.chunk_id,
                               document_id=c.document_id, start=c.start, end=c.end,
                               block={**asdict(c.source), "text": c.text})
    seen = set()
    for key, text, meta in store.fetch(list(result), None):
        hit = asdict(search._result(text, meta, 0.))
        hit.pop("score")
        if hit != result[key]:
            raise StopRun("index_mismatch")
        seen.add(key)
    if seen != result.keys() or store.collection.count() != len(result):
        raise StopRun("unexpected_chunks")
    return result


def lexical_scores(question: str, texts: dict[str, str]) -> dict[str, float]:
    # Наблюдаем исходные пары до удаления оценок в bm25, без копирования формулы.
    pairs: list[tuple[float, str]] = []

    def collect(limit: int, scores: Iterable[tuple[float, str]]) -> list[tuple[float, str]]:
        pairs.extend(heapq.nsmallest(limit, scores))
        return pairs

    with patch.object(lexical, "heapq", SimpleNamespace(nsmallest=collect)):
        lexical.bm25(question, lambda: iter(texts.items()), len(texts))
    return {key: -score for score, key in pairs}


def answer_flags(case: Case, answer: rag.Answer | None) -> dict:
    if answer is None:
        return dict(answer=None, number_match=False, source_match=False, sources=[])
    return dict(answer=answer.text, number_match=case.expected in re.findall(r"\d+", answer.text),
                sources=[h.chunk_id for h in answer.sources],
                source_match=any(h.path == "documents/" + case.source and
                                 getattr(h.block, case.coordinate) == case.number for h in answer.sources))


def trace(case: Case, k: int, store: ChromaStore, model: Embedder, generate: bool = False) -> dict:
    q = case.question
    semantic = search.search_documents(q, store, model, k)
    pool = {}

    def capture(e5: list[str], bm25: list[str], limit: int) -> list:
        ranking = lexical.fuse(e5, bm25, len(e5) + len(bm25))
        pool.update(e5=e5, bm25=bm25, rrf=ranking)
        return ranking[:limit]

    query = store.query

    def observe_query(*args, **kwargs) -> dict:
        data = query(*args, **kwargs)
        pool["distances"] = dict(zip(data["ids"][0], data["distances"][0], strict=True))
        return data

    with patch.object(search, "fuse", capture), patch.object(store, "query", observe_query):
        hybrid = search.search_documents(q, store, model, k, hybrid=True)
    expanded = search.with_neighbors(hybrid, store)
    prompt, used = rag._context(q, expanded)

    def key(hit: search.SearchResult) -> str:
        return f"{store.active[hit.path]}:{hit.number}"

    included = {key(h) for _, h in used}
    row = dict(k=k, semantic=[(key(h), h.score) for h in semantic], pool=pool,
               hybrid=[key(h) for h in hybrid], expanded=[key(h) for h in expanded],
               excluded=[key(h) for h in expanded if key(h) not in included],
               prompt=json.loads(prompt), used=[key(h) for _, h in used],
               number_present=any(case.expected in re.findall(r"\d+", t) for t, _ in used),
               source_present=any(h.path == "documents/" + case.source and
                                  getattr(h.block, case.coordinate) == case.number for _, h in used),
               generation=None)
    if generate:
        post = ollama._post
        response = {}

        def observe_post(endpoint: str, *args, **kwargs) -> dict:
            data = post(endpoint, *args, **kwargs)
            if endpoint == "chat":
                response["input_tokens"] = data.get("prompt_eval_count")
                response["raw"] = data.get("message", {}).get("content")
            return data

        with patch.object(ollama, "_post", observe_post):
            answer = rag.answer_question(q, expanded)
        row["generation"] = dict(**answer_flags(case, answer), **response)
    for stage in ("e5", "bm25"):
        row[stage + "_rank"] = {key: i for i, key in enumerate(row["pool"][stage], 1)}
    row["rrf_rank"] = {key: i for i, (key, _) in enumerate(row["pool"]["rrf"], 1)}
    return row


def diagnose(source: Path, output: Path, monitor: Monitor, generate: bool) -> None:
    cases = validated_copy(source, output, monitor)
    monitor.check()
    with closing(ChromaStore(output)) as store:
        chunks = catalog(source, cases, store)
        texts = {key: c["block"]["text"] for key, c in chunks.items()}
        vectors = store.collection.get(ids=list(chunks), include=["embeddings"])
        model = Embedder()
        for case in cases[:3]:
            monitor.check()
            monitor.stage = case.source
            code = re.search(r"RX-\d+", case.question)[0]
            vector = model.embed_query(case.question)
            scores = {key: cosine_similarity(vector, v.tolist())
                      for key, v in zip(vectors["ids"], vectors["embeddings"], strict=True)}
            order = sorted(scores, key=lambda key: (-scores[key], key))
            bm = lexical_scores(case.question, texts)
            ranks = {key: i for i, key in enumerate(bm, 1)}
            candidates = {}
            for i, key in enumerate(order, 1):
                terms = lexical.lexical_terms(texts[key])
                candidates[key] = dict(**chunks[key], cosine=scores[key], exact_rank=i,
                                       bm25=bm.get(key, 0.), bm25_rank=ranks.get(key),
                                       length=len(terms), exact_id=code.lower() in terms)
            traces = []
            for k in (1, 3, 5, 10, 20):
                monitor.check()
                with observe(Metrics(), monitor, store, model):
                    row = trace(case, k, store, model, generate and k == 5)
                traces.append(row)
            report = dict(case=asdict(case), terms=lexical.lexical_terms(case.question),
                          candidates=candidates, traces=traces)
            with (output / (case.source + ".json")).open("x", encoding="utf-8") as file:
                json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", required=True, help="Имя синтетического run-*")
    parser.add_argument("--generate", action="store_true", help="Отдельно разрешённая генерация при K=5")
    args = parser.parse_args()
    if not re.fullmatch(r"run-[a-zA-Z0-9_-]+", args.diagnose):
        parser.error("Нужно имя каталога run-* без пути.")
    source = benchmark.ROOT / "data/benchmarks" / args.diagnose
    output = benchmark.new_run()
    print(output.name, flush=True)
    monitor = Monitor(output, 512, 2048, model=ollama.DEFAULT_MODEL)
    status = "failed"
    try:
        with monitor.watch():
            if monitor.samples[0]["swap_bytes"] is None:
                raise StopRun("swap_unavailable")
            diagnose(source, output, monitor, args.generate)
        monitor.check()
        status = "completed"
    except StopRun as exc:
        status = f"stopped:{exc}"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        Metrics().write(output, vars(args), monitor, status)
    print(status)
    return int(status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
