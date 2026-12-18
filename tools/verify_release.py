"""Ручная проверка фиксированного синтетического архива или подготовка библиотеки UI."""
import argparse
import hashlib
import math
import os
import re
import tempfile
from contextlib import closing
from pathlib import Path

from docmind import lexical, ollama, rag, search
from docmind.embeddings import DIMENSION, Embedder
from docmind.identifiers import identifiers
from docmind.storage import ChromaStore
from tools.benchmark import ROOT, check_run, new_run
from tools.benchmark_bm25 import counted_search, exclusive
from tools.benchmark_corpus import Case, create_document
from tools.benchmark_diagnostics import catalog, validated_copy
from tools.benchmark_integrated import evidence
from tools.benchmark_metrics import Monitor, StopRun


def manifest(root: Path) -> dict[str, str]:
    result = {}
    check_run(root)
    for path in root.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise StopRun("unsafe_archive")
        if path.is_file():
            if path.stat().st_nlink != 1:
                raise StopRun("linked_file")
            with path.open("rb") as stream:
                result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def vectors(store: ChromaStore, keys: list[str], monitor: Monitor) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(keys), 128):
        monitor.check()
        batch = keys[start:start + 128]
        page = store.collection.get(ids=batch, include=["embeddings"])
        rows = dict(zip(page["ids"], page["embeddings"], strict=True))
        if set(rows) != set(batch):
            raise ValueError("Неполная страница векторов")
        for key in batch:
            vector = rows[key]
            if len(vector) != DIMENSION or not 0 < math.hypot(*vector) < math.inf:
                raise ValueError("Некорректный embedding")
            digest.update(key.encode())
            digest.update(vector.tobytes())
    return digest.hexdigest()


def control(store: ChromaStore, model: Embedder, case: Case, monitor: Monitor) -> bool:
    q = case.question
    monitor.check()
    ref = counted_search(lexical, lexical.bm25, q, lambda: store.scan(None), 20)
    keys = store.lexical_search(q, 20)
    index = store.lexical.index
    if index is None or store.lexical.stats.algorithm != "inverted":
        raise ValueError("Не использован Inverted Index")
    ranked = index.search(q, 20).hits
    equal = (keys == ref["keys"] == [key for key, _ in ranked] and bool(keys)
             and all(math.isclose(score, expected, rel_tol=1e-12, abs_tol=0)
                     for (_, score), expected in zip(ranked, ref["scores"], strict=True)))
    monitor.check()
    semantic = evidence(case, search.search_documents(q, store, model, 5))
    monitor.check()
    hybrid = evidence(case, search.search_documents(q, store, model, 5, hybrid=True))
    monitor.check()
    hits = search.search_documents(q, store, model, 5, hybrid=True, expand=True)
    monitor.check()
    answer = rag.answer_question(q, hits)
    number = bool(answer and re.search(rf"\b{case.expected}\s*кПа\b", answer.text, re.I)
                  and identifiers(answer.text) <= identifiers(q))
    source = bool(answer and evidence(case, answer.sources)
                  and all(h.path == "documents/" + case.source and
                          getattr(h.block, case.coordinate) == case.number for h in answer.sources))
    print(case.source, "BM25", equal, "semantic", semantic, "hybrid", hybrid,
          "value", number, "source", source, flush=True)
    return all((equal, semantic, hybrid, number, source))


def history(directory: Path) -> None:
    source = ROOT / "data/benchmarks/run-bcac6s2h"
    monitor = Monitor(directory, 512, 2048, model=ollama.DEFAULT_MODEL)
    with exclusive(directory), monitor.watch():
        if monitor.samples[0]["swap_bytes"] is None:
            raise StopRun("swap_unavailable")
        ollama.check_model()
        before = manifest(source)
        try:
            cases = validated_copy(source, directory, monitor, expected_size=100)
            with closing(ChromaStore(directory)) as store:
                versions = store.active.copy()
                counts = store.document_counts()
                if len(counts) != 100 or min(counts.values()) < 1 or sum(counts.values()) != 8670:
                    raise ValueError("Ожидались 100 активных документов и 8670 чанков")
                keys = sorted(catalog(source, cases, store))
                first = vectors(store, keys, monitor)
                print("Документы", len(counts), "чанки", len(keys), "SHA-256 embeddings", first)
                model = Embedder()
                checks = [control(store, model, case, monitor) for case in cases[:3]]
                monitor.check()
                if vectors(store, keys, monitor) != first or versions != store.active:
                    raise ValueError("Данные копии изменились")
                if not all(checks):
                    raise ValueError("Есть ошибки качества")
        finally:
            if manifest(source) != before:
                raise ValueError("Изменился исходный архив")
            print("SHA-256 оригинала совпадают", len(before))
    monitor.check()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", action="store_true", help="Реальные локальные E5 и Ollama")
    mode.add_argument("--ui", action="store_true", help="Только создать три синтетических файла")
    args = parser.parse_args()
    if args.ui:
        folder = new_run()
        for i in range(1, 4):
            create_document(folder, i, small=True)
        print(folder)
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    base = ROOT / "data/benchmarks"
    check_run(base / "run-bcac6s2h")
    with tempfile.TemporaryDirectory(prefix="run-", dir=base) as tmp:
        print("Временная копия", tmp, flush=True)
        history(Path(tmp))
    print("Проверка завершена успешно")


if __name__ == "__main__":
    main()
