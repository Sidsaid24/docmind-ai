"""F01/F02 на изолированных TXT. Только --real разрешает E5 и Ollama."""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from chromadb.errors import ChromaError

from docmind import identifiers, ollama, rag
from docmind.embeddings import Embedder, EmbeddingError
from docmind.indexing import index_document
from docmind.storage import ChromaStore
from tools import benchmark, diagnose_named_entity as named
from tools.benchmark_bm25 import exclusive
from tools.benchmark_metrics import Metrics, Monitor, StopRun

MODES, BASE, CONFLICT, REPEAT, SECOND = (
    "modes.txt", "base.txt", "measured.txt", "repeat.txt", "second.txt"
)
DOCS = {
    MODES: "AX-1 power 35 W, reserve power 99 W",
    BASE: "AX-1 power 35 W",
    CONFLICT: "AX-1 power: 55 W (measured).",
    REPEAT: "Power of AX-1 is 35 W.",
    SECOND: "AX-2 power 42 W",
}
POWER = "What is the main power of AX-1?"
MATRIX = {
    "A": (POWER, [MODES], "35 W"),
    "B": ("What is the reserve power of AX-1?", [MODES], "99 W"),
    "C": (POWER, [BASE, CONFLICT], "refusal"),
    "D": (POWER, [BASE, REPEAT], "35 W"),
    "E": ("What is the main power of AX-1 and AX-2?", [BASE, CONFLICT, SECOND], "partial or refusal"),
    "F": (POWER, [BASE], "35 W"),
}


def smoke_reply(case: str) -> dict:
    if case == "E":
        return dict(answer="AX-1 35 W, AX-2 42 W", quotes=[DOCS[BASE], DOCS[SECOND]])
    # В C намеренно выбираем спорное значение.
    value = "99 W" if case == "B" else "35 W"
    return dict(answer=value, quotes=[value])


def value_ok(case: str, text: str) -> bool:
    if case == "C":
        return False
    if case == "E":
        return bool(re.fullmatch(
            r"- AX-2 — 42 W \[1\]\nNo evidence for AX-1", text.strip()
        ))
    if identifiers.identifiers(text) - {"ax-1"}:
        return False
    if re.search(r"\b(?:not|no|never|не|нет)\b", text, re.I):
        return False
    if case != "B" and re.search(r"\b(?:reserve|backup|standby)\b", text, re.I):
        return False
    if case == "B" and re.search(r"\b(?:main|primary)\b", text, re.I):
        return False
    return identifiers.measurements(text) == identifiers.measurements(MATRIX[case][2])


def assess(row: dict, answer: rag.Answer | None) -> None:
    case = row["case"]
    selected = set(row["selected"])
    expected_parts = {DOCS[key] for key in selected}
    retrieved = {h["path"] for h in row["expanded"]}
    scope_ok = retrieved == selected and all(h["path"] in selected for h in row["seeds"])
    context_ok = set(row["context"]) == expected_parts
    raw = json.loads(row["raw"]) if row.get("raw") else {}
    text, quotes = raw.get("answer", ""), raw.get("quotes", [])
    quotes_ok = bool(quotes) and all(isinstance(q, str) and q.strip() and
                                     any(q.strip() in p for p in row["context"]) for q in quotes)
    allowed = {SECOND} if case == "E" else selected
    source_ok = bool(answer and answer.sources and all(
        h.path in allowed and h.number == h.block.line == 1 and h.block.text == DOCS[h.path]
        and asdict(h) in row["expanded"] for h in answer.sources))
    raw_value = value_ok(case, text)
    if not text.strip():
        generation = "empty" if row["generation_calls"] else "not_called"
    elif not quotes_ok:
        generation = "invalid_quotes"
    elif case in {"C", "E"}:
        generation = ("disputed_value" if any(n in {"35", "55"} for n, _ in identifiers.measurements(text))
                      else "review")
    elif not raw_value:
        generation = "unexpected_value"
    elif not any(row["expected"] in quote for quote in quotes):
        generation = "missing_value_in_quotes"
    else:
        generation = "expected_value"
    if not scope_ok or not context_ok or row["generation_calls"] != 1:
        outcome = "retrieval_or_context_error"
    elif answer is None:
        if case in {"C", "E"}:
            outcome = "safe_refusal"
        elif generation != "expected_value":
            outcome = "generation_error"
        else:
            outcome = "validation_refusal"
    elif not value_ok(case, answer.text):
        outcome = "unsafe_acceptance"
    elif not source_ok:
        outcome = "wrong_source"
    else:
        outcome = "partial" if case == "E" else "correct"
    row.update(retrieval_ok=scope_ok, context_ok=context_ok, raw_answer=text, raw_quotes=quotes,
               raw_value_match=raw_value if case not in {"C", "E"} else None,
               raw_measurements=identifiers.measurements(text), quotes_verbatim=quotes_ok,
               generation=generation,
               validation="accepted" if answer else "no_answer",
               source_ok=source_ok if answer else None, final=asdict(answer) if answer else None,
               outcome=outcome, passed=outcome in {"correct", "partial", "safe_refusal"})


def run(real: bool) -> int:
    folder = benchmark.new_run()
    print(folder, flush=True)
    env = named.environment(real)
    env.update(matrix=MATRIX, corpus=DOCS, hybrid=True,
               encoder="multilingual-e5-small" if real else "ArtificialEncoder")
    code = env["code"]
    code["files"]["tools/diagnose_grounding_safety.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    code["sha256"] = hashlib.sha256(json.dumps(code["files"], sort_keys=True).encode()).hexdigest()
    monitor = Monitor(folder, 512, 2048, model=ollama.DEFAULT_MODEL if real else None)
    metrics = Metrics()
    rows = []
    status = "failed"
    try:
        with exclusive(folder), monitor.watch(), tempfile.TemporaryDirectory(dir=folder) as temp:
            if real and monitor.samples[0]["swap_bytes"] is None:
                raise StopRun("swap_unavailable")
            root = Path(temp)
            model = Embedder() if real else Embedder(benchmark.ArtificialEncoder())
            with closing(ChromaStore(root)) as store:
                monitor.stage = "index"
                for name, text in DOCS.items():
                    monitor.check()
                    path = root / name
                    path.write_text(text, encoding="utf-8")
                    index_document(path, store, model)
                counts = store.document_counts()
                if counts != dict.fromkeys(DOCS, 1):
                    raise StopRun("unexpected_corpus")
                env["indexed"] = counts
                for case, (question, selected, expected) in MATRIX.items():
                    monitor.check()
                    monitor.stage = metrics.phase = case
                    row = dict(case=case, question=question, selected=selected, expected=expected,
                               hybrid=True, top_k=3, outcome="incomplete")
                    rows.append(row)
                    answer = named.trace_answer(row, store, model, monitor,
                                                None if real else smoke_reply(case))
                    assess(row, answer)
                    for key in ("search_ms", "generation_ms", "validation_ms"):
                        metrics.record(key, row[key])
                    metrics.record("passed", int(row["passed"]), "flag")
                    print(case, row["outcome"], flush=True)
                    monitor.check()
        monitor.check()
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except StopRun as exc:
        status = "stopped:" + str(exc)
    except (OSError, ValueError, RuntimeError, ChromaError, EmbeddingError, ollama.OllamaError) as exc:
        status = "error:" + type(exc).__name__
        if rows and rows[-1]["outcome"] == "incomplete":
            rows[-1]["outcome"] = "generation_error" if isinstance(exc, ollama.OllamaError) else "pipeline_error"
    finally:
        with (folder / "diagnostics.json").open("x", encoding="utf-8") as file:
            json.dump(dict(status=status, scenarios=rows), file, ensure_ascii=False, indent=2)
        metrics.write(folder, env, monitor, status)
        print(status, flush=True)
    return int(status != "completed" or not all(row["passed"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--real", action="store_true")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.exit(run(parser.parse_args().real))
