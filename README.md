# DocMind AI

**Local document search and question answering with inspectable sources.**

Python 3.12 · ChromaDB · multilingual E5 · BM25 · Ollama · Streamlit

![DocMind AI answering a question about two stations with sources from separate documents](docs/screenshots/04-multi-document.png)

## Project Overview

DocMind AI lets you search PDF, DOCX and TXT files on your computer. Ask a question, inspect the retrieved passages, then check the answer against the original page, paragraph or line. You can also use search on its own without running a language model.

For example, two equipment manuals may mention nearly identical station IDs. A question about the operating pressure of RX-4003 needs both a semantic match for *operating pressure* and an exact match for *RX-4003*. DocMind combines vector and keyword rankings, checks the evidence and can decline to answer when the evidence is ambiguous.

This educational portfolio project explores a practical engineering trade-off on an 8 GB laptop. On a synthetic collection of 8,670 chunks, a reusable inverted index reduced median warm hybrid search latency from **2,795 ms to 98 ms**. The final answer and source matched in **2 of 3** benchmark questions. See [measurements and caveats](#performance-benchmark).

[Quick start](#quick-start) · [Architecture](#architecture) · [Limitations](#known-limitations) · [Changelog](CHANGELOG.md)

## Key Features

- Extract text and preserve source locations, including DOCX table rows.
- Index documents locally, skip unchanged versions and remove entries while keeping the files.
- Search the whole library or restrict a query to selected documents.
- Compare semantic and hybrid retrieval, including matches for technical identifiers.
- Ask questions in English or Russian and inspect the cited excerpts. Validation checks quotes, measurements and supported object–value relationships.
- Use the CLI for individual operations or the Russian-language Streamlit interface for interactive work.

## Technology Stack

| Component | Role |
|---|---|
| Python 3.12, pypdf, python-docx | File parsing and location-aware chunking |
| Sentence Transformers, PyTorch, multilingual-e5-small | 384-dimensional embeddings on CPU |
| ChromaDB 1.5.9 | Persistent local vectors and cosine search |
| Python BM25 and Reciprocal Rank Fusion (RRF) | Lexical ranking and fusion with vector results |
| Ollama, Qwen2.5 3B | Local answer generation over HTTP |
| Streamlit 1.68.0 | Document management, search and chat |
| pytest, Streamlit AppTest | Offline regression tests and opt-in model checks |

## Architecture

```mermaid
flowchart TD
    Files["PDF / DOCX / TXT"] --> Parse["Extract text and source coordinates"]
    Parse --> Chunks["Split into overlapping chunks"]
    Chunks --> E5["E5 passage embeddings"]
    E5 --> Store[("Local ChromaDB")]
    Store -->|Active chunk text| Index["Lazy BM25 inverted index"]
    Q["Question and document scope"] --> Vector["E5 query and cosine search"]
    Store --> Vector
    Q --> Lex["BM25 search"]
    Index --> Lex
    Vector -->|Semantic| Rank["Identifier-aware ranking"]
    Vector -->|Hybrid| Fuse["Reciprocal Rank Fusion"]
    Lex --> Fuse
    Fuse --> Rank
    Rank -->|Search| Hits["Ranked excerpts with locations"]
    Rank -->|Ask| Context["Neighbors and bounded context"]
    Context --> Model["Local Qwen via Ollama"]
    Context --> Check["Check quotes, entities and measurements"]
    Model --> Check
    Check --> Result["Answer with sources or refusal"]
```

The first hybrid query builds the lexical index from active document versions. Later queries reuse it in the same process. Publishing a changed version or removing a document invalidates the snapshot. If estimated memory budgets are exceeded, search can fall back to single-pass or reference BM25.

The vector store persists across restarts. A local OS lock protects the database for the client's lifetime. **Stop Streamlit before using CLI commands that open the same library**, including read-only search. Do not remove the lock file to bypass a busy database.

## Project Structure

```text
app.py                     Streamlit entry point
docmind/
  __main__.py              CLI commands
  documents.py, chunking.py
  embeddings.py, indexing.py, uploads.py
  storage.py, storage_lock.py
  lexical.py, lexical_index.py, lexical_cache.py, lexical_single.py
  search.py, identifiers.py
  rag.py, grounding.py, named.py, ollama.py
tests/                     Synthetic fixtures and regression tests
tools/                     Model setup, benchmarks and diagnostics
docs/                      Engineering reports
data/                      Local documents, index and runs (ignored)
models/                    Local E5 weights (ignored)
```

## Installation

Start in the repository root with Python 3.12 and curl available. Use a fresh virtual environment. The editable install keeps the model loader and the repository's `models/` directory together. Internet access is needed for packages and initial model downloads.

**macOS or Linux shell**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[embeddings,search,web,test]"
python -m pip check
python -m docmind
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[embeddings,search,web,test]"
python -m pip check
python -m docmind
```

The version command should print `DocMind AI v1.0.0`. Run the remaining commands from the same directory with the environment active. The primary validation platform was macOS on Apple Silicon.

## Local Model Setup

### E5 for indexing and search

```bash
python tools/download_e5.py
python -m docmind embed "Operating pressure" --query
```

The downloader retrieves a pinned revision of `intfloat/multilingual-e5-small`, verifies the files and stores them under `models/multilingual-e5-small/`. The application loads local weights on CPU. Indexing and search do not require Ollama.

### Qwen for answers

Install [Ollama](https://ollama.com/download) for your operating system. Start the desktop app, or run `ollama serve` in a separate terminal if the service is not already running. Then run:

```bash
ollama pull qwen2.5:3b
ollama list
```

DocMind checks the model through the local API at `127.0.0.1:11434` before sending document excerpts. No cloud API key is required. After setup, document processing, retrieval and generation run locally.

## Quick Start

In a fresh checkout, create two synthetic text files. The commands use exclusive creation so they will fail if the sample files already exist. Reuse existing samples by skipping the first three commands.

```bash
python -c "from pathlib import Path; Path('data').mkdir(exist_ok=True)"
python -c "open('data/station-001.txt', 'x', encoding='utf-8').write('Operating pressure of station RX-4001 is 139 kPa.')"
python -c "open('data/station-003.txt', 'x', encoding='utf-8').write('Operating pressure of station RX-4003 is 259 kPa.')"
python -m docmind index data/station-001.txt
python -m docmind index data/station-003.txt
python -m docmind list
python -m docmind search "Operating pressure of RX-4003" --mode hybrid --top-k 2
python -m docmind ask "What is the operating pressure of station RX-4003?"
```

Check the answer against **259 kPa**, `station-003.txt`, line 1. The expected evidence is deterministic. The generated wording and whether validation accepts it can vary.

## CLI Usage

Run `python -m docmind --help` or append `--help` to any subcommand. The examples below use the quick-start files.

```bash
python -m docmind extract data/station-001.txt
python -m docmind chunk data/station-001.txt --chunk-size 1000 --chunk-overlap 200 --show 1
python -m docmind compare "Operating pressure" "Operating pressure is 139 kPa."
python -m docmind embed-doc data/station-001.txt
python -m docmind stats
python -m docmind search "Operating pressure" --mode semantic --top-k 3
python -m docmind ask "What is the operating pressure of station RX-4001?" --document data/station-001.txt --model qwen2.5:3b
python -m docmind ask "What is the operating pressure of RX-4001 and RX-4003?" --document data/station-001.txt --document data/station-003.txt
```

- `search` defaults to semantic retrieval. `ask` defaults to hybrid retrieval. Both accept `--mode semantic`, `--mode hybrid` and `--top-k` from 1 to 20, default 5.
- Repeat `--document PATH` to select several indexed files. Without a filter, the CLI searches the whole library.
- Index files under `data/`, outside `data/chroma/`. Run `index` again after editing a file. To remove an entry, use `python -m docmind remove data/station-001.txt`. This keeps the original file.
- CLI output can include document text. Use synthetic data when sharing terminal output.

## Web Interface

```bash
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501` in your browser. The repository's [Streamlit configuration](.streamlit/config.toml) binds the server to loopback. The app uses the same library as the CLI when started from the repository root.

1. Reuse the indexed samples or upload new files under **Добавить документы** and click **Индексировать**. Uploaded copies live under `data/uploads/`.
2. Select files under **Искать в документах** or leave the selection empty for the full library.
3. Choose **Поиск** for passages or **Ответ** for a generated answer. Select **Гибридный** or **Семантический** and adjust Top-K.
4. Expand each source to inspect its location and text. Stop the server with Ctrl+C before reopening the library from the CLI.

## Screenshots

**Document library** — Manage three synthetic station records in TXT, DOCX and PDF formats.

![Document library and indexing controls](docs/screenshots/01-library.png)

**Hybrid search** — Find passages about RX-4003 using semantic and keyword search.

![Ranked hybrid search results for RX-4003](docs/screenshots/02-hybrid-search.png)

**Grounded answer** — Check the reported operating pressure against the cited passage.

![Answer about RX-4001 showing 139 kPa and the cited TXT passage](docs/screenshots/03-grounded-answer.png)

## Testing

The offline suite uses synthetic documents, temporary databases and model doubles. Run it in a fresh shell with the virtual environment active and the two real-model flags unset, or explicitly disable them on macOS and Linux:

```bash
DOCMIND_TEST_E5=0 DOCMIND_TEST_RAG=0 HF_HUB_OFFLINE=1 python -B -m pytest -q -rs -p no:cacheprovider
```

On Windows PowerShell, with the real-model flags unset, run `python -B -m pytest -q -rs -p no:cacheprovider`.

The last recorded offline run before portfolio packaging reported **473 passed, 5 skipped**. The five opt-in tests require local models. This count predates the version change.

For a separate real-model quality check after setup, stop Streamlit and run the following in a POSIX shell:

```bash
DOCMIND_TEST_E5=1 DOCMIND_TEST_RAG=1 HF_HUB_OFFLINE=1 python -B -m pytest -q -s tests/test_quality.py::test_quality
```

This small test checks ten scenarios in both retrieval modes. It uses a different corpus from the performance benchmark.

## Performance Benchmark

Recorded on a **MacBook Air M1 with 8 GB unified memory**, macOS Sonoma, Python 3.12.16, 100 synthetic documents and 8,670 chunks. Both runs used Top-K 5. The compatibility profile measured one first request and **two warm observations** per path. The table shows warm medians and the Python process peak RSS.

| Metric | Baseline · run-bcac6s2h | Final · run-ng4m6n2n |
|---|---:|---:|
| BM25 warm median | 2,663.526 ms | 0.364 ms |
| Hybrid warm median | 2,795.213 ms | 98.015 ms |
| Semantic warm median | 64.233 ms | 50.878 ms |
| RAG warm median | 6,452.802 ms | 3,783.177 ms |
| Python peak RSS | 1,168.47 MiB | 1,221.64 MiB |

Warm hybrid search was approximately **28.5× faster** and warm RAG latency fell by approximately **41.4%** in this comparison. The first hybrid request still paid the index build cost and took 1,296 ms in the final run. A new CLI process pays that cost again.

The final run recorded **no swap growth**. Both semantic and hybrid retrieval found the expected evidence in **3/3** cases. The final RAG answer and source matched in **2/3**, down from **3/3** at baseline. The failed question concerned RX-4003 in a long PDF.

These historical measurements describe a small synthetic workload on one machine. Two warm observations cannot establish a reliable P95 or predict latency on another collection. Python RSS excludes the separate Ollama processes. Raw runs stay local. See the [benchmark guide](tools/benchmark.md) and [earlier optimization report](docs/optimization_report.md) in Russian for methodology and intermediate runs.

## Known Limitations

- **F11 — refusal after truncation.** The validator can reject a fully preserved quote when another part of its source chunk was trimmed to fit the prompt. This was reproduced offline. It is a likely explanation for the final PDF failure, but the historical run did not retain the raw reply or exact prompt, so the connection is unproven.
- The interface displays chat history. Each RAG request receives only the current question and retrieved context. Follow-up references such as “the other one” may be ambiguous.
- Qwen2.5:3b can omit objects, mix details or produce inaccurate quotes. Validation may refuse ambiguous or partial evidence. Check important claims against the source.
- The default model context is 4,096 tokens, with up to 384 generated tokens. The application limits the system message and serialized input to 3,300 bytes and asks for at most four quotes.
- Files are limited to 20 MiB each. Scanned PDFs require an existing text layer or external OCR.
- Windows and Linux have not received the same end-to-end testing as macOS, including database locking.
- This is an experimental educational project for a developer portfolio. It is not production-ready.

## Development History

The project progressed from extraction and chunking through local embeddings, persistent retrieval, RAG, a web interface, library management and hybrid search. The final engineering phase focused on BM25 performance, database ownership and evidence validation. Its work is included in the 1.0.0 portfolio release without a separate v0.9 publication.

See the [development milestones](CHANGELOG.md) and the [historical release audit](docs/release_audit.md). The audit records earlier engineering decisions and test counts.
