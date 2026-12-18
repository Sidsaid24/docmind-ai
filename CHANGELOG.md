# Changelog

## 1.0.0 — Portfolio release

- Reuse an in-memory BM25 inverted index across queries, with document-scoped statistics, invalidation and memory-budget fallbacks.
- Protect local ChromaDB ownership across processes and preserve uploads when publication cannot be confirmed.
- Improve retrieval for technical identifiers and check quoted values, units, named objects and conflicts. Keep source references for supported multi-object answers.
- Add isolated synthetic benchmarks, resource monitoring and diagnostics for retrieval and answer quality.
- Document setup, architecture, historical performance and limitations in the English README. [F11](README.md#known-limitations) remains open.

The internal v0.9 work is included here. It had no separate release.

## Earlier development milestones

These labels describe implementation stages. They do not imply that GitHub releases or tags exist.

| Stage | Milestone |
|---|---|
| v0.8 | Hybrid retrieval with BM25 and reciprocal rank fusion, adjacent context and structured document fields |
| v0.7 | Document management, multiple uploads, removal and query filters |
| v0.6 | Streamlit interface with local chat and source inspection |
| v0.5 | Local retrieval-augmented generation through Ollama |
| v0.4 | Persistent vector search with ChromaDB |
| v0.3 | Local multilingual E5 embeddings |
| v0.2 | Text chunking with overlap and source coordinates |
| v0.1 | Text extraction from PDF, DOCX and TXT files |
