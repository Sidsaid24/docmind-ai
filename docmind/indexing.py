"""Индексация одного локального документа."""

from hashlib import sha256
from itertools import chain
from pathlib import Path

from .chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_document
from .documents import load_document
from .embeddings import Embedder
from .storage import ChromaStore


def source_key(path: str | Path, root: Path) -> str:
    source = Path(path).resolve()
    if not source.is_relative_to(root) or source.is_relative_to(root / "chroma"):
        raise ValueError("Выберите документ внутри data/ за пределами data/chroma/.")
    return source.relative_to(root).as_posix()


def index_document(
    path: str | Path, store: ChromaStore, model: Embedder,
    chunk_size: int = DEFAULT_SIZE, chunk_overlap: int = DEFAULT_OVERLAP,
) -> int:
    """Возвращает число записанных чанков или ноль для неизменённого файла."""
    key = source_key(path, store.root)
    document = load_document(store.root / key)
    chunks = chunk_document(document, chunk_size, chunk_overlap)
    first = next(chunks, None)
    if first is None:
        raise ValueError("Нет фрагментов для индексации.")
    signature = f"{key}:{first.document_id}:{chunk_size}:{chunk_overlap}"
    version = sha256(signature.encode()).hexdigest()
    if store.active.get(key) == version:
        return 0
    return store.replace(key, version, model.embed_chunks(chain([first], chunks)))
