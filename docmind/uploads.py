"""Безопасное сохранение загрузок в отдельном каталоге внутри data/."""

import os
from pathlib import Path, PureWindowsPath
from unicodedata import category, normalize

from chromadb.errors import ChromaError

from .documents import MAX_BYTES, DocumentError
from .embeddings import Embedder, EmbeddingError
from .indexing import index_document
from .storage import ChromaStore, PublicationUnknown


def upload_name(name: str) -> str:
    name = normalize("NFC", name)
    if (not name or name != name.strip() or name.startswith(".")
            or any(c in '<>:"/\\|?*' or category(c) in {"Cc", "Cf", "Cs"} for c in name)
            or PureWindowsPath(name).is_reserved() or len(name.encode()) > 240):
        raise DocumentError("Переименуйте файл. Используйте короткое имя без пути и спецсимволов.")
    if Path(name).suffix.lower() not in {".pdf", ".docx", ".txt"}:
        raise DocumentError("Выберите PDF, DOCX или TXT.")
    return name


def index_upload(name: str, content: bytes, store: ChromaStore, model: Embedder) -> int:
    name = upload_name(name)
    if not content or len(content) > MAX_BYTES:
        raise DocumentError("Выберите непустой документ размером до 20 МиБ.")
    folder = store.root / "uploads"
    if folder.is_symlink() or folder.is_junction():
        raise DocumentError("Используйте обычный каталог data/uploads/ без ссылок.")
    folder.mkdir(exist_ok=True)
    path = folder / name
    if path.is_symlink() or path.is_junction():
        raise DocumentError("Загрузка по ссылке запрещена. Переименуйте файл.")
    try:
        stream = path.open("xb")
    except FileExistsError:
        if not path.is_file() or path.stat().st_size != len(content) or path.read_bytes() != content:
            raise DocumentError("Такое имя уже занято. Переименуйте новый файл и повторите загрузку.")
        return index_document(path, store, model)

    key = path.relative_to(store.root).as_posix()
    previous = store.active.get(key)
    with stream:
        created = os.fstat(stream.fileno())
        try:
            stream.write(content)
            stream.flush()
        except OSError:
            stream.close()
            if path.exists() and os.path.samestat(created, path.lstat()):
                path.unlink()
            raise
    try:
        return index_document(path, store, model)
    except PublicationUnknown:
        # active может быть устаревшим. Повторная загрузка тех же байтов безопасна.
        raise
    except (DocumentError, EmbeddingError, ChromaError, ValueError, RuntimeError, OSError):
        # Удаляем только собственную копию при известном отказе.
        if (previous is None and store.active.get(key) is None and path.is_file()
                and os.path.samestat(created, path.lstat()) and path.read_bytes() == content):
            path.unlink()
        raise
