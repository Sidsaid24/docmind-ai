"""Безопасное сохранение загрузок в отдельном каталоге внутри data/."""

from pathlib import Path, PureWindowsPath
from unicodedata import category, normalize

from .documents import MAX_BYTES, DocumentError
from .embeddings import Embedder
from .indexing import index_document
from .storage import ChromaStore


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

    completed = False
    try:
        with stream:
            stream.write(content)
        count = index_document(path, store, model)
        completed = True
        return count
    finally:
        if not completed:
            path.unlink(missing_ok=True)
