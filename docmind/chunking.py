"""Разбиение на фрагменты в символах Python, без токенизации."""

import json
import re
from collections.abc import Iterator
from dataclasses import astuple
from hashlib import sha256

from .models import Document, TextChunk

DEFAULT_SIZE = 1000
DEFAULT_OVERLAP = 200


def _document_id(document: Document) -> str:
    digest = sha256()
    digest.update(json.dumps([document.filename, document.format]).encode())
    for block in document.blocks:
        digest.update(json.dumps(astuple(block), ensure_ascii=False).encode())
    return digest.hexdigest()


def _ranges(text: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    start = 0
    # Ищем разрыв только во второй половине окна и за пределами перекрытия.
    minimum = max(overlap + 1, (size + 1) // 2)
    nonspace = re.compile(r"\S")
    previous_end = 0
    while match := nonspace.search(text, previous_end):
        # Сохраняем перекрытие даже при шаге в один символ. Пропускаем
        # только длинные пробельные разрывы или полностью пустое окно.
        if match.start() - previous_end >= size or text[start:start + size].isspace():
            start = match.start()
        end = min(start + size, len(text))
        if end < len(text) and not text[end].isspace():
            earliest = max(start + minimum, match.end())
            for boundary in range(end, earliest - 1, -1):
                if text[boundary - 1].isspace():
                    end = boundary
                    break
        yield start, end
        if end == len(text):
            return
        previous_end = end
        start = end - overlap


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_SIZE,
    chunk_overlap: int = DEFAULT_OVERLAP,
) -> Iterator[TextChunk]:
    """Выдаёт чанки по одному, начиная нумерацию с единицы."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size должен быть целым числом больше нуля.")
    if type(chunk_overlap) is not int or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap должен быть целым числом от 0 до chunk_size − 1.")

    document_id = _document_id(document)
    number = 0
    for block_number, block in enumerate(document.blocks, 1):
        for start, end in _ranges(block.text, chunk_size, chunk_overlap):
            number += 1
            yield TextChunk(
                chunk_id=f"{document_id}:{block_number}:{start}:{end}",
                document_id=document_id,
                filename=document.filename,
                number=number,
                block_number=block_number,
                source=block,
                start=start,
                end=end,
            )
