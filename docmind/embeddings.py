"""Локальные векторы E5. Импорт модуля не загружает PyTorch и веса."""

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched
from numbers import Real
from pathlib import Path
from typing import Protocol

from .models import TextChunk

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "multilingual-e5-small"
DIMENSION = 384
Vector = tuple[float, ...]


class EmbeddingError(Exception):
    """Модель недоступна или вернула некорректный результат."""


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: TextChunk
    vector: Vector


def normalize(vector: Sequence[float]) -> Vector:
    if not isinstance(vector, Sequence) or not vector or any(
        isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
        for x in vector
    ):
        raise ValueError("Нужен непустой вектор конечных чисел.")
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Длина вектора должна быть положительной и конечной.")
    return tuple(x / length for x in vector)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    a, b = normalize(left), normalize(right)
    if len(left) != len(right):
        raise ValueError("Размерности векторов должны совпадать.")
    score = math.sumprod(a, b)
    return max(-1.0, min(1.0, score))


class Encoder(Protocol):
    max_seq_length: int

    def token_count(self, text: str) -> int: ...

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class _LocalE5:
    def __init__(self) -> None:
        required = ("model.safetensors", "modules.json", "config.json",
                    "tokenizer.json", "1_Pooling/config.json")
        if not all((MODEL_PATH / name).is_file() for name in required):
            raise EmbeddingError("Нет локальных весов или конфигурации E5. См. раздел «Модель E5» в README.")
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                str(MODEL_PATH), device="cpu", local_files_only=True,
                trust_remote_code=False, model_kwargs={"use_safetensors": True},
            )
            self.max_seq_length = min(512, self.model.max_seq_length)
        except Exception as exc:
            raise EmbeddingError(
                f"Не удалось открыть E5 ({type(exc).__name__}). Проверьте зависимости "
                "и файлы в models/multilingual-e5-small."
            ) from exc

    def token_count(self, text: str) -> int:
        tokens = self.model.tokenizer(text, truncation=False, add_special_tokens=True, verbose=False)
        return len(tokens["input_ids"])

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()


class Embedder:
    def __init__(self, encoder: Encoder | None = None, batch_size: int = 4) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным целым числом.")
        self._encoder = encoder
        self.batch_size = batch_size

    def _batch(self, texts: Sequence[str], prefix: str) -> list[Vector]:
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Каждый текст должен быть непустой строкой.")
        if self._encoder is None:
            self._encoder = _LocalE5()
        encoder = self._encoder
        inputs = [prefix + t.strip() for t in texts]
        try:
            counts = [encoder.token_count(t) for t in inputs]
        except Exception as exc:
            raise EmbeddingError("Ошибка токенизации E5. Проверьте токенизатор.") from exc
        for i, count in enumerate(counts, 1):
            if count > encoder.max_seq_length:
                raise ValueError(
                    f"Текст {i} в пакете содержит {count} токенов при лимите "
                    f"{encoder.max_seq_length}. Сократите текст или уменьшите --chunk-size и --chunk-overlap."
                )
        try:
            rows = encoder.encode(inputs)
            if len(rows) != len(inputs) or any(len(row) != DIMENSION for row in rows):
                raise EmbeddingError("Неожиданное число векторов или размерность E5.")
            return [normalize(row) for row in rows]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Ошибка вычисления векторов E5. Проверьте модель и память.") from exc

    def embed_text(self, text: str) -> Vector:
        return self._batch([text], "passage: ")[0]

    def embed_query(self, text: str) -> Vector:
        return self._batch([text], "query: ")[0]

    def embed_texts(self, texts: Iterable[str]) -> list[Vector]:
        if isinstance(texts, str) or not isinstance(texts, Iterable):
            raise ValueError("Передайте коллекцию текстов.")
        return [v for batch in batched(texts, self.batch_size)
                for v in self._batch(batch, "passage: ")]

    def embed_chunks(self, chunks: Iterable[TextChunk]) -> Iterator[EmbeddedChunk]:
        if isinstance(chunks, str) or not isinstance(chunks, Iterable):
            raise ValueError("Ожидается коллекция фрагментов TextChunk.")
        for batch in batched(chunks, self.batch_size):
            if any(not isinstance(c, TextChunk) for c in batch):
                raise ValueError("Ожидаются фрагменты TextChunk.")
            try:
                vectors = self._batch([c.text for c in batch], "passage: ")
            except ValueError as exc:
                raise ValueError(f"Чанки {batch[0].number}–{batch[-1].number}. {exc}") from exc
            for chunk, vector in zip(batch, vectors, strict=True):
                yield EmbeddedChunk(chunk, vector)
