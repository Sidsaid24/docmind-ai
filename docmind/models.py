"""Документ и координаты текста в исходном файле."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextBlock:
    text: str
    page: int | None = None
    paragraph: int | None = None
    table: int | None = None
    row: int | None = None
    line: int | None = None


@dataclass(frozen=True)
class Document:
    filename: str
    format: str
    size_bytes: int
    blocks: tuple[TextBlock, ...]

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)

    @property
    def char_count(self) -> int:
        return len(self.text)
