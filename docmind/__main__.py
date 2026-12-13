"""Запуск пакета командой python -m docmind."""

import argparse
import sys

from . import __version__


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m docmind")
    commands = parser.add_subparsers(dest="command")
    extract = commands.add_parser("extract", help="Извлечь текст из PDF, DOCX или TXT")
    extract.add_argument("path", help="Путь к документу")
    args = parser.parse_args()
    if args.command is None:
        print(f"DocMind AI v{__version__}")
        return 0

    from .documents import DocumentError, NoTextLayerError, load_document

    try:
        document = load_document(args.path)
    except NoTextLayerError as exc:
        print(f"Предупреждение: {exc}", file=sys.stderr)
        return 1
    except DocumentError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(f"Файл: {document.filename}")
    print(f"Формат: {document.format.upper()}")
    print(f"Размер: {document.size_bytes} байт")
    print(f"Символов: {document.char_count}")
    for block in document.blocks:
        if block.page:
            label = f"Страница {block.page}"
        elif block.paragraph:
            label = f"Абзац {block.paragraph}"
        elif block.table:
            label = f"Таблица {block.table}, строка {block.row}"
        else:
            label = f"Строка {block.line}"
        print(f"\n[{label}]\n{block.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
