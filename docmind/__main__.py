"""Запуск пакета командой python -m docmind."""

import argparse
import sys
from time import perf_counter

from . import __version__
from .chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_document
from .models import TextBlock


def source_label(block: TextBlock) -> str:
    if block.page:
        return f"Страница {block.page}"
    if block.paragraph:
        return f"Абзац {block.paragraph}"
    if block.table:
        return f"Таблица {block.table}, строка {block.row}"
    return f"Строка {block.line}"


def run_embeddings(args: argparse.Namespace) -> int:
    from .documents import DocumentError, load_document
    from .embeddings import Embedder, EmbeddingError, cosine_similarity

    start = perf_counter()
    model = Embedder()
    try:
        if args.command == "embed":
            vector = model.embed_query(args.text) if args.query else model.embed_text(args.text)
            print("Первые 5 координат:", *(f"{x:.5f}" for x in vector[:5]))
        elif args.command == "compare":
            vector = model.embed_query(args.query)
            score = cosine_similarity(vector, model.embed_text(args.passage))
            print(f"Косинусное сходство: {score:.5f}")
        else:
            doc = load_document(args.path)
            chunks = chunk_document(doc, args.chunk_size, args.chunk_overlap)
            count = 0
            for result in model.embed_chunks(chunks):
                count += 1
                vector = result.vector
            if not count:
                raise ValueError("Нет фрагментов для обработки.")
            print(f"Файл: {doc.filename}\nВекторов: {count}")
    except (DocumentError, EmbeddingError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(f"Размерность: {len(vector)} | CPU | Время: {perf_counter() - start:.3f} с")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m docmind")
    commands = parser.add_subparsers(dest="command")
    extract = commands.add_parser("extract", help="Извлечь текст из PDF, DOCX или TXT")
    extract.add_argument("path", help="Путь к документу")
    chunk = commands.add_parser(
        "chunk", help="Разделить документ на чанки",
        description="Без --show выводится только сводка. Размеры задаются в символах.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    embed = commands.add_parser("embed", help="Получить локальный вектор текста")
    embed.add_argument("text", help="Текст для E5")
    embed.add_argument("--query", action="store_true", help="Кодировать как запрос")
    compare = commands.add_parser("compare", help="Сравнить запрос с фрагментом")
    compare.add_argument("query", help="Поисковый запрос")
    compare.add_argument("passage", help="Текст для сравнения")
    doc = commands.add_parser("embed-doc", help="Вычислить векторы чанков документа")
    for command in (chunk, doc):
        command.add_argument("path", help="Путь к PDF, DOCX или TXT")
        command.add_argument("--chunk-size", type=int, default=DEFAULT_SIZE, help="Максимум символов")
        command.add_argument("--chunk-overlap", type=int, default=DEFAULT_OVERLAP,
                             help="Перекрытие от 0 до размера чанка минус один")
    chunk.add_argument("--show", type=int, metavar="N", help="Показать чанк с номером N от 1")
    args = parser.parse_args()
    if args.command in {"embed", "compare", "embed-doc"}:
        return run_embeddings(args)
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

    if args.command == "chunk":
        selected = None
        count = 0
        try:
            for item in chunk_document(document, args.chunk_size, args.chunk_overlap):
                count = item.number
                if count == args.show:
                    selected = item
        except ValueError as exc:
            chunk.error(str(exc))
        if args.show is not None and selected is None:
            chunk.error(f"Укажите номер чанка от 1 до {count}.")
        print(f"Файл: {document.filename}\nЧанков: {count}")
        if selected:
            print(f"Чанк {selected.number} | {source_label(selected.source)}")
            print(f"ID документа: {selected.document_id}")
            print(f"ID чанка: {selected.chunk_id}")
            print(f"Блок: {selected.block_number} | Срез: [{selected.start}:{selected.end}]")
            print(f"Символов: {selected.char_count}\n{selected.text}")
        return 0

    print(f"Файл: {document.filename}")
    print(f"Формат: {document.format.upper()}")
    print(f"Размер: {document.size_bytes} байт")
    print(f"Символов: {document.char_count}")
    for block in document.blocks:
        print(f"\n[{source_label(block)}]\n{block.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
