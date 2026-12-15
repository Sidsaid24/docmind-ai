"""Запуск пакета командой python -m docmind."""

import argparse
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

from . import __version__, ollama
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


def run_index_command(args: argparse.Namespace) -> int:
    from .documents import DocumentError
    from .embeddings import Embedder, EmbeddingError

    try:
        from chromadb.errors import ChromaError
        from .indexing import index_document, source_key
        from .rag import answer_question
        from .search import search_documents
        from .storage import ChromaStore
    except ImportError as exc:
        print(f"Не удалось импортировать {exc.name}. Установите .[search,embeddings].",
              file=sys.stderr)
        return 1

    try:
        with closing(ChromaStore(Path("data"))) as store:
            if args.command == "index":
                count = index_document(args.path, store, Embedder(), args.chunk_size, args.chunk_overlap)
                print(f"Записано чанков: {count}" if count else "Документ уже проиндексирован.")
            elif args.command == "remove":
                store.remove(source_key(args.path, store.root))
                print("Документ удалён из индекса. Исходный файл сохранён.")
            elif args.command == "list":
                counts = store.document_counts()
                if not counts:
                    print("Индекс пуст. Добавьте документ командой index.")
                for key, count in counts.items():
                    print(f"{key} | {Path(key).suffix[1:].upper()} | Чанков: {count}")
            elif args.command == "stats":
                print(f"Документов: {len(store.active)} | Чанков: {store.count()}")
            else:
                keys = [source_key(path, store.root) for path in args.document]
                hits = search_documents(args.query, store, Embedder(), args.top_k, sources=keys,
                                        hybrid=args.mode == "hybrid", expand=args.command == "ask")
                if not hits:
                    print("Индекс пуст. Добавьте документ командой index.")
                    return 0
                if args.command == "ask":
                    answer = answer_question(args.query, hits, args.model)
                    if answer is None:
                        print("В найденных фрагментах недостаточно подтверждённых данных."
                              if any("а" <= c <= "я" for c in args.query.lower())
                              else "Insufficient evidence in the retrieved documents.")
                    else:
                        print(answer.text)
                        for rank, hit in enumerate(answer.sources, 1):
                            print(f"[{rank}] {hit.path} | {source_label(hit.block)} | Чанк {hit.number}")
                    return 0
                metric = "RRF" if args.mode == "hybrid" else "Сходство"
                for rank, hit in enumerate(hits, 1):
                    print(f"{rank}. {hit.path} | {source_label(hit.block)} | Чанк {hit.number} "
                          f"| {metric}: {hit.score:.5f}\n{hit.block.text}\n")
    except (DocumentError, EmbeddingError, ollama.OllamaError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (ChromaError, OSError, RuntimeError) as exc:
        print(f"Ошибка индекса ({type(exc).__name__}). Проверьте права на data/chroma/, "
              "свободное место и закройте другие процессы DocMind.", file=sys.stderr)
        return 1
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
    index = commands.add_parser("index", help="Добавить или обновить документ в data/")
    search = commands.add_parser("search", help="Найти фрагменты по смыслу")
    ask = commands.add_parser("ask", help="Ответить по документам через локальную Ollama")
    ask.add_argument("--model", default=ollama.DEFAULT_MODEL, help="Локальная модель Ollama")
    for command in (search, ask):
        command.add_argument("--mode", choices=["semantic", "hybrid"],
                             default="hybrid" if command is ask else "semantic",
                             help="Поиск через E5 или E5 вместе с BM25")
        command.add_argument("query", help="Поисковый запрос")
        command.add_argument("--top-k", type=int, default=5, help="Число результатов от 1 до 20")
        command.add_argument("--document", action="append", default=[], metavar="PATH",
                             help="Искать в файле из data/. Можно повторять.")
    commands.add_parser("list", help="Перечислить документы индекса")
    commands.add_parser("stats", help="Показать размер индекса")
    remove = commands.add_parser("remove", help="Удалить из индекса, сохранив файл")
    remove.add_argument("path", help="Путь к документу")
    for command in (chunk, doc, index):
        command.add_argument("path", help="Путь к PDF, DOCX или TXT")
        command.add_argument("--chunk-size", type=int, default=DEFAULT_SIZE, help="Максимум символов")
        command.add_argument("--chunk-overlap", type=int, default=DEFAULT_OVERLAP,
                             help="Перекрытие от 0 до размера чанка минус один")
    chunk.add_argument("--show", type=int, metavar="N", help="Показать чанк с номером N от 1")
    args = parser.parse_args()
    if args.command in {"index", "search", "ask", "stats", "remove", "list"}:
        return run_index_command(args)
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
