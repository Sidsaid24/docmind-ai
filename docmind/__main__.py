"""Запуск пакета командой python -m docmind."""

from . import __version__


def main() -> None:
    print(f"DocMind AI v{__version__}")


if __name__ == "__main__":
    main()
