"""Локальный запуск pytest в отдельном временном каталоге Windows."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main(args: list[str]) -> int:
    if any(arg.split("=", 1)[0] == "--basetemp" for arg in args):
        print("test-local.cmd задаёт --basetemp автоматически.", file=sys.stderr)
        return 2

    venv = Path(__file__).resolve().parents[1] / ".venv"
    if venv.is_symlink() or venv.is_junction():
        print("Для временных файлов нужна локальная папка .venv.", file=sys.stderr)
        return 2

    run = Path(tempfile.mkdtemp(prefix="docmind-pytest-", dir=venv))
    try:
        # pytest очищает существующий basetemp. Передаём ещё не созданную подпапку.
        command = [sys.executable, "-m", "pytest", "-q", f"--basetemp={run / 'tmp'}"]
        return subprocess.run([*command, *args], check=False).returncode
    finally:
        try:
            if run.resolve(strict=True) == run:
                shutil.rmtree(run)
            else:
                print(f"Путь изменился, очистка пропущена: {run}", file=sys.stderr)
        except OSError as exc:
            print(f"Не удалось очистить {run}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
