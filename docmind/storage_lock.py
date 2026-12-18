"""Один процесс-владелец локальной базы, несколько клиентов внутри него."""
import errno
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock


class StorageBusy(ValueError):
    """Другой процесс удерживает блокировку каталога."""


@dataclass
class Lease:
    directory: Path
    fd: int
    writer: RLock = field(default_factory=RLock)
    users: int = 1
    pid: int = field(default_factory=os.getpid)


_guard = RLock()
_leases: dict[Path, Lease] = {}


def _lock(directory: Path) -> int:
    path = directory / ".docmind.lock"
    if path.is_symlink() or path.is_junction():
        raise ValueError("Недопустимая ссылка вместо файла блокировки DocMind.")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Для блокировки DocMind требуется обычный файл без ссылок.")
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise StorageBusy(
                "База DocMind занята другим процессом. Остановите Streamlit или "
                "дождитесь завершения команды CLI и повторите операцию."
            ) from exc
        return fd
    except BaseException:
        os.close(fd)
        raise


def acquire(directory: Path) -> Lease:
    directory = directory.resolve(strict=True)
    with _guard:
        lease = _leases.get(directory)
        if lease is None:
            lease = Lease(directory, _lock(directory))
            _leases[directory] = lease
        elif lease.pid != os.getpid():
            raise StorageBusy("Нельзя наследовать открытую базу через fork. Запустите новый процесс.")
        else:
            lease.users += 1
        return lease


def release(lease: Lease) -> None:
    with _guard:
        lease.users -= 1
        if not lease.users:
            del _leases[lease.directory]
            # Закрытие снимает блокировку ОС. Удаление файла создало бы гонку inode.
            os.close(lease.fd)
