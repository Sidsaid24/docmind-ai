"""Измерения процесса и системы. Отчёты не содержат тексты и сообщения исключений."""

import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns

MIB = 1024 ** 2
P95_MIN = 20


class StopRun(Exception):
    """Достигнут предел ресурсов или запрошена остановка."""


def _command(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def swap_bytes() -> int | None:
    if sys.platform == "darwin":
        raw = _command("/usr/sbin/sysctl", "-n", "vm.swapusage")
        match = re.search(r"used\s*=\s*([\d.,]+)([KMGT])", raw or "")
        if match:
            return int(float(match[1].replace(",", ".")) * 1024 ** ("KMGT".index(match[2]) + 1))
    elif sys.platform.startswith("linux"):
        try:
            values = dict(re.findall(r"(SwapTotal|SwapFree):\s+(\d+)", Path("/proc/meminfo").read_text()))
            return (int(values["SwapTotal"]) - int(values["SwapFree"])) * 1024
        except (OSError, KeyError, ValueError):
            return None
    return None


def process_memory() -> tuple[int | None, dict[str, int] | None, dict[str, int] | None]:
    """Один снимок PID/PPID. Не переносим PID между снимками после выхода процесса."""
    if os.name == "nt":
        raw = _command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                       'Get-CimInstance Win32_Process | ForEach-Object { '
                       '"$($_.ProcessId) $($_.ParentProcessId) $($_.WorkingSetSize) $($_.Name)" }')
        scale = 1
    else:
        raw = _command("ps", "-axo", "pid=,ppid=,rss=,comm=")
        scale = 1024
    if not raw:
        return None, None, None
    tree = {}
    for line in raw.splitlines():
        row = line.split(None, 3)
        if len(row) != 4 or not all(v.isdecimal() for v in row[:3]):
            continue
        pid, parent, rss, path = row
        name = Path(path).name.lower().removesuffix(".exe")
        tree[pid] = parent, int(rss) * scale, name
    if not tree:
        return None, None, None

    services, runners = {}, {}
    python = None
    roots = {"ollama", "ollama app"}
    for pid, (parent, rss, name) in tree.items():
        if int(pid) == os.getpid():
            python = rss
            continue
        if name in roots:
            services[pid] = rss
            continue
        # Учитываем и промежуточные процессы, но не чужой standalone llama-server.
        seen = {pid}
        runner = False
        current = pid
        while parent in tree and parent not in seen:
            seen.add(parent)
            executable = tree[current][2]
            runner |= executable in {"llama-server", "ollama_llama_server", "ollama-runner"}
            if tree[parent][2] in roots:
                target = runners if runner else services
                target[pid] = rss
                break
            current = parent
            parent = tree[current][0]
    return python, services, runners


def model_memory(model: str) -> dict[str, int | None]:
    """Только уже загруженная локальная модель. GET не запускает генерацию."""
    data = dict.fromkeys(("model_loaded", "model_size_bytes", "model_size_vram_bytes",
                          "model_context_length"))
    connection = HTTPConnection("127.0.0.1", 11434, timeout=0.25)
    try:
        connection.request("GET", "/api/ps")
        response = connection.getresponse()
        if response.status != 200:
            return data
        payload = json.loads(response.read(65537))
    except (OSError, HTTPException, ValueError, RecursionError):
        return data
    finally:
        connection.close()
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return data
    for item in models:
        if not isinstance(item, dict) or not isinstance(item.get("name") or item.get("model"), str):
            return data
        if model not in (item.get("name"), item.get("model")):
            continue
        data["model_loaded"] = 1
        for key, field in (("size", "model_size_bytes"), ("size_vram", "model_size_vram_bytes"),
                           ("context_length", "model_context_length")):
            value = item.get(key)
            if type(value) is int and value >= 0:
                data[field] = value
        return data
    data["model_loaded"] = 0
    return data


def system_memory() -> dict[str, int | None]:
    data = dict.fromkeys(("pressure_level", "compressor_bytes", "swapins", "swapouts"))
    if sys.platform == "darwin":
        level = (_command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level") or "").strip()
        if level.isdecimal():
            data["pressure_level"] = int(level)
        raw = _command("/usr/bin/vm_stat") or ""
        pages = re.search(r"page size of (\d+)", raw)
        occupied = re.search(r"Pages occupied by compressor:\s+(\d+)", raw)
        if pages and occupied:
            data["compressor_bytes"] = int(pages[1]) * int(occupied[1])
        for key, value in re.findall(r"(Swapins|Swapouts):\s+(\d+)", raw):
            data[key.lower()] = int(value)
    elif sys.platform.startswith("linux"):
        try:
            raw = Path("/proc/vmstat").read_text()
        except (OSError, UnicodeError):
            return data
        for direction, value in re.findall(r"pswp(in|out)\s+(\d+)", raw):
            data[f"swap{direction}s"] = int(value)
    return data


def peak_rss() -> int | None:
    if os.name == "nt":
        return None
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value * (1 if sys.platform == "darwin" else 1024)


def disk_size(directory: Path) -> tuple[int | None, int | None]:
    if not directory.is_dir():
        return None, None
    logical, allocated = 0, 0
    for root, dirs, files in os.walk(directory, followlinks=False):
        for name in files + dirs:
            path = Path(root) / name
            if path.is_symlink() or path.is_junction():
                raise StopRun("unsafe_path")
            if name in files:
                info = path.stat()
                logical += info.st_size
                allocated += getattr(info, "st_blocks", 0) * 512
    return logical, allocated if hasattr(os.stat_result, "st_blocks") else None


def warning_events(samples: list[dict]) -> list[dict] | None:
    """Интервалы по монотонным меткам. Открытый интервал ограничен последним снимком."""
    if not any(s["pressure_level"] in (1, 2, 4) for s in samples):
        return None
    events = []
    start = None
    for sample in samples:
        level = sample["pressure_level"]
        if level == 2 and start is None:
            start = sample["ns"]
        if start is not None and (level != 2 or sample is samples[-1]):
            events.append(dict(start_ms=(start - samples[0]["ns"]) / 1e6,
                               duration_ms=(sample["ns"] - start) / 1e6,
                               truncated=level not in (1, 4)))
            start = None
    return events


class Monitor:
    def __init__(self, directory: Path, swap_mib: int, reserve_mib: int,
                 model: str | None = None) -> None:
        self.model = model
        self.guard_pressure = model is not None and sys.platform == "darwin"
        self.directory = directory
        self.limit = swap_mib * MIB
        self.reserve = reserve_mib * MIB
        self.samples: list[dict] = []
        self.reason = ""
        self.stage = "startup"
        self.done = Event()
        self.thread = Thread(target=self._watch, daemon=True)

    def sample(self) -> None:
        swap = swap_bytes()
        try:
            free = shutil.disk_usage(self.directory).free
        except OSError:
            free = None
        initial = self.samples[0]["swap_bytes"] if self.samples else swap
        growth = None if swap is None or initial is None else swap - initial
        if free is None:
            self.reason = "disk_unavailable"
        elif free < self.reserve:
            self.reason = "disk_reserve"
        elif initial is not None and swap is None:
            self.reason = "swap_unavailable"
        elif growth is not None and growth >= self.limit:
            self.reason = "swap_limit"
        extra = system_memory()
        timestamp = perf_counter_ns()
        level = extra["pressure_level"]
        if self.guard_pressure and not self.reason:
            if level == 4:
                self.reason = "pressure_critical"
            elif level == 2 and not self.samples:
                self.reason = "pressure_warning"
            elif level not in (1, 2):
                self.reason = "pressure_unavailable"
        rss, ollama, runners = process_memory()
        for key in ("swapins", "swapouts"):
            value = extra[key]
            start = self.samples[0][key] if self.samples else value
            extra[key + "_delta"] = (value - start if start is not None and value is not None
                                    and value >= start else None)
        if self.model:
            extra.update(model_memory(self.model))
        self.samples.append(dict(ns=timestamp, stage=self.stage, python_rss_bytes=rss,
                                 ollama_rss_bytes_by_pid=ollama, swap_bytes=swap,
                                 runner_rss_bytes_by_pid=runners, swap_delta_bytes=growth,
                                 free_bytes=free, **extra))

    def _watch(self) -> None:
        while not self.done.wait(.5):
            try:
                self.sample()
            except (OSError, ValueError):
                self.reason = "monitor_error"
            if self.reason:
                return

    def check(self) -> None:
        if self.reason:
            raise StopRun(self.reason)
        if (self.directory / "STOP").exists():
            raise StopRun("stop_file")

    @contextmanager
    def watch(self) -> Iterator[None]:
        self.sample()
        self.check()
        self.thread.start()
        try:
            yield
        finally:
            self.done.set()
            self.thread.join()
            self.sample()


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["metric"], row["phase"], row["unit"])
        groups.setdefault(key, []).append(row)
    result = []
    for (name, phase, unit), group in sorted(groups.items()):
        values = sorted(r["value"] for r in group if r["status"] == "ok")
        n = len(values)
        result.append(dict(
            metric=name, phase=phase, unit=unit, attempts=len(group), count=n,
            errors=sum(r["status"] == "error" for r in group),
            timeouts=sum(r["status"] == "timeout" for r in group),
            stopped=sum(r["status"] == "stopped" for r in group),
            unavailable=sum(r["status"] == "unavailable" for r in group),
            min=values[0] if n else None, median=statistics.median(values) if n else None,
            max=values[-1] if n else None,
            p95=values[math.ceil(.95 * n) - 1] if n >= P95_MIN else None,
        ))
    return result


class Metrics:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.phase = "cold"

    def record(self, name: str, value: float | None, unit: str = "ms",
               status: str | None = None) -> None:
        self.rows.append(dict(metric=name, phase=self.phase, value=value, unit=unit,
                              status=status or ("unavailable" if value is None else "ok")))

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        start = perf_counter_ns()
        try:
            yield
        except (StopRun, KeyboardInterrupt):
            self.record(name, None, status="stopped")
            raise
        except Exception as exc:
            # Только регистрируем отказ, исходное исключение обрабатывает вызывающий код.
            timeout = isinstance(exc.__cause__ or exc, (TimeoutError, subprocess.TimeoutExpired))
            self.record(name, None, status="timeout" if timeout else "error")
            raise
        else:
            self.record(name, (perf_counter_ns() - start) / 1e6)

    def write(self, directory: Path, environment: dict, monitor: Monitor, status: str) -> None:
        self.phase = "run"
        self.record("python_peak_rss", peak_rss(), "bytes")
        for sample in monitor.samples:
            for name in ("python_rss_bytes", "swap_bytes", "swap_delta_bytes", "free_bytes"):
                self.record(name, sample[name], "bytes")
            for name, unit in (("pressure_level", "level"), ("compressor_bytes", "bytes"),
                               ("swapins", "count"), ("swapouts", "count"),
                               ("swapins_delta", "count"), ("swapouts_delta", "count"),
                               ("model_loaded", "flag"), ("model_size_bytes", "bytes"),
                               ("model_size_vram_bytes", "bytes"), ("model_context_length", "tokens")):
                if name in sample:
                    self.record(name, sample[name], unit)
            for role in ("ollama", "runner"):
                processes = sample[f"{role}_rss_bytes_by_pid"]
                if not processes:
                    self.record(role + "_rss", None, "bytes")
                for pid, rss in (processes or {}).items():
                    self.record(f"{role}_rss_pid_{pid}", rss, "bytes")
        events = warning_events(monitor.samples)
        self.record("warning_events", len(events) if events is not None else None, "count")
        self.record("warning_total", sum(e["duration_ms"] for e in events) if events is not None else None)
        for event in events or []:
            self.record("warning_duration", event["duration_ms"])
        summary = summarize(self.rows)
        data = dict(status=status, measurements=self.rows, samples=monitor.samples, warning_events=events,
                    summary=summary)
        for file, payload in [("environment.json", environment), ("metrics.json", data)]:
            with (directory / file).open("x", encoding="utf-8") as out:
                json.dump(payload, out, ensure_ascii=False, indent=2, allow_nan=False)
        with (directory / "summary.csv").open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(summary[0]))
            writer.writeheader()
            for row in summary:
                writer.writerow({k: "NA" if v is None else v for k, v in row.items()})
