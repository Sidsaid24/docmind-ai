import csv
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools import benchmark_metrics as bm


def test_process_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = f"""{os.getpid()} 1 4 python
100001 1 2 /bin/Ollama
100002 100001 3 /bin/ollama
100003 100002 4 /bin/helper
100004 100003 5 /bin/llama-server
100004 100003 5 /bin/llama-server
100005 100004 6 worker
100006 1 7 llama-server
100007 1 7 ollama-other
100008 100009 7 other
100009 100008 7 other
"""
    data = iter([raw, "100002 1 3 ollama.exe", None])
    monkeypatch.setattr(bm, "_command", lambda *args: next(data))
    unit = 1 if os.name == "nt" else 1024
    python, services, runners = bm.process_memory()
    assert python == 4 * unit
    assert services == {"100001": 2*unit, "100002": 3*unit, "100003": 4*unit}
    assert runners == {"100004": 5*unit, "100005": 6*unit}
    assert not services.keys() & runners.keys()
    assert bm.process_memory() == (None, {"100002": 3*unit}, {})
    assert bm.process_memory() == (None, None, None)


@pytest.mark.parametrize("body,loaded", [(b"bad", None), (b'{"models":[]}', 0),
                                         (b'{"models":[null]}', None), (None, None)])
def test_api_missing(monkeypatch: pytest.MonkeyPatch, body: bytes | None, loaded: int | None) -> None:
    client = Mock()
    monkeypatch.setattr(bm, "HTTPConnection", Mock(return_value=client))
    response = client.getresponse.return_value
    response.status = 200
    response.read.return_value = body
    if body is None:
        client.request.side_effect = TimeoutError()
    data = bm.model_memory("test")
    assert data["model_loaded"] == loaded and data["model_size_bytes"] is None
    client.close.assert_called_once()


def test_mac_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm.sys, "platform", "darwin")
    raw = iter(["1", "page size of 16384 bytes\nPages occupied by compressor: 3.\nSwapins: 7.\nSwapouts: 9.",
                "2", "Swapins: 10.\nSwapouts: 16."])
    monkeypatch.setattr(bm, "_command", lambda *args: next(raw))
    monkeypatch.setattr(bm, "swap_bytes", lambda: 100)
    monkeypatch.setattr(bm, "peak_rss", lambda: 300)
    monkeypatch.setattr(bm, "process_memory", lambda: (200, {"12": 30}, {"13": 50}))
    client = Mock()
    monkeypatch.setattr(bm, "HTTPConnection", Mock(return_value=client))
    response = client.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({"models": [{"name": "private", "size": 6},
        {"model": "test", "size": 70, "size_vram": 40, "context_length": 4096}]}).encode()
    monitor = bm.Monitor(tmp_path, 512, 1, model="test")
    monitor.sample()
    monitor.sample()
    client.request.assert_called_with("GET", "/api/ps")
    bm.Metrics().write(tmp_path, {}, monitor, "completed")
    report = (tmp_path / "metrics.json").read_text(encoding="utf-8")
    assert "private" not in report
    first, last = json.loads(report)["samples"]
    assert first["compressor_bytes"] == 49152
    assert last["swapins_delta"] == 3 and last["swapouts_delta"] == 7
    assert last["pressure_level"] == 2 and last["model_context_length"] == 4096
    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as stream:
        values = {row["metric"]: row["max"] for row in csv.DictReader(stream)}
    assert values["runner_rss_pid_13"] == "50" and values["ollama_rss_pid_12"] == "30"
    assert values["model_size_vram_bytes"] == "40" and values["model_size_bytes"] == "70"


def test_optional_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm.sys, "platform", "darwin")
    monkeypatch.setattr(bm, "_command", lambda *args: None)
    monkeypatch.setattr(bm, "swap_bytes", lambda: 0)
    monitor = bm.Monitor(tmp_path, 512, 1)
    monitor.sample()
    monitor.check()
    for key in ("pressure_level", "compressor_bytes", "swapins_delta", "runner_rss_bytes_by_pid"):
        assert monitor.samples[0][key] is None


def test_disk_reserve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm.shutil, "disk_usage", lambda path: Mock(free=2048 * bm.MIB - 1))
    monkeypatch.setattr(bm, "_command", lambda *args: None)
    monitor = bm.Monitor(tmp_path, 512, 2048)
    monitor.sample()
    with pytest.raises(bm.StopRun, match="disk_reserve"):
        monitor.check()


def test_warning_timing() -> None:
    samples = [dict(ns=i * 1000000, pressure_level=level) for i, level in enumerate((1, 2, 2, 1, 2, 2))]
    assert bm.warning_events(samples) == [
        dict(start_ms=1, duration_ms=2, truncated=False),
        dict(start_ms=4, duration_ms=1, truncated=True)]
    assert bm.warning_events([dict(pressure_level=None)]) is None
    assert bm.warning_events(samples[:1]) == []


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_pressure_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(bm.sys, "platform", platform)
    monkeypatch.setattr(bm, "swap_bytes", lambda: 10)
    monkeypatch.setattr(bm, "model_memory", lambda name: {})
    monkeypatch.setattr(bm, "process_memory", lambda: (None, None, None))
    levels = iter([1, None])
    monkeypatch.setattr(bm, "system_memory", lambda: dict(pressure_level=next(levels), swapins=0, swapouts=0))
    monitor = bm.Monitor(tmp_path, 512, 1, model="test")
    monitor.sample()
    monitor.check()
    monitor.sample()
    if platform == "darwin":
        with pytest.raises(bm.StopRun, match="pressure_unavailable"):
            monitor.check()
    else:
        monitor.check()
