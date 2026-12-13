import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_module_prints_project_version(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as config:
            version = tomllib.load(config)["project"]["version"]

        result = subprocess.run(
            [sys.executable, "-m", "docmind"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), f"DocMind AI v{version}")
