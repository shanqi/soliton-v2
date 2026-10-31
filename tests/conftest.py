"""Shared fixtures for the cross-tree tests."""
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def repo():
    return REPO


@pytest.fixture
def tool():
    """Run a check from tools/ with this interpreter; returns (exit code, combined output)."""

    def run(name, *args, stdin=None):
        proc = subprocess.run([sys.executable, str(REPO / "tools" / name), *map(str, args)],
                              input=stdin, capture_output=True, text=True)
        return proc.returncode, proc.stdout + proc.stderr

    return run


@pytest.fixture
def tree(tmp_path):
    """Write files into a scratch working tree: tree({"rel/path": "text"}) returns its root."""
    root = tmp_path / "repo"

    def write(files):
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    return write
