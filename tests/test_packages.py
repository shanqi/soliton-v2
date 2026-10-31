"""The three Python packages are installed and importable."""
import importlib

import pytest


@pytest.mark.parametrize("name", ["soliton", "soliton_harness", "soliton_runtime"])
def test_package_imports(name):
    assert importlib.import_module(name).__doc__
