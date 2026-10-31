"""tools/check_imports.py: dependency rules between trees and modules."""
import pytest


def test_repository_passes(tool, repo):
    code, out = tool("check_imports.py", "--root", repo)
    assert code == 0, out


@pytest.mark.parametrize("files, expected", [
    ({"harness/soliton_harness/stats/__init__.py": "import soliton.ir\n"},
     "harness/soliton_harness/stats/__init__.py:1: imports soliton.ir; harness/ may import soliton_harness, "
     "soliton_runtime"),
    ({"compiler/soliton/ir/types.py": "import mlx.core as mx\n"},
     "compiler/soliton/ir/types.py:1: imports mlx.core; soliton.ir may import numpy"),
    ({"compiler/soliton/backends/coreml/emit.py": "from soliton.models import registry\n"},
     "compiler/soliton/backends/coreml/emit.py:1: imports soliton.models; soliton.backends may import soliton.ir"),
    ({"compiler/soliton/models/qwen3_5/spec.py": "from ...lower import passes\n"},
     "compiler/soliton/models/qwen3_5/spec.py:1: imports soliton.lower; soliton.models may import"),
    ({"compiler/soliton/lower/p1.py": "import numpy\n"},
     "compiler/soliton/lower/p1.py:1: imports numpy; soliton.lower may import no third-party package"),
    ({"runtime/python/soliton_runtime/bundle.py": "import coremltools\n"},
     "runtime/python/soliton_runtime/bundle.py:1: imports coremltools; soliton_runtime.bundle may import numpy"),
    ({"harness/soliton_harness/report/__init__.py": "import importlib\nimportlib.import_module('soliton.lower')\n"},
     "harness/soliton_harness/report/__init__.py:2: imports soliton.lower; harness/ may import"),
    ({"tools/check_x.py": "import numpy\n"},
     "tools/check_x.py:1: imports numpy; tools/ uses the standard library only"),
    ({"compiler/soliton/utils.py": "x = 1\n"},
     "compiler/soliton/utils.py: module soliton.utils has no dependency rule"),
    ({"compiler/soliton/models/qwen3_5/tests/test_spec.py": "import pytest\nimport soliton_harness\n"},
     "test_spec.py:2: imports soliton_harness; compiler/ may import soliton, soliton_runtime"),
], ids=["harness-imports-compiler", "ir-imports-mlx", "backend-imports-models", "relative-import",
        "third-party-allowlist", "prototype-only-coremltools", "literal-import-module", "tools-stdlib-only",
        "unknown-module", "test-imports-harness"])
def test_python_violations_fail(tool, tree, files, expected):
    code, out = tool("check_imports.py", "--root", tree(files))
    assert code == 1
    assert expected in out
    assert out.count("error:") == 1, out


def test_allowed_imports_pass(tool, tree):
    root = tree({
        "compiler/soliton/lower/p1.py": "from soliton.ir import types\nfrom ..interp import run\n",
        "compiler/soliton/models/qwen3_5/tests/test_spec.py": "import pytest\nimport mlx.core\n",
        "compiler/soliton/cli/main.py": "import soliton.lower\nimport soliton_runtime\n",
        "runtime/python/soliton_runtime/prototype/run.py": "import coremltools\n",
        "harness/soliton_harness/eval/parity.py": "import soliton_runtime\nimport mlx.core\nfrom ..stats import t\n",
    })
    code, out = tool("check_imports.py", "--root", root)
    assert code == 0, out


@pytest.mark.parametrize("files, expected", [
    ({"harness/driver/Package.swift": '.target(name: "Core", dependencies: '
                                      '[.product(name: "SolitonRuntime", package: "runtime")])\n'},
     "harness/driver/Package.swift:1: uses product SolitonRuntime; harness/driver/ may use CSoliton, SolitonBenchCore"),
    ({"harness/driver/Sources/Core/Clock.swift": "import Foundation\nimport SolitonRuntime\n"},
     "harness/driver/Sources/Core/Clock.swift:2: imports SolitonRuntime"),
    ({"runtime/Package.swift": 'dependencies: [.package(url: "https://example.com/dep.git", from: "1.0.0")]\n'},
     "runtime/Package.swift:1: depends on a package by URL"),
    ({"harness/driver/Package.swift": 'dependencies: [.package(path: "../../app")]\n'},
     "harness/driver/Package.swift:1: depends on app; harness/driver/ may depend on runtime"),
], ids=["driver-uses-runtime-product", "driver-imports-runtime", "runtime-url-dependency", "driver-depends-on-app"])
def test_swift_violations_fail(tool, tree, files, expected):
    code, out = tool("check_imports.py", "--root", tree(files))
    assert code == 1
    assert expected in out
