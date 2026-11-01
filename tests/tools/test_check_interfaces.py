"""tools/check_interfaces.py: source and binary interface rules."""
import plistlib
import shutil
import subprocess

import pytest

HAS_SDK = shutil.which("xcrun") is not None and subprocess.run(
    ["xcrun", "--sdk", "macosx", "--show-sdk-path"], capture_output=True).returncode == 0
needs_sdk = pytest.mark.skipif(not HAS_SDK, reason="needs Xcode's macOS SDK (xcrun)")


def test_repository_sources_pass(tool, repo):
    code, out = tool("check_interfaces.py", "--root", repo)
    assert code == 0, out


@pytest.mark.parametrize("source, expected", [
    ("import coremltools as ct\nspec = ct.models.MLModel('m.mlpackage')._spec\n",
     "x.py:2: accesses _spec, an underscore-prefixed member of a third-party package"),
    ("import coremltools as ct\nmodel = ct.models.MLModel('m')\nprint(model._spec)\n",
     "x.py:3: accesses _spec"),
    ("from coremltools.models import _deprecation\n",
     "x.py:1: imports _deprecation from coremltools.models"),
    ("import coremltools as ct\nm = ct.models.MLModel('m')\ngetattr(m, '_spec')\n",
     "x.py:3: reaches _spec"),
    ("import ctypes\nctypes.CDLL('/System/Library/Frameworks/Foo.framework/Foo')\n",
     "x.py:2: loads library '/System/Library/Frameworks/Foo.framework/Foo' dynamically"),
    ("import ctypes\nlib = ctypes.CDLL(None)\n", "x.py:2: opens the process's own symbol table"),
    ("import ctypes.util\nctypes.util.find_library('c')\n", "x.py:2: resolves a system library by name"),
    ("import os\nos.environ['SOME_KNOB']\n", "x.py:2: uses environment variable SOME_KNOB"),
    ("import os\nname = 'X'\nos.getenv(name)\n", "x.py:3: reads or sets an environment variable whose name is not"),
    ("import subprocess\nsubprocess.run(['x'], env={'OTHER_KNOB': '1'})\n",
     "x.py:2: uses environment variable OTHER_KNOB"),
], ids=["underscore-attribute", "underscore-attribute-via-binding", "underscore-import", "underscore-getattr",
        "load-system-library", "process-symbol-table", "find-library", "env-not-allowlisted", "env-not-literal",
        "env-for-subprocess"])
def test_python_violations_fail(tool, tree, source, expected):
    code, out = tool("check_interfaces.py", "--root", tree({"compiler/soliton/x.py": source}))
    assert code == 1
    assert expected in out


def test_python_allowed_patterns_pass(tool, tree):
    root = tree({
        "compiler/soliton/x.py": (
            "import ctypes\nimport os\n\n"
            "class A:\n    def __init__(self):\n        self._x = 1\n\n    def f(self):\n        return self._x\n\n"
            "def load(path):\n    return ctypes.CDLL(path)\n\n"
            "home = os.environ.get('SOLITON_HOME')\nknob = os.environ.get('SOME_KNOB')\nos._exit\n"),
        "tools/interfaces-allowlist.toml": '[environment]\nSOME_KNOB = "documented at https://example.com"\n',
    })
    code, out = tool("check_interfaces.py", "--root", root)
    assert code == 0, out


@pytest.mark.parametrize("source, expected", [
    ('let h = dlopen("/usr/lib/libz.dylib", RTLD_NOW)\n', "a.swift:1: loads code dynamically (dlopen)"),
    ('let c: AnyClass? = NSClassFromString("Thing")\n', "a.swift:1: looks up code by string (NSClassFromString)"),
    ('@_silgen_name("thing") func thing()\n', "a.swift:1: binds a function to a symbol by name"),
    ('let b = Bundle(identifier: "com.apple.something")\n', "a.swift:1: loads a system bundle"),
    ('let v = ProcessInfo.processInfo.environment["SOME_KNOB"]\n', "a.swift:1: uses environment variable SOME_KNOB"),
    ('UserDefaults.standard.bool(forKey: "SomeKey")\n', "a.swift:1: uses settings key or domain SomeKey"),
], ids=["dlopen", "class-from-string", "silgen-name", "system-bundle", "environment", "settings-key"])
def test_swift_violations_fail(tool, tree, source, expected):
    code, out = tool("check_interfaces.py", "--root", tree({"runtime/Sources/SolitonRuntime/a.swift": source}))
    assert code == 1
    assert expected in out


def test_comments_are_ignored(tool, tree):
    source = "// dlopen( and NSClassFromString( are not used here\n/* dlsym( */\nlet x = 1\n"
    code, out = tool("check_interfaces.py", "--root", tree({"runtime/Sources/SolitonRuntime/a.swift": source}))
    assert code == 0, out


@needs_sdk
def test_modules_and_frameworks_outside_the_sdk_fail(tool, tree):
    root = tree({
        "runtime/Package.swift": ('import PackageDescription\nlet p = Package(name: "R", targets: [.target(name: "R", '
                                  'linkerSettings: [.linkedFramework("NotARealFramework"), '
                                  '.unsafeFlags(["-F/tmp"])])])\n'),
        "runtime/Sources/R/a.swift": "import Foundation\nimport NotARealModule\n",
        "runtime/Sources/R/b.c": "#include <NotARealFramework/Header.h>\n#include <sys/types.h>\n",
    })
    code, out = tool("check_interfaces.py", "--root", root)
    assert code == 1
    assert "a.swift:2: imports module NotARealModule, which the SDK does not provide" in out
    assert "b.c:1: includes headers of NotARealFramework" in out
    assert "links framework NotARealFramework" in out
    assert "passes unchecked compiler or linker flags" in out
    assert out.count("error:") == 4, out


def test_entitlements_need_an_allowlist_entry(tool, tree):
    root = tree({"tools/interfaces-allowlist.toml": "[entitlements]\n"})
    (root / "app").mkdir()
    (root / "app/Lab.entitlements").write_bytes(plistlib.dumps({"com.example.test-key": True}))
    code, out = tool("check_interfaces.py", "--root", root)
    assert code == 1
    assert "app/Lab.entitlements: entitlement com.example.test-key is not in" in out


@needs_sdk
@pytest.mark.skipif(shutil.which("clang") is None, reason="needs clang")
def test_binary_scan(tool, tmp_path):
    def cc(*args):
        subprocess.run(["clang", *map(str, args)], check=True, capture_output=True)

    (tmp_path / "clean.c").write_text('#include <stdio.h>\nint main(void) { puts("ok"); return 0; }\n')
    (tmp_path / "thermal.m").write_text("#import <Foundation/Foundation.h>\n"  # objc_msgSend selector stubs
                                        "extern void *__dso_handle;\n"  # defined by the linker for each image
                                        "long f(void) { return [[NSProcessInfo processInfo] thermalState]; }\n"
                                        "void *g(void) { return &__dso_handle; }\n")
    (tmp_path / "missing.c").write_text("void soliton_fixture_missing(void);\n"
                                        "void f(void) { soliton_fixture_missing(); }\n")
    (tmp_path / "extra.c").write_text("int extra(void) { return 1; }\n")
    (tmp_path / "app.c").write_text("int extra(void);\nint main(void) { return extra(); }\n")
    cc("-o", tmp_path / "clean", tmp_path / "clean.c")
    cc("-c", "-o", tmp_path / "missing.o", tmp_path / "missing.c")
    cc("-c", "-o", tmp_path / "thermal.o", tmp_path / "thermal.m")
    lib = tmp_path / "lib" / "libextra.dylib"
    lib.parent.mkdir()
    cc("-dynamiclib", "-o", lib, "-install_name", lib, tmp_path / "extra.c")
    cc("-o", tmp_path / "app", tmp_path / "app.c", "-L", lib.parent, "-lextra")

    code, out = tool("check_interfaces.py", "--binaries", tmp_path / "clean", tmp_path / "thermal.o",
                     tmp_path / "missing.o", tmp_path / "app")
    assert code == 1
    assert "missing.o: imports symbols that no SDK interface stub exports" in out
    assert "_soliton_fixture_missing" in out
    assert f"app: links {lib}, which has no interface stub in the SDK" in out
    assert "app: imports symbols that no SDK interface stub exports and no scanned file defines: _extra" in out
    assert "clean:" not in out and "thermal.o" not in out
    assert out.count("error:") == 3, out
