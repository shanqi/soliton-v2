"""tools/check_models.py: every override and marker has a parity test, every guard a failing-config test."""

PACKAGE = "compiler/soliton/models/fam"
OVERRIDES = '''TESTS = "compiler/soliton/models/fam/tests"
OVERRIDES = [Override("swap", "why", module, "f", replace, f"{TESTS}/test_overrides.py::test_swap")]
MARKERS = [CompositeMarker("soliton.core", 1, "pkg.core", module, "core", parity_test="nowhere.py::test_core")]
'''
GUARDS = '''GUARDS = [Guard("checked-guard", check), Guard("unchecked-guard", check)]
KEYS = ConfigKeys(consumed=frozenset())
'''


def package(tree, **files):
    base = {f"{PACKAGE}/{name}": "" for name in ("__init__.py", "spec.py", "host.py", "tests/__init__.py")}
    base |= {f"{PACKAGE}/overrides.py": OVERRIDES, f"{PACKAGE}/guards.py": GUARDS,
             f"{PACKAGE}/tests/test_guards.py": 'CASES = {"checked-guard": 1}\n',
             f"{PACKAGE}/tests/test_overrides.py": "def test_swap():\n    pass\n"}
    return tree({**base, **{f"{PACKAGE}/{k}": v for k, v in files.items()}})


def test_repository_packages_pass(tool, repo):
    code, out = tool("check_models.py", "--root", repo)
    assert code == 0, out


def test_missing_tests_are_reported(tool, tree):
    code, out = tool("check_models.py", "--root", package(tree))
    assert code == 1
    assert "CompositeMarker names parity test nowhere.py::test_core, which does not exist" in out
    assert "guard unchecked-guard has no failing-config test" in out
    assert "guard config-keys-accounted has no failing-config test" in out
    assert "guard checked-guard" not in out and "test_swap" not in out


def test_a_declaration_without_a_parity_test_and_missing_files(tool, tree):
    root = package(tree, **{"overrides.py": 'OVERRIDES = [Override("swap", "why", module, "f", replace)]\n'})
    (root / PACKAGE / "host.py").unlink()
    code, out = tool("check_models.py", "--root", root)
    assert code == 1
    assert "Override declares no parity test" in out and "no host.py" in out
