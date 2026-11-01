"""tools/check_models.py: every override and marker has a parity test, every guard a failing-config test, and
nothing that only looks like one passes."""

PACKAGE = "compiler/soliton/models/fam"
TESTS = f"{PACKAGE}/tests"
OVERRIDES = f'''TESTS = "{TESTS}"
OVERRIDES = [Override("swap", "why", module, "f", replace, f"{{TESTS}}/test_overrides.py::test_swap")]
MARKERS = [CompositeMarker("soliton.core", 1, "pkg.core", module, "core",
                           parity_test=f"{{TESTS}}/test_overrides.py::test_core")]
'''
GUARDS = '''GUARDS = [Guard("checked-guard", check), Guard(name="keyword-guard", check=check)]
'''
TEST_GUARDS = 'CASES = {"checked-guard": 1, "keyword-guard": 2, "config-keys-accounted": 3}\n'
TEST_OVERRIDES = "def test_swap():\n    pass\n\n\ndef test_core():\n    pass\n"


def package(tree, **files):
    base = {f"{PACKAGE}/{name}": "" for name in ("__init__.py", "spec.py", "host.py", "tests/__init__.py")}
    base |= {f"{PACKAGE}/overrides.py": OVERRIDES, f"{PACKAGE}/guards.py": GUARDS,
             f"{PACKAGE}/tests/test_guards.py": TEST_GUARDS, f"{PACKAGE}/tests/test_overrides.py": TEST_OVERRIDES}
    return tree({**base, **{f"{PACKAGE}/{k}": v for k, v in files.items()}})


def problems(tool, root):
    code, out = tool("check_models.py", "--root", root)
    return code, out


def test_repository_packages_pass(tool, repo):
    code, out = tool("check_models.py", "--root", repo)
    assert code == 0, out


def test_a_complete_package_passes(tool, tree):
    code, out = problems(tool, package(tree))
    assert code == 0, out


def test_missing_tests_are_reported(tool, tree):
    root = package(tree, **{"tests/test_guards.py": 'CASES = {"checked-guard": 1}\n',
                            "tests/test_overrides.py": "def test_swap():\n    pass\n"})
    code, out = problems(tool, root)
    assert code == 1
    assert "CompositeMarker names parity test compiler/soliton/models/fam/tests/test_overrides.py::test_core" in out
    assert "guard keyword-guard has no failing-config test" in out
    assert "guard config-keys-accounted has no failing-config test" in out
    assert "guard checked-guard" not in out and "test_swap" not in out


def test_what_only_looks_like_a_test_does_not_count(tool, tree):
    looks_like = {
        # the override's own implementation, not a test
        "overrides.py": OVERRIDES.replace("test_overrides.py::test_swap", "../overrides.py::replace"),
        # a test function nested in a helper, in a file pytest does not collect
        "tests/helpers.py": "def helper():\n    def test_core():\n        pass\n",
        # a guard named only in a comment
        "tests/test_guards.py": ('# "keyword-guard" is still to do\n'
                                 'CASES = {"checked-guard": 1, "config-keys-accounted": 3}\n'),
    }
    looks_like["overrides.py"] = looks_like["overrides.py"].replace("/test_overrides.py::test_core",
                                                                    "/helpers.py::test_core")
    code, out = problems(tool, package(tree, **looks_like))
    assert code == 1
    assert "names parity test compiler/soliton/models/fam/tests/../overrides.py::replace" in out
    assert "names parity test compiler/soliton/models/fam/tests/helpers.py::test_core" in out
    assert "guard keyword-guard has no failing-config test" in out


def test_a_method_is_not_a_top_level_test(tool, tree):
    code, out = problems(tool, package(tree, **{"tests/test_overrides.py": "class TestAll:\n    def test_swap(self):\n"
                                                "        pass\n\n\ndef test_core():\n    pass\n"}))
    assert code == 1 and "test_overrides.py::test_swap, which is no top-level test function" in out


def test_every_module_of_the_package_is_read(tool, tree):
    root = package(tree, **{"spec.py": 'X = Override("extra", "why", module, "g", replace, "nowhere.py::test_x")\n'
                                       'G = Guard(guard_name, check)\n'})
    code, out = problems(tool, root)
    assert code == 1
    assert "spec.py:1: Override names parity test nowhere.py::test_x" in out
    assert "spec.py:2: Guard without a literal name" in out


def test_a_parity_test_named_by_a_constant_is_read(tool, tree):
    named = 'REF = "compiler/soliton/models/fam/tests/test_overrides.py::test_swap"\n' + OVERRIDES.replace(
        'f"{TESTS}/test_overrides.py::test_swap"', "REF")
    code, out = problems(tool, package(tree, **{"overrides.py": named}))
    assert code == 0, out
    unreadable = OVERRIDES.replace('f"{TESTS}/test_overrides.py::test_swap"', "make_ref()")
    code, out = problems(tool, package(tree, **{"overrides.py": unreadable}))
    assert code == 1 and "an expression this check cannot read" in out


def test_a_declaration_without_a_parity_test_and_missing_files(tool, tree):
    root = package(tree, **{"overrides.py": 'OVERRIDES = [Override("swap", "why", module, "f", replace)]\n'})
    (root / PACKAGE / "host.py").unlink()
    code, out = problems(tool, root)
    assert code == 1
    assert "Override declares no parity test" in out and "no host.py" in out
