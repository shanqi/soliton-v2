"""conftest.py at the root: the tests that need a Neural Engine, or a GPU whose matmul TF32 changes, are skipped
with that reason on a machine without one, and run everywhere else."""
import ast
import subprocess
import sys

import pytest

INNER = {
    "tests/compiler/test_lower_stage.py": '''
import pytest


@pytest.mark.parametrize("family", ["a", "b"])
def test_every_function_of_a_wider_bundle_is_planned_on_the_neural_engine(family):
    pass


def test_another_of_the_file():
    pass
''',
    "tests/harness/test_placement.py": '''
def test_a_named_function_gets_its_own_plan():
    pass


def test_the_planned_level_end_to_end():
    pass
''',
    "tests/harness/test_eval_refs.py": '''
import pytest


@pytest.mark.parametrize("setting, full_fp32", [("0", True), ("1", False)])
def test_the_matmul_check_sees_tf32(setting, full_fp32):
    pass
''',
}


def names(repo, constant):
    """The value of a tuple of test ids in the root conftest.py."""
    tree = ast.parse((repo / "conftest.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and node.targets[0].id == constant)


def run(repo, tmp_path, no_neural_engine, virtual_machine):
    """pytest's verbose lines for the inner tests under the root conftest.py, on a machine of the given kind."""
    says = (f"\n\ndef no_neural_engine():\n    return {no_neural_engine}\n"
            f"\n\ndef virtual_machine():\n    return {virtual_machine}\n")
    (tmp_path / "conftest.py").write_text((repo / "conftest.py").read_text(encoding="utf-8") + says,
                                          encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
    for path, text in INNER.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", "-v", "--rootdir",
                           tmp_path, "tests"], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = proc.stdout.splitlines()
    return ({line.split(" SKIPPED")[0] for line in lines if " SKIPPED" in line and "::" in line},
            {line.split(" PASSED")[0] for line in lines if " PASSED" in line}, proc.stdout)


def test_without_a_neural_engine_the_tests_of_its_plan_are_skipped_with_the_reason(repo, tmp_path):
    skipped, passed, out = run(repo, tmp_path, no_neural_engine=True, virtual_machine=False)
    assert {test.split("[")[0] for test in skipped} == set(names(repo, "NEED_A_NEURAL_ENGINE")), out
    assert len(skipped) == 4                                           # every variant of the parametrized one
    assert len(passed) == 3 and "needs a Neural Engine for Core ML to plan on; the bench driver finds none" in out, out


def test_on_a_virtual_machine_the_tf32_variant_is_skipped_with_the_reason(repo, tmp_path):
    skipped, passed, out = run(repo, tmp_path, no_neural_engine=False, virtual_machine=True)
    assert skipped == set(names(repo, "NEED_TF32")), out
    assert len(passed) == 6 and "needs a GPU whose matmul TF32 changes; this is a virtual machine" in out, out


def test_on_a_machine_that_has_both_nothing_is_skipped(repo, tmp_path):
    skipped, passed, out = run(repo, tmp_path, no_neural_engine=False, virtual_machine=False)
    assert skipped == set() and len(passed) == 7, out


@pytest.mark.parametrize("constant", ["NEED_A_NEURAL_ENGINE", "NEED_TF32"])
def test_the_tests_skipped_by_name_exist(repo, constant):
    """The rules name tests by id; a renamed test would run again, and fail, on a machine without the hardware."""
    found = names(repo, constant)
    assert found
    for nodeid in found:
        path, name = nodeid.split("[")[0].split("::")
        assert f"\ndef {name}(" in (repo / path).read_text(encoding="utf-8"), nodeid
    variants = [nodeid.split("[")[1].rstrip("]") for nodeid in found if "[" in nodeid]
    assert variants == (["1-False"] if constant == "NEED_TF32" else [])
    if variants:        # the id pytest gives the variant: the parameters as the test's file writes them
        text = (repo / "tests/harness/test_eval_refs.py").read_text(encoding="utf-8")
        assert '@pytest.mark.parametrize("setting, full_fp32", [("0", True), ("1", False)])\ndef test_the_matmul' \
            in text
