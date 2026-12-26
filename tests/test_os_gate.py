"""conftest.py at the root: on a macOS older than the bundle writer's minimum, the tests that need a bundle to run
are skipped with that reason, and every other failure stays a failure. The test that Core ML crashes in is skipped
there before it runs, and on a virtual machine whatever its macOS."""
import re
import subprocess
import sys

import pytest

bundle = pytest.importorskip("soliton.bundle", reason="needs the compiler, whose bundle writer names the minimum")
NEEDED = bundle.MIN_OS["macOS"]
OLDER = "26.7.3"
INNER = '''
import subprocess
import sys

import pytest

REFUSAL = "/tmp/tiny.soliton: the bundle needs macOS {needed}; this is {running}"


@pytest.fixture
def opened():
    raise RuntimeError(REFUSAL)


def test_refused_in_the_test():
    raise RuntimeError(REFUSAL)


def test_refused_in_a_fixture(opened):
    pass


def test_refused_where_another_refusal_was_expected():
    with pytest.raises(ValueError, match="needs a baseline"):
        raise ValueError(REFUSAL)


def test_refused_by_a_command_that_prints_its_error():
    print("error: " + REFUSAL)
    assert 2 == 0


def test_refused_by_a_child_process_whose_output_the_test_shows():
    proc = subprocess.run([sys.executable, "-c", f"print({{REFUSAL!r}}); raise SystemExit(2)"], capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout


def test_refused_in_a_child_process_that_had_to_succeed():
    subprocess.run([sys.executable, "-c", f"raise RuntimeError({{REFUSAL!r}})"], capture_output=True, text=True,
                   check=True)


def test_passes():
    print(REFUSAL)


def test_fails_for_another_reason():
    assert 1 == 2


def test_fails_on_another_bundles_minimum():
    raise RuntimeError("/tmp/tiny.soliton: the bundle needs macOS 99.0; this is {running}")


def test_fails_after_a_refusal_printed_while_setting_up(printed):
    assert 1 == 2


@pytest.fixture
def printed():
    print("error: " + REFUSAL)


@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_a_segment_instance_packages_decode_and_prefill_together(mode):
    if mode == "exact":
        import os
        os._exit(70)    # the process ends there, as it does when Core ML crashes
'''
CRASHING = "tests/passes/test_p11_package.py"


def run(repo, tmp_path, running, virtual_machine=False):
    """The outcomes of the inner tests under the root conftest.py, on a macOS that says it is `running`, on a
    machine that is virtual or not whatever the one the tests run on is."""
    root = tmp_path / running
    (root / "tests" / "passes").mkdir(parents=True)
    says = f'import platform\nplatform.mac_ver = lambda: ("{running}", ("", "", ""), "arm64")\n'
    machine = f"\n\ndef virtual_machine():\n    return {virtual_machine}\n"
    (root / "conftest.py").write_text(says + (repo / "conftest.py").read_text(encoding="utf-8") + machine,
                                      encoding="utf-8")
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
    (root / CRASHING).write_text(INNER.format(running=running, needed=NEEDED), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rA", "--rootdir", root,
                           CRASHING], cwd=root, capture_output=True, text=True)
    outcomes = {}
    for line in proc.stdout.splitlines():
        if found := re.match(r"(PASSED|FAILED|ERROR) \S+::(\S+)", line):
            outcomes[found[2]] = found[1].lower()
    skipped = [line for line in proc.stdout.splitlines() if line.startswith("SKIPPED")]
    return proc, outcomes, skipped


def test_on_an_older_macos_the_tests_a_bundles_os_check_stops_are_skipped_with_the_reason(repo, tmp_path):
    proc, outcomes, skipped = run(repo, tmp_path, OLDER)
    assert proc.returncode == 1, proc.stdout + proc.stderr           # the real failures still fail the run
    assert outcomes == {"test_passes": "passed", "test_fails_for_another_reason": "failed",
                        "test_fails_on_another_bundles_minimum": "failed",
                        "test_fails_after_a_refusal_printed_while_setting_up": "failed"}, proc.stdout
    assert "8 skipped" in proc.stdout.splitlines()[-1], proc.stdout
    reason = f"needs macOS {NEEDED} to run a bundle (the bundle writer's MIN_OS); this is {OLDER}"
    crashes = [line for line in skipped if "crashes the interpreter here" in line and f"needs macOS {NEEDED}" in line]
    assert [line.split()[1] for line in crashes] == ["[2]"], skipped          # both variants, before they ran
    assert skipped and all(reason in line for line in skipped if line not in crashes), skipped
    assert f"this is macOS {OLDER} and a bundle needs {NEEDED}" in proc.stdout


@pytest.mark.parametrize("running", [NEEDED, "99.0"])
def test_on_a_macos_that_runs_bundles_nothing_is_skipped(repo, tmp_path, running):
    """The same refusals fail there (six of them, then a pass and the three other failures), and the test that an
    older macOS skips before it runs is run: it ends the inner process, as it is written to."""
    proc, outcomes, skipped = run(repo, tmp_path, running)
    assert skipped == [] and "a bundle needs" not in proc.stdout, proc.stdout
    assert "test_p11_package.py FEFFFF.FFF" in proc.stdout and proc.returncode == 70, (proc.returncode, proc.stdout)


@pytest.mark.parametrize("running", [NEEDED, "99.0"])
def test_on_a_virtual_machine_the_test_core_ml_crashes_in_is_skipped_on_a_macos_that_runs_bundles(repo, tmp_path,
                                                                                                 running):
    """Only that test: the refusals fail there as on any machine, and the inner process ends as pytest ends it."""
    proc, outcomes, skipped = run(repo, tmp_path, running, virtual_machine=True)
    assert proc.returncode == 1 and "a bundle needs" not in proc.stdout, (proc.returncode, proc.stdout)
    assert len(skipped) == 1 and skipped[0].split()[1] == "[2]", skipped                   # both variants
    assert ("crashes the interpreter here: this is a virtual machine, where it crashes at the bundle writer's "
            "MIN_OS too") in skipped[0], skipped
    assert outcomes.pop("test_passes") == "passed", outcomes
    assert len(outcomes) == 9 and set(outcomes.values()) == {"failed", "error"}, outcomes   # none of them skipped


def test_on_an_older_macos_a_virtual_machine_gives_the_macos_as_the_reason(repo, tmp_path):
    proc, outcomes, skipped = run(repo, tmp_path, OLDER, virtual_machine=True)
    crashes = [line for line in skipped if "crashes the interpreter here" in line]
    assert len(crashes) == 1 and f"needs macOS {NEEDED}" in crashes[0] and "virtual machine" not in crashes[0], skipped


def test_the_tests_skipped_before_they_run_exist(repo):
    """CRASH_ON_CORE_ML names tests by id; a renamed test would run again, and crash, where the rule skips it."""
    name = "test_a_segment_instance_packages_decode_and_prefill_together"
    assert f'("{CRASHING}::{name}",)' in (repo / "conftest.py").read_text(encoding="utf-8")
    assert f"\ndef {name}(" in (repo / CRASHING).read_text(encoding="utf-8")
