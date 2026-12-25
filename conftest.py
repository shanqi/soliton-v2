"""Rules for every test run in this working tree: `tests/` and the model packages' tests.

A bundle runs on the macOS its writer names or later (`soliton.bundle.MIN_OS`); the bundle readers refuse it on an
older one. An older macOS can still build, check and convert, so on such a machine the tests that need a bundle to
run are skipped, each with the reason, instead of failing:

- a test that fails after a reader's refusal ("the bundle needs macOS …; this is …") is reported as skipped. Only
  that refusal counts, for exactly the writer's minimum and this macOS, in the failure itself, in what a failed
  child process printed, or in what the failing phase printed (a command's `error:` line). A test that fails
  without it still fails, and on a macOS that runs bundles nothing here changes any result;
- the tests in CRASH_BELOW_MIN_OS are skipped before they run. They hand a package of the back end straight to
  Core ML, with no bundle and so no refusal between, and on an older macOS Core ML ends the whole process in them.
"""
import platform
import re

import pytest

# Every variant of one test. Core ML's CPU slice kernel ends the process with a segmentation fault in it on macOS
# 26.7.3: each time in its exact, lut4-g32 and int8-pc variants, and once in ten runs in its fp16 variant (the
# file's other tests pass there). Not established: that macOS 27.0.1 is where it starts to pass; it runs, unskipped,
# on every macOS from the writer's minimum.
CRASH_BELOW_MIN_OS = ("tests/passes/test_p11_package.py::test_a_segment_instance_packages_decode_and_prefill_together",)


def _version(text):
    return tuple(int(n) for n in re.findall(r"\d+", text or ""))


def os_gate():
    """(needed, running) when this macOS is older than the one a bundle needs, else None."""
    try:
        from soliton.bundle import MIN_OS
    except ImportError:                       # no compiler installed: nothing here writes a bundle
        return None
    needed, running = MIN_OS.get("macOS"), platform.mac_ver()[0]
    return (needed, running) if needed and running and _version(running) < _version(needed) else None


def refusal(gate):
    """What a bundle reader says of the writer's minimum on this macOS (soliton_runtime.bundle.refusals and the
    Swift runtime's Bundle.refusals)."""
    return f"the bundle needs macOS {gate[0]}; this is {gate[1]}"


def pytest_report_header(config):
    gate = os_gate()
    if gate:
        return (f"soliton: this is macOS {gate[1]} and a bundle needs {gate[0]}: the tests that need a bundle to run "
                "are skipped")


def pytest_collection_modifyitems(config, items):
    crashing = [item for item in items if item.nodeid.split("[")[0] in CRASH_BELOW_MIN_OS]
    gate = os_gate() if crashing else None
    if gate:
        for item in crashing:
            item.add_marker(pytest.mark.skip(
                reason=f"runs a back-end package on Core ML, which crashes the interpreter here: needs macOS "
                       f"{gate[0]} (the bundle writer's MIN_OS); this is {gate[1]}"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if not report.failed or report.when == "teardown" or call.excinfo is None:
        return
    gate = os_gate()
    if not gate:
        return
    error = call.excinfo.value
    printed = [text for name, text in report.sections if name.startswith("Captured") and name.endswith(report.when)]
    child = [text for text in (getattr(error, "stdout", None), getattr(error, "stderr", None))  # CalledProcessError
             if isinstance(text, str)]
    if any(refusal(gate) in text for text in [str(error), *child, *printed]):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), (item.location[1] or 0) + 1,
                           f"Skipped: needs macOS {gate[0]} to run a bundle (the bundle writer's MIN_OS); this is "
                           f"{gate[1]}")
