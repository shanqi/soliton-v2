"""Rules for every test run in this working tree: `tests/` and the model packages' tests.

A bundle runs on the macOS its writer names or later (`soliton.bundle.MIN_OS`); the bundle readers refuse it on an
older one. An older macOS can still build, check and convert, so on such a machine the tests that need a bundle to
run are skipped, each with the reason, instead of failing:

- a test that fails after a reader's refusal ("the bundle needs macOS …; this is …") is reported as skipped. Only
  that refusal counts, for exactly the writer's minimum and this macOS, in the failure itself, in what a failed
  child process printed, or in what the failing phase printed (a command's `error:` line). A test that fails
  without it still fails, and on a macOS that runs bundles nothing here changes any result;
- the tests in CRASH_ON_CORE_ML are skipped before they run. They hand a package of the back end straight to
  Core ML, with no bundle and so no refusal between, and on an older macOS Core ML ends the whole process in them.
  They are skipped on a virtual machine too, whatever its macOS: Core ML ends the process there as well.

Two more rules skip tests that need hardware a virtual machine, such as CI's runner, does not have. On a machine
that has it nothing here changes any result:

- the tests in NEED_A_NEURAL_ENGINE are skipped where the bench driver finds no Neural Engine;
- the tests in NEED_TF32 are skipped on a virtual machine.
"""
import platform
import re
import subprocess

import pytest

# Every variant of one test. Core ML's CPU slice kernel ends the process with a segmentation fault in it on macOS
# 26.7.3: each time in its exact, lut4-g32 and int8-pc variants, and once in ten runs in its fp16 variant (the
# file's other tests pass there). It ends the process on GitHub's macOS 27.0.1 runner as well, a virtual M1, so the
# rule is not the macOS alone. Not established: which variant crashes there, whether that is the virtual machine or
# 27.0.1 itself, and that a Mac at the writer's minimum passes it; it runs, unskipped, on every such Mac that is
# not a virtual machine.
CRASH_ON_CORE_ML = ("tests/passes/test_p11_package.py::test_a_segment_instance_packages_decode_and_prefill_together",)

# Tests that assert what Core ML's compute plan puts on the Neural Engine. With no Neural Engine the plan puts
# every op on the CPU (seen on GitHub's macOS 26 runner, a virtual M1), and they fail. A name holds every variant of
# its test.
NEED_A_NEURAL_ENGINE = (
    "tests/compiler/test_lower_stage.py::test_every_function_of_a_wider_bundle_is_planned_on_the_neural_engine",
    "tests/harness/test_placement.py::test_a_named_function_gets_its_own_plan",
    "tests/harness/test_placement.py::test_the_planned_level_end_to_end",
)
# The variant that turns TF32 on and expects the GPU matmul's error to pass the reference's limit. On GitHub's
# runner the error is 6.1e-07 with TF32 on, as it is with TF32 off. Not established: whether that is the virtual
# machine's GPU or the M1 under it; the rule is keyed on the virtual machine, the one place it was seen.
NEED_TF32 = ("tests/harness/test_eval_refs.py::test_the_matmul_check_sees_tf32[1-False]",)
NO_NEURAL_ENGINE = "needs a Neural Engine for Core ML to plan on; the bench driver finds none on this machine"
CRASH_ON_A_VIRTUAL_MACHINE = ("runs a back-end package on Core ML, which crashes the interpreter here: this is a "
                              "virtual machine, where it crashes at the bundle writer's MIN_OS too")
NO_TF32 = ("needs a GPU whose matmul TF32 changes; this is a virtual machine, where the error is the same with "
           "TF32 on")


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


def no_neural_engine():
    """Whether the bench driver says this machine has no Neural Engine. False where no driver can say: the tests
    that need its plan skip themselves without one."""
    try:
        from soliton_harness import hardware
    except ImportError:
        return False
    try:
        return not hardware.driver_environment(timeout_s=60).get("ne_cores")
    except (hardware.HardwareError, ValueError):
        return False


def virtual_machine():
    """Whether macOS says it runs under a hypervisor (`kern.hv_vmm_present`)."""
    try:
        proc = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.hv_vmm_present"], capture_output=True, text=True,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.stdout.strip() == "1"


@pytest.fixture(scope="session")
def on_a_virtual_machine():
    """Whether the tests run on a virtual machine, whose cores other machines share: a test that holds two timings
    of one run to each other asks for it, and does not hold them there."""
    return virtual_machine()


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
    crashing = [item for item in items if item.nodeid.split("[")[0] in CRASH_ON_CORE_ML]
    gate = os_gate() if crashing else None
    crash = None
    if gate:
        crash = (f"runs a back-end package on Core ML, which crashes the interpreter here: needs macOS {gate[0]} "
                 f"(the bundle writer's MIN_OS); this is {gate[1]}")
    elif crashing and virtual_machine():
        crash = CRASH_ON_A_VIRTUAL_MACHINE
    if crash:
        for item in crashing:
            item.add_marker(pytest.mark.skip(reason=crash))
    for names, lacking, reason in ((NEED_A_NEURAL_ENGINE, no_neural_engine, NO_NEURAL_ENGINE),
                                   (NEED_TF32, virtual_machine, NO_TF32)):
        needing = [item for item in items if item.nodeid in names or item.nodeid.split("[")[0] in names]
        if needing and lacking():
            for item in needing:
                item.add_marker(pytest.mark.skip(reason=reason))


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
