"""The machine fingerprint carried by hello records and device profiles, processes' peak memory, and the machine's
memory readings for `soliton bench`'s guard.

Most fields come from standard macOS commands. Thermal state, Low Power Mode and the Neural Engine core
count come from the bench driver (`soliton-bench-driver env`), which reads them from Foundation and Core ML.
Every tool is spawned by its absolute path with `close_fds=False`, so that Python spawns it with posix_spawn
rather than forking this process: a fork leaves every writable page copy-on-write, and a timed process must
never fork (kb/measurement/benchmark-protocol.md, item 8).
"""
import contextlib
import json
import os
import pathlib
import re
import subprocess
import tempfile

TOOLS = {"sysctl": "/usr/sbin/sysctl", "footprint": "/usr/bin/footprint",
         "system_profiler": "/usr/sbin/system_profiler", "xcodebuild": "/usr/bin/xcodebuild", "pmset": "/usr/bin/pmset",
         "sw_vers": "/usr/bin/sw_vers", "vm_stat": "/usr/bin/vm_stat"}


class HardwareError(RuntimeError):
    """A fingerprint field that could not be read."""


def command(*argv, timeout_s=None):
    """A tool's standard output; a tool named without a path is one of TOOLS, by its absolute path. A tool that runs
    longer than `timeout_s` (by default, no limit) is stopped and fails."""
    argv = [TOOLS.get(argv[0], argv[0]), *argv[1:]]
    if not os.path.isabs(argv[0]):
        raise HardwareError(f"`{argv[0]}` must be given by an absolute path")
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                                close_fds=False)
    except OSError as exc:
        raise HardwareError(f"`{' '.join(argv)}` failed: {exc}") from None
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):  # a tool that outlives SIGKILL is given up
            proc.communicate(timeout=5)
        raise HardwareError(f"`{' '.join(argv)}` ran longer than {timeout_s} s") from None
    except BaseException as exc:  # an interrupt or an I/O error while waiting: the tool does not outlive the call
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        if isinstance(exc, OSError):
            raise HardwareError(f"`{' '.join(argv)}` failed: {exc}") from None
        raise
    if proc.returncode != 0:
        raise HardwareError(f"`{' '.join(argv)}` failed with status {proc.returncode}: {err.strip()[-300:]}")
    return out.strip()


def sysctl(name, timeout_s=None):
    return command("sysctl", "-n", name, timeout_s=timeout_s)


def driver_path(builds=None):
    """$SOLITON_DRIVER, else the most recently built of the release and debug builds of harness/driver (release on a
    tie), so that a stale build never shadows the current sources."""
    configured = os.environ.get("SOLITON_DRIVER")
    if configured:
        return pathlib.Path(configured).absolute()
    builds = builds or pathlib.Path(__file__).resolve().parents[1] / "driver" / ".build"
    found = [b for b in (builds / c / "soliton-bench-driver" for c in ("release", "debug")) if b.exists()]
    if not found:
        raise HardwareError("the bench driver is not built; run `make build`")
    return max(found, key=lambda b: b.stat().st_mtime)  # max keeps the first (release) of equal times


def peak_footprint(pid):
    """The peak `phys_footprint` of a process in bytes, from `footprint`; it counts the GPU buffers it owns."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "footprint.json"
        command("footprint", "-p", str(pid), "-f", "bytes", "-j", str(path))
        try:
            return json.loads(path.read_text(encoding="utf-8"))["processes"][0]["auxiliary"]["phys_footprint_peak"]
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise HardwareError(f"`footprint` gave no peak footprint for process {pid}: {exc}") from None


def driver_environment(driver=None, timeout_s=None):
    """Thermal state, Low Power Mode, the Neural Engine core count and the driver's build configuration, as the bench
    driver (`driver`, else driver_path()) reports them."""
    return json.loads(command(str(driver or driver_path()), "env", timeout_s=timeout_s))


def wired_bytes(timeout_s=None):
    """Host-wide wired memory (`vm_stat`), which holds the Neural Engine's copies of the weights."""
    out = command("vm_stat", timeout_s=timeout_s)
    try:
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        return int(re.search(r"Pages wired down:\s+(\d+)", out).group(1)) * page
    except AttributeError:
        raise HardwareError("`vm_stat` gave no wired page count") from None


def memory_pressure(timeout_s=None):
    """The kernel's memory pressure level: 1 normal, 2 warning, 4 critical."""
    return int(sysctl("kern.memorystatus_vm_pressure_level", timeout_s))


def swap_used_bytes(timeout_s=None):
    match = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage", timeout_s))
    if match is None:
        raise HardwareError("`sysctl vm.swapusage` gave no used size")
    return int(float(match.group(1)) * 2**20)


def cpu_cores(timeout_s=None):
    levels = int(sysctl("hw.nperflevels", timeout_s))
    return {"performance": int(sysctl("hw.perflevel0.physicalcpu", timeout_s)),
            "efficiency": int(sysctl("hw.perflevel1.physicalcpu", timeout_s)) if levels > 1 else 0}


def gpu_cores(timeout_s=None):
    """GPU core count from system_profiler; no Metal property reports it."""
    try:
        displays = json.loads(command("system_profiler", "-json", "SPDisplaysDataType", timeout_s=timeout_s))
    except (HardwareError, json.JSONDecodeError):
        return None
    for gpu in displays.get("SPDisplaysDataType", []):
        cores = str(gpu.get("sppci_cores", ""))
        if cores.isdigit():
            return int(cores)
    return None


def xcode_version(timeout_s=None):
    try:
        lines = command("xcodebuild", "-version", timeout_s=timeout_s).splitlines()
    except HardwareError:
        return None
    version = lines[0].removeprefix("Xcode ").strip()
    build = lines[1].removeprefix("Build version ").strip() if len(lines) > 1 else ""
    return f"{version} ({build})" if build else version


def power_source(timeout_s=None):
    return "battery" if "Battery Power" in command("pmset", "-g", "ps", timeout_s=timeout_s).splitlines()[0] else "ac"


def fingerprint(driver=None, timeout_s=None):
    """The `fingerprint` object of a hello record, for this machine now (the machine state from `driver`, else
    driver_path()), each tool stopped after `timeout_s` (by default, no limit)."""
    t = timeout_s
    env = driver_environment(driver, t)
    return {"chip": sysctl("machdep.cpu.brand_string", t), "machine_model": sysctl("hw.model", t),
            "cpu_cores": cpu_cores(t), "memory_bytes": int(sysctl("hw.memsize", t)), "ne_cores": env.get("ne_cores"),
            "gpu_cores": gpu_cores(t), "os_version": command("sw_vers", "-productVersion", timeout_s=t),
            "os_build": command("sw_vers", "-buildVersion", timeout_s=t), "xcode": xcode_version(t),
            "power_source": power_source(t), "low_power_mode": env["low_power_mode"],
            "thermal_state": env["thermal_state"]}
