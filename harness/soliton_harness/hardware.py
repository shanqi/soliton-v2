"""The machine fingerprint carried by hello records and device profiles, and processes' peak memory.

Most fields come from standard macOS commands. Thermal state, Low Power Mode and the Neural Engine core
count come from the bench driver (`soliton-bench-driver env`), which reads them from Foundation and Core ML.
"""
import json
import os
import pathlib
import subprocess
import tempfile


class HardwareError(RuntimeError):
    """A fingerprint field that could not be read."""


def command(*argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HardwareError(f"`{' '.join(argv)}` failed: {exc}") from None


def sysctl(name):
    return command("sysctl", "-n", name)


def driver_path(builds=None):
    """$SOLITON_DRIVER, else the most recently built of the release and debug builds of harness/driver (release on a
    tie), so that a stale build never shadows the current sources."""
    configured = os.environ.get("SOLITON_DRIVER")
    if configured:
        return pathlib.Path(configured)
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


def driver_environment():
    """Thermal state, Low Power Mode and Neural Engine core count, as the bench driver reports them."""
    return json.loads(command(str(driver_path()), "env"))


def cpu_cores():
    levels = int(sysctl("hw.nperflevels"))
    return {"performance": int(sysctl("hw.perflevel0.physicalcpu")),
            "efficiency": int(sysctl("hw.perflevel1.physicalcpu")) if levels > 1 else 0}


def gpu_cores():
    """GPU core count from system_profiler; no Metal property reports it."""
    try:
        displays = json.loads(command("system_profiler", "-json", "SPDisplaysDataType"))
    except (HardwareError, json.JSONDecodeError):
        return None
    for gpu in displays.get("SPDisplaysDataType", []):
        cores = str(gpu.get("sppci_cores", ""))
        if cores.isdigit():
            return int(cores)
    return None


def xcode_version():
    try:
        lines = command("xcodebuild", "-version").splitlines()
    except HardwareError:
        return None
    version = lines[0].removeprefix("Xcode ").strip()
    build = lines[1].removeprefix("Build version ").strip() if len(lines) > 1 else ""
    return f"{version} ({build})" if build else version


def power_source():
    return "battery" if "Battery Power" in command("pmset", "-g", "ps").splitlines()[0] else "ac"


def fingerprint():
    """The `fingerprint` object of a hello record, for this machine now."""
    env = driver_environment()
    return {"chip": sysctl("machdep.cpu.brand_string"), "machine_model": sysctl("hw.model"),
            "cpu_cores": cpu_cores(), "memory_bytes": int(sysctl("hw.memsize")), "ne_cores": env.get("ne_cores"),
            "gpu_cores": gpu_cores(), "os_version": command("sw_vers", "-productVersion"),
            "os_build": command("sw_vers", "-buildVersion"), "xcode": xcode_version(), "power_source": power_source(),
            "low_power_mode": env["low_power_mode"], "thermal_state": env["thermal_state"]}
