"""Energy per token from `powermetrics`, which needs root (kb/measurement/energy-thermals-memory.md).

An energy run is a run of its own: `powermetrics` samples the CPU, GPU and Neural Engine power every `interval_ms`
from `idle_s` before the engine process starts until it ends. The samples wholly inside that idle lead give each
component's idle power; a trial's energy is each component's power above idle, integrated over the trial's decode
window (its first token to its last), and its energy per token that sum over the window's tokens (generated - 1,
the tokens decode throughput counts). Runs with `powermetrics` attached never score the speed metrics.

`powermetrics -f plist` writes one property list per sample, separated by NUL bytes. Each sample's interval is
`elapsed_ns` long, and the samples follow one another from the capture's start, which is placed at the latest of
the launch time and every sample's `timestamp` less the time elapsed to its end. Each component's power is the
sample's `processor` `<component>_power` (mW), or its `<component>_energy` (mJ over the interval); the GPU's may sit
under `gpu` instead. These keys and the timestamp's meaning are [H] until a capture as root confirms them.

Root: this process when it runs as root, else `sudo -n` when the sudoers policy lets this user run
/usr/bin/powermetrics without a password; $SOLITON_POWERMETRICS names a stand-in executable (tests).
"""
import dataclasses
import datetime
import os
import pathlib
import plistlib
import signal
import subprocess
import time
import xml.parsers.expat

POWERMETRICS = "/usr/bin/powermetrics"
SUDO = "/usr/bin/sudo"
SAMPLERS = "cpu_power,gpu_power,ane_power"
COMPONENTS = ("cpu", "gpu", "ane")


class EnergyError(RuntimeError):
    """A capture that could not be made or read."""


class CaptureStuck(RuntimeError):
    """A powermetrics capture that could not be stopped."""


def command_prefix():
    """How this process runs powermetrics as root (an argv prefix), or None when it cannot without a password."""
    configured = os.environ.get("SOLITON_POWERMETRICS")
    if configured:
        return [str(pathlib.Path(configured).absolute())]
    if os.geteuid() == 0:
        return [POWERMETRICS]
    try:
        probe = subprocess.run([SUDO, "-n", "-l", POWERMETRICS], capture_output=True, close_fds=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [SUDO, "-n", POWERMETRICS] if probe.returncode == 0 else None


UNAVAILABLE = ("energy not measured: powermetrics needs root; run as root, or let this user run "
               f"`sudo -n {POWERMETRICS}` without a password")


class Capture:
    """One powermetrics capture to `path`, started before an engine process and stopped after it."""

    def __init__(self, prefix, path, interval_ms=200, log_path=None, stop_timeout_s=10):
        self.prefix, self.path, self.interval_ms = list(prefix), pathlib.Path(path), interval_ms
        self.log_path = pathlib.Path(log_path) if log_path else self.path.with_suffix(".log")
        self.stop_timeout_s = stop_timeout_s
        self.proc = None
        self.launch_wall_ns = None
        self.stuck = False  # powermetrics outlived SIGINT, SIGTERM and SIGKILL

    def start(self):
        argv = self.prefix + ["--samplers", SAMPLERS, "-i", str(self.interval_ms), "-f", "plist", "-o", str(self.path)]
        self.launch_wall_ns = time.time_ns()
        self.log = open(self.log_path, "w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         close_fds=False)
        except OSError as exc:
            self.log.close()
            raise EnergyError(f"powermetrics did not start: {exc}") from None
        return self

    def stop(self, settle_s=None):
        """Let the last interval end, then stop powermetrics with SIGINT (sudo relays it), as its man page stops it,
        else SIGTERM, else SIGKILL. It never raises, so it cannot hide why a run ended; `stuck` says it failed."""
        if self.proc is None:
            return
        proc = self.proc
        try:
            time.sleep(2 * self.interval_ms / 1000 if settle_s is None else settle_s)
            for send in (lambda: proc.send_signal(signal.SIGINT), proc.terminate, proc.kill):
                if proc.poll() is not None:
                    break
                try:
                    send()
                    proc.wait(timeout=self.stop_timeout_s)
                except (subprocess.TimeoutExpired, OSError):
                    continue
            # under sudo, SIGKILL ends sudo but not the root powermetrics it started
            self.stuck = proc.poll() is None or (self.prefix[0] == SUDO and capture_running(self.path))
        finally:
            self.log.close()
            self.proc = None


ERE_SPECIALS = set(".^$|?*+()[]{}\\")


def capture_running(path):
    """Whether a process writing this capture (its argv holds `-o <path>`) still runs (`pgrep -f`, the path escaped
    for its extended regex, spawned without forking); another powermetrics on the machine does not count. When pgrep
    cannot tell (an error, a timeout), it is taken to be running."""
    pattern = "-o " + "".join("\\" + c if c in ERE_SPECIALS else c for c in str(path))
    try:
        found = subprocess.run(["/usr/bin/pgrep", "-f", "--", pattern], capture_output=True, close_fds=False,
                               timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return found.returncode != 1  # 0: found; 1: none; anything else: pgrep failed


@dataclasses.dataclass(frozen=True)
class PowerSample:
    start_ns: int     # wall clock, ns since 1970
    end_ns: int
    power_mw: dict    # component -> mean power over the interval (mW)


def component_power(sample, component, elapsed_s):
    """A component's mean power (mW) over one sample, or None if the sample does not report it."""
    for group in (sample.get("processor") or {}, sample.get(component) or {}):
        if f"{component}_power" in group:
            return float(group[f"{component}_power"])
        if f"{component}_energy" in group and elapsed_s > 0:
            return float(group[f"{component}_energy"]) / elapsed_s
    return None


def timestamp_ns(value):
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=datetime.UTC)
        return int(value.timestamp() * 1e9)
    return None


def read_samples(path, launch_wall_ns):
    """The samples of one capture file, each on the wall clock."""
    try:
        chunks = [c for c in pathlib.Path(path).read_bytes().split(b"\x00") if c.strip()]
    except OSError as exc:
        raise EnergyError(f"no powermetrics output: {exc}") from None
    raw = []
    for chunk in chunks:
        try:
            raw.append(plistlib.loads(chunk.strip()))
        except (plistlib.InvalidFileException, ValueError, TypeError, xml.parsers.expat.ExpatError):
            continue  # an interval cut short by the stop
    raw = [s for s in raw if isinstance(s, dict) and isinstance(s.get("elapsed_ns"), int) and s["elapsed_ns"] > 0]
    if not raw:
        raise EnergyError(f"{path}: no powermetrics samples")
    ends, total = [], 0
    for sample in raw:
        total += sample["elapsed_ns"]
        ends.append(total)
    anchor = launch_wall_ns
    for sample, end in zip(raw, ends, strict=True):
        stamp = timestamp_ns(sample.get("timestamp"))
        if stamp is not None:
            anchor = max(anchor, stamp - end)
    out = []
    for sample, end in zip(raw, ends, strict=True):
        elapsed_s = sample["elapsed_ns"] / 1e9
        power = {c: component_power(sample, c, elapsed_s) for c in COMPONENTS}
        if all(p is None for p in power.values()):
            raise EnergyError(f"{path}: a sample reports no CPU, GPU or ANE power")
        out.append(PowerSample(anchor + end - sample["elapsed_ns"], anchor + end,
                               {c: p or 0.0 for c, p in power.items()}))
    return out


def idle_power(samples, until_ns, after_ns):
    """Each component's mean power over the samples wholly between `after_ns` and `until_ns` (the idle lead)."""
    idle = [s for s in samples if s.start_ns >= after_ns and s.end_ns <= until_ns]
    if not idle:
        raise EnergyError("no powermetrics sample lies wholly in the idle lead; lengthen it")
    weight = sum(s.end_ns - s.start_ns for s in idle)
    return {c: sum(s.power_mw[c] * (s.end_ns - s.start_ns) for s in idle) / weight for c in COMPONENTS}, len(idle)


def window_energy(samples, start_ns, end_ns, idle_mw):
    """Each component's energy above idle (mJ) over [start_ns, end_ns], and the samples it overlapped."""
    energy, used = dict.fromkeys(COMPONENTS, 0.0), 0
    for s in samples:
        overlap = min(s.end_ns, end_ns) - max(s.start_ns, start_ns)
        if overlap > 0:
            used += 1
            for c in COMPONENTS:
                energy[c] += (s.power_mw[c] - idle_mw[c]) * overlap / 1e9
    covered = sum(max(0, min(s.end_ns, end_ns) - max(s.start_ns, start_ns)) for s in samples)
    if covered < 0.95 * (end_ns - start_ns):
        raise EnergyError(f"the capture covers {covered / max(end_ns - start_ns, 1):.0%} of a decode window")
    return energy, used


def trial_energy(samples, idle_mw, wall_start_ns, token_times_ns):
    """The `energy` field of one trial's sample record, or None for a trial of one token (no decode window)."""
    if len(token_times_ns) < 2 or token_times_ns[-1] <= token_times_ns[0]:
        return None
    start, end = wall_start_ns + token_times_ns[0], wall_start_ns + token_times_ns[-1]
    energy, used = window_energy(samples, start, end, idle_mw)
    tokens = len(token_times_ns) - 1
    return {"window_ns": end - start, "tokens": tokens, "cpu_mj": energy["cpu"], "gpu_mj": energy["gpu"],
            "ane_mj": energy["ane"], "idle_cpu_mw": idle_mw["cpu"], "idle_gpu_mw": idle_mw["gpu"],
            "idle_ane_mw": idle_mw["ane"], "per_token_mj": sum(energy.values()) / tokens, "power_samples": used}
