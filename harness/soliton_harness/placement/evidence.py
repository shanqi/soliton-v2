"""Placement evidence: attribute Instruments intervals to a driver's calls, and judge a function's placement.

Attribution keys: the function's display name at the start of a Neural Engine interval's label (the Neural
Engine table is system-wide), the interval's start inside one of the driver's signposted calls, and one
interval per call. GPU intervals are attributed by process id, Core ML `CPU` segments by model name; both
count only where they overlap the calls. The verdict is a pure function of the evidence records.
"""
import bisect
from dataclasses import dataclass

# A function is Neural Engine-verified when at least this share of in-call device time is Neural Engine
# time: the initial value, to be fixed at M0 exit from fully resident real-size functions.
NE_SHARE = 0.95
EPS = 1e-9


@dataclass
class Observation:
    calls: int
    ne_intervals: int  # the function's Neural Engine prediction intervals that start inside a call
    calls_with_ne: int
    gpu_intervals: int
    cpu_segments: int
    ne_busy_ns: int
    gpu_busy_ns: int
    cpu_busy_ns: int
    wall_ns: int
    outside_calls: int  # the function's Neural Engine prediction intervals outside every call
    other_ne: int  # Neural Engine intervals of other models, compiles and loads: ignored


class Windows:
    """The driver's calls as sorted [start, end] windows on the continuous clock (ns)."""

    def __init__(self, calls):
        self.spans = sorted(calls)
        self.starts = [s for s, _ in self.spans]

    def containing(self, t):
        i = bisect.bisect_right(self.starts, t) - 1
        return i if i >= 0 and t <= self.spans[i][1] else None

    def overlap(self, start, end):
        total, i = 0, max(bisect.bisect_right(self.starts, start) - 1, 0)
        while i < len(self.spans) and self.spans[i][0] < end:
            total += max(0, min(end, self.spans[i][1]) - max(start, self.spans[i][0]))
            i += 1
        return total


def observe(calls, ane_rows, gpu_rows, coreml_rows, *, display_name, pid, to_ns):
    """Attribute exported table rows (see trace.parse_table) to `calls`, a list of (start_ns, end_ns)."""
    windows = Windows(calls)
    ne = outside = other = ne_busy = gpu = gpu_busy = cpu = cpu_busy = 0
    hit = set()
    for row in ane_rows:
        label = row["event-label"][1] or ""
        if not (label.startswith(display_name + "_") and label.endswith(" Prediction")):
            other += 1
            continue
        start = to_ns(row["start"][0])
        index = windows.containing(start)
        if index is None:
            outside += 1
            continue
        ne += 1
        hit.add(index)
        ne_busy += min(int(row["duration"][0]), windows.spans[index][1] - start)
    for row in gpu_rows:
        if (row["process"][1] or "").endswith(f"({pid})"):
            start = to_ns(row["start"][0])
            busy = windows.overlap(start, start + int(row["duration"][0]))
            gpu, gpu_busy = gpu + (busy > 0), gpu_busy + busy
    for row in coreml_rows:
        if row["event-label"][0] == "CPU" and display_name in (row["model-name"][0], row["model-name"][1]):
            start = to_ns(row["start"][0])
            busy = windows.overlap(start, start + int(row["duration"][0]))
            cpu, cpu_busy = cpu + (busy > 0), cpu_busy + busy
    wall = sum(end - start for start, end in windows.spans)
    return Observation(len(windows.spans), ne, len(hit), gpu, cpu, ne_busy, gpu_busy, cpu_busy, wall, outside, other)


def evidence_record(observation, *, engine, function, control=None, artifacts=()):
    """An L2 `evidence` record (without run_id and seq) for one traced run."""
    o = observation
    record = {"kind": "evidence", "level": "L2", "source": "instruments", "engine": engine, "function": function,
              "counts": {"calls": o.calls, "ne_intervals": o.ne_intervals, "calls_with_ne": o.calls_with_ne,
                         "gpu_intervals": o.gpu_intervals, "cpu_segments": o.cpu_segments}}
    if control:
        record["control"] = control
    device = o.ne_busy_ns + o.gpu_busy_ns + o.cpu_busy_ns
    if device:
        record["shares"] = {"neural_engine": o.ne_busy_ns / device, "gpu": o.gpu_busy_ns / device,
                            "cpu": o.cpu_busy_ns / device}
    if o.wall_ns:
        record["efficiency"] = min(1.0, o.ne_busy_ns / o.wall_ns)
    record["artifacts"] = [str(a) for a in artifacts]
    record["note"] = (f"{o.outside_calls} of the function's Neural Engine intervals fell outside the calls; "
                      f"{o.other_ne} other Neural Engine intervals (other models, compiles, loads) were ignored")
    return record


def plan_record(shares, *, function):
    """An L1 `evidence` record from the compute plan's preferred devices, weighted by estimated cost."""
    return {"kind": "evidence", "level": "L1", "source": "compute_plan", "engine": "soliton/coreml/ne",
            "function": function, "shares": shares}


def verdict(records, ne_share=NE_SHARE):
    """The placement verdict of one function from its evidence records: (verdict, reasons)."""
    def find(**want):
        return next((r for r in records if all(r.get(k) == v for k, v in want.items())), None)

    plan = find(level="L1", source="compute_plan")
    traced = next((r for r in records if r["level"] == "L2" and r["source"] == "instruments" and "control" not in r),
                  None)
    planned = (plan or {}).get("shares", {}).get("neural_engine", 0.0)
    if traced is None:
        if plan is None:
            return "unverifiable", ["no evidence was collected"]
        if planned >= 1 - EPS:
            return "ne_planned", ["the compute plan puts every op on the Neural Engine; nothing was traced"]
        return "mixed", [f"the compute plan puts {1 - planned:.1%} of the cost off the Neural Engine"]

    # The CPU-only control checks label attribution and always applies; the CPU-and-GPU control checks that the
    # trace sees the process's GPU work, which a Neural Engine claim relies on to rule GPU time out. A control proves
    # something only if it ran and was seen: the CPU-only one must have made calls and shown Core ML CPU segments in
    # them (else the traced run's "no CPU segments" may be a trace that shows none), the CPU-and-GPU one must have
    # made calls.
    cpu_only, cpu_and_gpu = find(control="cpu_only"), find(control="cpu_and_gpu")
    if cpu_only is None or cpu_and_gpu is None:
        return "unverifiable", ["a control run is missing"]
    if cpu_only["counts"]["ne_intervals"]:
        return "unverifiable", [f"the CPU-only control showed {cpu_only['counts']['ne_intervals']} Neural Engine "
                                "intervals with this function's label"]
    seen = {name: (record["counts"].get("calls", 0), record["counts"].get("cpu_segments", 0))
            for name, record in (("CPU-only", cpu_only), ("CPU-and-GPU", cpu_and_gpu))}
    for name, (control_calls, _) in seen.items():
        if not control_calls:
            return "unverifiable", [f"the {name} control made no calls, so it shows nothing"]
    if not seen["CPU-only"][1]:
        return "unverifiable", [f"the CPU-only control showed no Core ML CPU segment in its {seen['CPU-only'][0]} "
                                "calls, so the trace cannot show that a run stayed off the CPU"]

    counts, shares = traced["counts"], traced.get("shares", {})
    calls, ne, with_ne = counts["calls"], counts["ne_intervals"], counts.get("calls_with_ne", counts["ne_intervals"])
    share = shares.get("neural_engine", 0.0)
    if ne and (cpu_and_gpu["counts"]["ne_intervals"] or not cpu_and_gpu["counts"]["gpu_intervals"]):
        return "unverifiable", ["the CPU-and-GPU control did not show GPU work, and only GPU work, for the process"]
    if ne == 0:
        if planned > 0:
            return "fallback", [f"the compute plan puts {planned:.1%} of the cost on the Neural Engine, but no call "
                                "ran there"]
        if counts["gpu_intervals"] and not counts["cpu_segments"]:
            return "gpu_verified", [f"{counts['gpu_intervals']} GPU intervals during {calls} calls"]
        if counts["cpu_segments"] and not counts["gpu_intervals"]:
            return "cpu_verified", [f"{counts['cpu_segments']} Core ML CPU segments during {calls} calls"]
        return "mixed", ["no call ran on the Neural Engine"]
    problems = []
    if planned < 1 - EPS:
        problems.append(f"the compute plan puts {1 - planned:.1%} of the cost off the Neural Engine")
    if not ne == with_ne == calls:
        problems.append(f"{with_ne} of {calls} calls contained a Neural Engine interval ({ne} intervals)")
    if share < ne_share:
        problems.append(f"Neural Engine time is {share:.1%} of in-call device time, below {ne_share:.0%}")
    if counts["gpu_intervals"] or counts["cpu_segments"]:
        problems.append(f"{counts['gpu_intervals']} GPU intervals and {counts['cpu_segments']} Core ML CPU segments "
                        "ran during the calls")
    if problems:
        return "mixed", problems
    return "ne_verified", [f"{calls} calls with one Neural Engine interval each; Neural Engine share {share:.1%}; "
                           "both controls passed"]
