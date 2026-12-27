"""soliton_harness.placement: table parsing, attribution and verdicts.

The fixtures are trimmed exports of a real `soliton placement --probe` run on the reference Mac (first 40
calls; other processes' labels and names replaced). A full traced run needs Instruments and is not run here.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import pytest

from soliton_harness import records
from soliton_harness.placement import display_name, evidence, package_hash, predict_args, trace

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "placement"
NAME = "soliton-3ad06bff-model-probe-main"


def no_driver():
    """Why the bench driver cannot run here (the planned level asks it for the compute plan), or None."""
    from soliton_harness import hardware
    try:
        path = hardware.driver_path()
    except hardware.HardwareError as exc:
        return str(exc)
    return None if path.exists() else f"no bench driver at {path}"


def observed(units):
    folder = FIXTURES / units
    log = json.loads((folder / "calls.json").read_text())
    tables = {schema: trace.parse_table((folder / f"{schema}.xml").read_text()) for schema in trace.TABLES}
    numer, denom = log["timebase_numer"], log["timebase_denom"]
    calls = [(start * numer // denom, end * numer // denom) for start, end in log["calls"]]
    return evidence.observe(calls, tables["ane-hw-intervals"], tables["metal-gpu-intervals"],
                            tables["coreml-os-signpost"], display_name=log["display_name"], pid=log["pid"],
                            to_ns=trace.clock(tables["time-info"]))


def traced(control=None, engine="soliton/coreml/ne", calls=40, ne=40, with_ne=None, gpu=0, cpu=0, share=1.0):
    record = {"kind": "evidence", "level": "L2", "source": "instruments", "engine": engine, "function": NAME,
              "counts": {"calls": calls, "ne_intervals": ne, "calls_with_ne": ne if with_ne is None else with_ne,
                         "gpu_intervals": gpu, "cpu_segments": cpu},
              "shares": {"neural_engine": share, "gpu": 0.0, "cpu": 1.0 - share}}
    return {**record, "control": control} if control else record


PLAN = evidence.plan_record({"neural_engine": 1.0}, function=NAME)
CPU_ONLY = traced("cpu_only", "soliton/coreml/cpu", ne=0, cpu=40, share=0.0)
CPU_AND_GPU = traced("cpu_and_gpu", "soliton/coreml/gpu", ne=0, gpu=80, share=0.0)


def test_tables_resolve_references_and_keep_formatted_values():
    xml = """<trace-query-result><node><schema name="t"><col><mnemonic>start</mnemonic></col>
    <col><mnemonic>event-label</mnemonic></col></schema>
    <row><start-time id="1" fmt="00:00.001">1000</start-time><formatted-label id="2" fmt="a Prediction"><s>a</s>
    </formatted-label></row>
    <row><start-time fmt="00:00.002">2000</start-time><formatted-label ref="2"/></row></node></trace-query-result>"""
    rows = trace.parse_table(xml)
    assert [r["start"][0] for r in rows] == ["1000", "2000"]
    assert [r["event-label"][1] for r in rows] == ["a Prediction", "a Prediction"]


def test_the_trace_clock_matches_the_drivers_clock():
    to_ns = trace.clock(trace.parse_table((FIXTURES / "cpuAndNeuralEngine" / "time-info.xml").read_text()))
    log = json.loads((FIXTURES / "cpuAndNeuralEngine" / "calls.json").read_text())
    first_call = log["calls"][0][0] * log["timebase_numer"] // log["timebase_denom"]
    assert 0 < first_call - to_ns(0) < 60 * 10**9  # the calls start within a minute of the trace start


def test_the_neural_engine_run_is_attributed_call_by_call():
    o = observed("cpuAndNeuralEngine")
    assert (o.calls, o.ne_intervals, o.calls_with_ne, o.gpu_intervals, o.cpu_segments) == (40, 40, 40, 0, 0)
    assert o.other_ne >= 1  # the compile, the cached load and other models' work are ignored
    assert 0 < o.ne_busy_ns <= o.wall_ns


def test_the_controls():
    cpu, gpu = observed("cpuOnly"), observed("cpuAndGPU")
    assert (cpu.ne_intervals, cpu.gpu_intervals, cpu.cpu_segments) == (0, 0, 40)
    assert gpu.ne_intervals == 0 and gpu.gpu_intervals >= 40 and gpu.cpu_segments == 0


def test_the_recorded_run_is_ne_verified():
    controls = {"cpuAndNeuralEngine": ("soliton/coreml/ne", None), "cpuOnly": ("soliton/coreml/cpu", "cpu_only"),
                "cpuAndGPU": ("soliton/coreml/gpu", "cpu_and_gpu")}
    recs = [PLAN] + [evidence.evidence_record(observed(units), engine=engine, function=NAME, control=control,
                                              artifacts=[f"traces/{units}.trace"])
                     for units, (engine, control) in controls.items()]
    for seq, record in enumerate(recs, 1):
        records.validate({**record, "run_id": "3f2a9c1e7b6d5a40", "seq": seq})
    assert evidence.verdict(recs)[0] == "ne_verified"


@pytest.mark.parametrize("recs, expected, reason", [
    ([PLAN], "ne_planned", "every op on the Neural Engine"),
    ([evidence.plan_record({"neural_engine": 0.9, "cpu": 0.1}, function=NAME)], "mixed", "10.0% of the cost off"),
    ([PLAN, traced(), CPU_ONLY], "unverifiable", "a control run is missing"),
    ([PLAN, traced(), traced("cpu_only", "soliton/coreml/cpu", ne=3, cpu=40), CPU_AND_GPU], "unverifiable",
     "CPU-only control showed 3"),
    ([PLAN, traced(), CPU_ONLY, traced("cpu_and_gpu", "soliton/coreml/gpu", ne=0, gpu=0, cpu=40)], "unverifiable",
     "CPU-and-GPU control"),
    ([PLAN, traced(ne=0, cpu=40, share=0.0), CPU_ONLY, CPU_AND_GPU], "fallback", "no call ran there"),
    ([evidence.plan_record({"cpu": 1.0}, function=NAME), traced(ne=0, cpu=40, share=0.0), CPU_ONLY,
      traced("cpu_and_gpu", "soliton/coreml/gpu", ne=0, gpu=0, cpu=40)], "cpu_verified", "40 Core ML CPU segments"),
    ([PLAN, traced(ne=30, with_ne=30), CPU_ONLY, CPU_AND_GPU], "mixed", "30 of 40 calls"),
    ([PLAN, traced(share=0.9, cpu=40), CPU_ONLY, CPU_AND_GPU], "mixed", "below 95%"),
    ([PLAN, traced(), CPU_ONLY, CPU_AND_GPU], "ne_verified", "both controls passed"),
], ids=["plan-only", "plan-mixed", "missing-control", "cpu-control-sees-ne", "gpu-control-sees-no-gpu", "fallback",
        "cpu-verified", "missing-intervals", "low-share", "verified"])
def test_verdict_rules(recs, expected, reason):
    result, reasons = evidence.verdict(recs)
    assert result == expected and any(reason in r for r in reasons), reasons


CPU_PLAN = evidence.plan_record({"cpu": 1.0}, function=NAME)


@pytest.mark.parametrize("recs, reason", [
    ([PLAN, traced(), traced("cpu_only", "soliton/coreml/cpu", calls=0, ne=0, cpu=0, share=0.0), CPU_AND_GPU],
     "the CPU-only control made no calls"),
    ([PLAN, traced(), traced("cpu_only", "soliton/coreml/cpu", ne=0, cpu=0, share=0.0), CPU_AND_GPU],
     "the CPU-only control showed no Core ML CPU segment in its 40 calls"),
    ([PLAN, traced(), CPU_ONLY, traced("cpu_and_gpu", "soliton/coreml/gpu", calls=0, ne=0, gpu=80, share=0.0)],
     "the CPU-and-GPU control made no calls"),
    ([CPU_PLAN, traced(ne=0, cpu=40, share=0.0), traced("cpu_only", "soliton/coreml/cpu", calls=0, ne=0, cpu=0),
      traced("cpu_and_gpu", "soliton/coreml/gpu", ne=0, gpu=0, cpu=40)], "the CPU-only control made no calls"),
    ([PLAN, traced(ne=0, cpu=40, share=0.0), CPU_ONLY,
      traced("cpu_and_gpu", "soliton/coreml/gpu", calls=0, ne=0, gpu=0)], "the CPU-and-GPU control made no calls"),
], ids=["cpu-control-without-calls", "cpu-control-sees-no-cpu", "gpu-control-without-calls",
        "cpu-verified-needs-the-cpu-control", "fallback-needs-the-gpu-control"])
def test_a_control_that_saw_nothing_verifies_nothing(recs, reason):
    """A control with no calls, or a CPU-only control whose trace shows no CPU segment, proves nothing about the
    traced run: no verdict rests on it, `ne_verified` least of all (its "no CPU segments" would be an empty trace's)."""
    result, reasons = evidence.verdict(recs)
    assert result == "unverifiable" and any(reason in r for r in reasons), (result, reasons)


def test_a_control_without_a_count_is_one_that_saw_nothing():
    """A control record that leaves `calls` or `cpu_segments` out (the schema lets it) counts as zero."""
    bare = {**CPU_ONLY, "counts": {"ne_intervals": 0}}
    assert evidence.verdict([PLAN, traced(), bare, CPU_AND_GPU])[0] == "unverifiable"
    no_calls = {**CPU_AND_GPU, "counts": {"ne_intervals": 0, "gpu_intervals": 80}}
    assert evidence.verdict([PLAN, traced(), CPU_ONLY, no_calls])[0] == "unverifiable"


def test_display_names_fit_the_bundle_pattern(tmp_path):
    package = tmp_path / "9 Probe.mlpackage"
    (package / "Data").mkdir(parents=True)
    (package / "Data" / "weights.bin").write_bytes(b"\0" * 8)
    digest = package_hash(package)
    assert digest == package_hash(package) and len(digest) == 64
    assert display_name(package, digest) == f"soliton-{digest[:8]}-model-m9_probe-main"
    assert display_name(package, digest, "Decode T8192") == f"soliton-{digest[:8]}-model-m9_probe-decode_t8192"


def test_a_named_function_reaches_the_driver():
    args = predict_args("driver", "m.mlmodelc", units="cpuOnly", name="n", calls_out="c.json", iterations=5)
    assert "--function" not in args
    args = predict_args("driver", "m.mlmodelc", units="cpuOnly", name="n", calls_out="c.json", iterations=5,
                        function="verify8_t8192")
    assert args[-2:] == ["--function", "verify8_t8192"]


def test_bad_arguments_are_refused():
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "placement", "--levels", "power"],
                          capture_output=True, text=True)
    assert proc.returncode == 2 and "give a model package or --probe" in proc.stdout


def test_plan_rows_without_a_cost_are_kept(tmp_path, monkeypatch):
    """The driver omits a cost Core ML does not estimate; such rows count as operations, not errors."""
    from soliton_harness import hardware, placement
    from soliton_harness.probes import coreml

    def fake_command(*argv):
        out = pathlib.Path(argv[argv.index("--out") + 1])
        out.write_text(json.dumps([{"op": "ios18.conv", "preferred": "ne", "supported": ["cpu", "ne"], "cost": 3.0},
                                   {"op": "ios18.reshape", "preferred": "ne", "supported": ["cpu", "ne"]}]))
        return ""

    monkeypatch.setattr(hardware, "command", fake_command)
    monkeypatch.setattr(hardware, "driver_path", lambda: pathlib.Path("driver"))
    rows = placement.planned_rows(tmp_path / "model.mlmodelc")
    assert [r["op"] for r in rows] == ["conv", "reshape"] and rows[1]["cost"] is None
    assert coreml.planned_residency(rows) == {"neural_engine": 1.0}


def test_plan_all_plans_every_function_a_back_end_wrote(tmp_path, monkeypatch, capsys):
    """`soliton placement --plan-all`: each function of functions.json planned from its compiled package, with the units
    its package's compute policy asks for, the residency file `soliton package` reads; --out is required."""
    from soliton_harness import hardware, placement

    (tmp_path / "functions.json").write_text(json.dumps({"packages": {
        "sb00": {"compiled": "compiled/sb00.mlmodelc", "functions": {"decode_t8": {}, "prefill_t8": {}}},
        "head_00": {"compiled": "compiled/head_00.mlmodelc", "functions": {"head": {}}},
        "eye_sb00": {"compiled": "compiled/eye_sb00.mlmodelc", "compute_policy": "gpu", "functions": {"encode": {}}}}}))
    seen = []

    def fake_command(*argv):
        model, function = pathlib.Path(argv[argv.index("--model") + 1]).name, argv[argv.index("--function") + 1]
        units = argv[argv.index("--units") + 1]
        seen.append((model, function, units))
        chosen = "cpu" if function == "head" else {"cpuAndNeuralEngine": "ne", "cpuAndGPU": "gpu"}[units]
        pathlib.Path(argv[argv.index("--out") + 1]).write_text(json.dumps(
            [{"op": "ios18.conv", "preferred": chosen, "supported": ["cpu", chosen], "cost": 1.0}]))
        return ""

    monkeypatch.setattr(hardware, "command", fake_command)
    monkeypatch.setattr(hardware, "driver_path", lambda: pathlib.Path("driver"))
    parser = argparse.ArgumentParser()
    placement.add_command(parser.add_subparsers())
    args = parser.parse_args(["placement", "--plan-all", str(tmp_path), "--out", str(tmp_path / "residency.json")])
    assert args.handler(args) == 0
    digest = placement.tree_digest(tmp_path / "compiled" / "absent")            # no files: the empty listing's
    assert json.loads((tmp_path / "residency.json").read_text()) == {"format": "soliton-residency", "format_version": 1,
                                                                    "packages": {
        "eye_sb00": {"compiled_digest": digest, "compute_policy": "gpu", "functions": {"encode": {"gpu": 1.0}}},
        "head_00": {"compiled_digest": digest, "functions": {"head": {"cpu": 1.0}}},
        "sb00": {"compiled_digest": digest, "functions": {"decode_t8": {"neural_engine": 1.0},
                                                          "prefill_t8": {"neural_engine": 1.0}}}}}
    ne = "cpuAndNeuralEngine"
    assert sorted(seen) == [("eye_sb00.mlmodelc", "encode", "cpuAndGPU"), ("head_00.mlmodelc", "head", ne),
                            ("sb00.mlmodelc", "decode_t8", ne), ("sb00.mlmodelc", "prefill_t8", ne)]
    said = capsys.readouterr().out
    assert "2 of 3 functions planned wholly on the Neural Engine" in said
    assert "1 of 1 functions planned wholly on the GPU, as their component asks" in said
    for out in ([], ["--out", str(tmp_path / "missing" / "residency.json")]):       # checked before planning
        args = parser.parse_args(["placement", "--plan-all", str(tmp_path), *out])
        assert args.handler(args) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_a_named_function_gets_its_own_plan(tmp_path):
    """The plan of a function other than the package's default one (coremltools only plans the default)."""
    if reason := no_driver():
        pytest.skip(f"no plan here: {reason}")
    import coremltools as ct

    from soliton_harness.probes import coreml

    desc = ct.utils.MultiFunctionDescriptor()
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        desc.add_function(str(coreml.placement_probe(tmp_path / name)), src_function_name="main",
                          target_function_name=name)
    desc.default_function_name = "first"
    ct.utils.save_multifunction(desc, str(tmp_path / "multi.mlpackage"))
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "placement", str(tmp_path / "multi.mlpackage"),
                           "--function", "second", "--levels", "plan", "--store", str(tmp_path / "store")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "-model-multi-second" in proc.stdout and "plan: neural_engine 100.0%" in proc.stdout
    assert "verdict: ne_planned" in proc.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_the_planned_level_end_to_end(tmp_path):
    if reason := no_driver():
        pytest.skip(f"no plan here: {reason}")
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "placement", "--probe", "--levels", "plan",
                           "--store", str(tmp_path / "store")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "verdict: ne_planned" in proc.stdout
    (run,) = (tmp_path / "store" / "runs").iterdir()
    hello, plan = (json.loads(line) for line in (run / "records.jsonl").read_text().splitlines())
    assert hello["run_kind"] == "diagnostic" and plan["level"] == "L1" and plan["shares"] == {"neural_engine": 1.0}
    assert not (run / "plan.json").exists()


@pytest.mark.parametrize("found, status, said", [
    ("built", 0, "the planner can run here: the bench driver at"),
    ("missing", 1, "error: the planner cannot run here: no bench driver at"),
    ("unbuilt", 1, "error: the planner cannot run here: the bench driver is not built"),
])
def test_ready_says_whether_plan_all_can_run(tmp_path, monkeypatch, capsys, found, status, said):
    """`soliton placement --ready`, which `soliton convert` runs before its first stage: the bench driver found and
    built, a configured path with nothing there, or no build at all."""
    from soliton_harness import hardware, placement

    driver = tmp_path / "soliton-bench-driver"
    if found == "built":
        driver.write_text("")

    def driver_path():
        if found == "unbuilt":
            raise hardware.HardwareError("the bench driver is not built; run `make build`")
        return driver
    monkeypatch.setattr(hardware, "driver_path", driver_path)
    parser = argparse.ArgumentParser()
    placement.add_command(parser.add_subparsers())
    args = parser.parse_args(["placement", "--ready"])
    assert args.handler(args) == status
    assert said in capsys.readouterr().out


def test_ready_takes_nothing_else(tmp_path, capsys):
    from soliton_harness import placement

    parser = argparse.ArgumentParser()
    placement.add_command(parser.add_subparsers())
    for extra in (["--probe"], ["--plan-all", str(tmp_path)], [str(tmp_path / "m.mlpackage")]):
        args = parser.parse_args(["placement", "--ready", *extra])
        assert args.handler(args) == 2
    assert "--ready checks the planner alone" in capsys.readouterr().out


FINGERPRINT = {"chip": "Apple M5", "machine_model": "Mac17,4", "cpu_cores": {"performance": 4, "efficiency": 6},
               "memory_bytes": 25769803776, "ne_cores": 16, "gpu_cores": 10, "os_version": "27.0.1",
               "os_build": "26A434", "xcode": "27.2 (27B52)", "power_source": "ac", "low_power_mode": False,
               "thermal_state": "nominal"}


@pytest.mark.parametrize("raised, status", [("PlacementError", 1), ("RuntimeError", None)])
def test_a_collection_that_fails_leaves_a_run_that_says_why(tmp_path, monkeypatch, capsys, raised, status):
    """A run is never deleted, so the one a failed collection leaves holds an error record: a sealed run of a hello
    alone would read as a placement that found nothing. An error the command does not report itself is recorded
    the same before it goes on."""
    from soliton_harness import hardware, placement, store

    package = tmp_path / "m.mlpackage"
    package.mkdir()
    (package / "Manifest.json").write_text("{}")
    error = getattr(placement, raised, None) or RuntimeError

    def collect(*a, **kw):
        raise error("the compute plan of function main has no operations")

    monkeypatch.setattr(hardware, "fingerprint", lambda: dict(FINGERPRINT))
    monkeypatch.setattr(placement, "collect", collect)
    parser = argparse.ArgumentParser()
    placement.add_command(parser.add_subparsers())
    args = parser.parse_args(["placement", str(package), "--levels", "plan", "--store", str(tmp_path / "store")])
    if status is None:
        with pytest.raises(RuntimeError, match="no operations"):
            args.handler(args)
    else:
        assert args.handler(args) == status
        out = capsys.readouterr().out
        assert "error: the compute plan of function main has no operations" in out
        assert "the run records the failure:" in out and "verdict" not in out
    results = store.Store(tmp_path / "store")
    (run_id,) = results.run_ids()
    assert results.state(run_id) == "sealed"
    hello, failed = results.read_run(run_id, full=True)
    assert hello["kind"] == "hello" and hello["run_kind"] == "diagnostic"
    assert failed == {"kind": "error", "run_id": run_id, "seq": 1, "error": "runtime_error",
                      "message": "the compute plan of function main has no operations"}
