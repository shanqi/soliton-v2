"""`soliton convert` (02-workflow.md's one-shot command, ADR-050) on tiny checkpoints: every stage in turn, each the
command line its own command takes, run in a process of its own, so the bundle is the staged commands' bundle; what
can be checked before the first stage is, the planner included (`soliton placement --ready`); the first stage that
fails stops it with status 1 (128 + n for a signal), printing the commands that would finish the conversion; the
planned residency comes from `soliton placement --plan-all` in a process of its own (the compiler never imports the
harness). A stand-in `soliton_harness` on the children's PYTHONPATH plays the planner where no bench driver is built.
Nothing runs on the Neural Engine here."""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys

import coremltools as ct
import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from soliton import bundle, cli
from soliton.models.qwen3_5.tests.configs import write_tiny

BUCKET = "128"          # a small KV capacity keeps the tiny packages small
STAND_IN = '''"""A stand-in for the harness's `soliton` command in convert's tests: `placement --ready` and
`placement --plan-all DIR --out FILE`, every function planned wholly on the Neural Engine; each call's argv is
appended to $STAND_IN_LOG."""
import json
import os
import pathlib
import sys

from soliton import bundle


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(os.environ["STAND_IN_LOG"], "a") as log:
        log.write(json.dumps(argv) + "\\n")
    if argv == ["placement", "--ready"]:
        return 0
    coreml, out = pathlib.Path(argv[2]), pathlib.Path(argv[4])
    index = json.loads((coreml / "functions.json").read_text())
    out.write_text(json.dumps({"format": "soliton-residency", "format_version": 1, "packages": {
        pkg: {"compiled_digest": bundle.tree_digest(coreml / info["compiled"]),
              "functions": {fn: {"neural_engine": 1.0} for fn in info["functions"]}}
        for pkg, info in index["packages"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def soliton(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in cli.COMMANDS:
        add(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


def all_on_the_neural_engine(coreml, out):
    """A residency file as the planner writes it, every function wholly on the Neural Engine (test_bundle.py's)."""
    index = json.loads((coreml / "functions.json").read_text())
    out.write_text(json.dumps({"format": "soliton-residency", "format_version": 1, "packages": {
        pkg: {"compiled_digest": bundle.tree_digest(coreml / info["compiled"]),
              "functions": {fn: {"neural_engine": 1.0} for fn in info["functions"]}}
        for pkg, info in index["packages"].items()}}))


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """The stand-in planner first on the children's PYTHONPATH; returns the argv of each of its calls."""
    root = tmp_path / "stand-in"
    (root / "soliton_harness").mkdir(parents=True)
    (root / "soliton_harness" / "__init__.py").write_text('"""A stand-in for the harness."""\n')
    (root / "soliton_harness" / "cli.py").write_text(STAND_IN)
    log = tmp_path / "planner.log"
    log.write_text("")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(root), *filter(None, [os.environ.get("PYTHONPATH")])]))
    monkeypatch.setenv("STAND_IN_LOG", str(log))
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def spawned(monkeypatch):
    """No process at all: each spawn's (module, argv) recorded, each exiting with the status `statuses` gives its
    command ("ready" for the planner's check, "placement" for its plan; 0 by default)."""
    calls, statuses = [], {}

    def spawn(module, *argv, footprint=None):
        calls.append((module, [str(a) for a in argv]))
        assert (footprint is not None) == (module == "soliton.cli")       # a compiler stage reports its footprint
        return statuses.get("ready" if list(map(str, argv)) == ["placement", "--ready"] else str(argv[0]), 0), 0
    monkeypatch.setattr(cli, "spawn", spawn)
    return calls, statuses


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)


@pytest.fixture(scope="module")
def staged(checkpoint, tmp_path_factory):
    """The tiny checkpoint through the staged commands, as convert should run them."""
    root = tmp_path_factory.mktemp("staged")
    work, out = root / "w", root / "staged.soliton"
    shapes = [a for s in ("decode=1,128", "prefill=64,128", "verify=8,128", "head=1", "head=8") for a in ("--shape", s)]
    assert soliton("author", checkpoint, "-w", work) == 0
    assert soliton("trace", checkpoint, "-w", work, *shapes) == 0
    assert soliton("lower", work, "--mode", "exact") == 0
    all_on_the_neural_engine(work / "lowered" / "coreml", root / "residency.json")
    assert soliton("package", work, "-o", out, "--residency", root / "residency.json") == 0
    return out


def varies(path):
    """Files two lowerings of one workspace in two processes write differently with the same content: a package's
    Manifest.json (coremltools draws its item ids at random), its model.mlmodel (the same message, serialized in
    another order; compared as a message), and a compiled model's analytics/coremldata.bin, which Core ML's compiler
    derives from it."""
    return ((path.name == "Manifest.json" and path.parent.suffix == ".mlpackage") or path.name == "model.mlmodel"
            or (path.name == "coremldata.bin" and path.parent.name == "analytics"))


def files(root):
    """{path: sha256} of a bundle's files but those that vary."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file() and not varies(p)}


def planned_shares(root):
    """A bundle's recorded residency without the compiled packages' digests (which cover their analytics too)."""
    residency = json.loads((root / "reports" / "residency.json").read_text())
    return {pkg: p["functions"] for pkg, p in residency["packages"].items()}


def comparable(manifest):
    """A manifest without what follows from those random ids: its content hash and the package digest in each
    function's display name."""
    text = re.sub(r"soliton-[0-9a-f]{8}-", "soliton-<package>-", json.dumps(manifest, sort_keys=True))
    return {k: v for k, v in json.loads(text).items() if k != "content_hash"}


def test_a_conversion_is_the_staged_commands(checkpoint, staged, stand_in, tmp_path, capfd):
    """Every stage in order on one workspace, each in a process of its own, the planner asked first whether it can run
    and then given the back end's output: the bundle is the staged commands' bundle (its manifest, and every file whose
    bytes coremltools does not draw at random), and it verifies."""
    out, work = tmp_path / "out" / "tiny.soliton", tmp_path / "w"
    (tmp_path / "out").mkdir()
    assert soliton("convert", checkpoint, "-o", out, "-w", work, "--mode", "exact", "--buckets", BUCKET) == 0
    printed = capfd.readouterr().out
    order = [m.group(1) for m in re.finditer(r"^soliton convert: (\w+): soliton ", printed, re.M)]
    assert order == ["author", "trace", "lower", "plan", "package", "verify", "inspect"]
    assert re.search(r"^soliton convert: lower exited with status 0 after \d+ s, its peak footprint \d+\.\d\d GB, its "
                     r"maximum resident set \d+\.\d\d GB", printed, re.M)
    assert re.search(r"^soliton convert: plan exited with status 0 after \d+ s, its maximum resident set", printed,
                     re.M)
    assert stand_in() == [["placement", "--ready"],
                          ["placement", "--plan-all", str(work / "lowered" / "coreml"), "--out",
                           str(work / "residency.json")]]
    manifest, theirs = (json.loads((b / "manifest.json").read_text()) for b in (out, staged))
    assert manifest["status"] == "converted" and comparable(manifest) == comparable(theirs)
    mine, staged_files = files(out), files(staged)
    assert mine.keys() == staged_files.keys()
    compared_apart = ("manifest.json", "reports/residency.json")
    assert [k for k in mine if mine[k] != staged_files[k] and k not in compared_apart] == []
    assert planned_shares(out) == planned_shares(staged)
    packages = sorted(p.relative_to(out) for p in out.rglob("*.mlpackage"))
    assert packages == sorted(p.relative_to(staged) for p in staged.rglob("*.mlpackage")) and packages
    assert all(ct.utils.load_spec(str(out / p)) == ct.utils.load_spec(str(staged / p)) for p in packages)
    kv = next(s for s in manifest["components"][0]["states"] if s["kind"] == "kv")
    assert kv["buckets"] == [int(BUCKET)]
    recurrent = next(s for s in manifest["components"][0]["states"] if s["kind"] == "recurrent")
    assert recurrent["decay"] == "two_part"                                   # the default (ADR-053)
    assert soliton("verify", out) == 0


def test_every_option_reaches_its_stage(checkpoint, spawned, tmp_path):
    """Each option on the command line of the stage that takes it: the component and the verify rows to author; the
    device and the
    buckets' shapes to trace; the mode, int8 selectors (once each), calibration, shards, periods, states variant and
    decay to lower; the checkpoint to lower and package; leave to package a degraded bundle."""
    calls, _ = spawned
    stats = tmp_path / "stats.safetensors"
    save_file({"w": np.ones(4, np.float32)}, str(stats), metadata={"format": "soliton-calibration",
                                                                 "statistic": "mean_square"})
    out, work = tmp_path / "b.soliton", tmp_path / "w"
    ref = str(checkpoint)
    assert soliton("convert", ref, "-o", out, "-w", work, "--buckets", "256,128,128", "--device", "cpu", "--mode",
                   "lut4-g32", "--int8", "lm_head", "--int8", "lm_head", "--calibration", stats, "--head-shards", "8",
                   "--periods", "2", "--verify-states", "--decay", "two-part", "--allow-degraded") == 0
    harness, compiler = "soliton_harness.cli", "soliton.cli"
    assert calls == [
        (harness, ["placement", "--ready"]),
        (compiler, ["author", ref, "-w", str(work)]),
        (compiler, ["trace", ref, "-w", str(work), "--device", "cpu", "--buckets", "128,256"]),
        (compiler, ["lower", str(work), "--mode", "lut4-g32", "--head-shards", "8", "--periods", "2", "--int8",
                    "lm_head", "--calibration", str(stats), "--verify-states", "--decay", "two-part", "--checkpoint",
                    ref]),
        (harness, ["placement", "--plan-all", str(work / "lowered" / "coreml"), "--out", str(work / "residency.json")]),
        (compiler, ["package", str(work), "-o", str(out), "--residency", str(work / "residency.json"), "--checkpoint",
                    ref, "--allow-degraded"]),
        (compiler, ["verify", str(out)]), (compiler, ["inspect", str(out)])]
    calls.clear()
    assert soliton("convert", ref, "-o", out, "-w", work, "--component", "mtp=drafter", "--verify-rows", "4",
                   "--join-caches") == 0
    assert calls[1] == (compiler, ["author", ref, "-w", str(work), "--component", "mtp=drafter", "--verify-rows", "4"])
    assert calls[2] == (compiler, ["trace", ref, "-w", str(work), "--device", "gpu"])     # the spec's shapes
    assert "--join-caches" in calls[3][1] and "--verify-rows" not in calls[3][1]


def test_the_decay_is_two_part_unless_asked_and_always_reaches_the_lowering(checkpoint, spawned, tmp_path):
    """ADR-053: without `--decay` the lowering is given `two-part`; `--decay plain` still lowers plain states. Either
    way the lowering's command names the decay, so a staged rerun of it lowers the same states."""
    calls, _ = spawned
    out, work, ref = tmp_path / "b.soliton", tmp_path / "w", str(checkpoint)
    for asked, given in (((), "two-part"), (("--decay", "plain"), "plain"), (("--decay", "two-part"), "two-part")):
        calls.clear()
        assert soliton("convert", ref, "-o", out, "-w", work, *asked) == 0
        lower = next(argv for module, argv in calls if argv[0] == "lower")
        assert lower[lower.index("--decay") + 1] == given, (asked, lower)


def test_the_workspace_defaults_to_work_and_the_bundle_s_name(checkpoint, spawned, tmp_path, monkeypatch):
    calls, _ = spawned
    monkeypatch.chdir(tmp_path)
    assert soliton("convert", checkpoint, "-o", "out/q.soliton") == 0
    assert calls[1][1][:4] == ["author", str(checkpoint), "-w", "work/q"]
    assert calls[4][1] == ["placement", "--plan-all", "work/q/lowered/coreml", "--out", "work/q/residency.json"]


@pytest.mark.parametrize("status, returned", [(1, 1), (2, 1), (-9, 137)])
def test_a_failed_stage_stops_the_conversion_and_says_how_to_finish_it(checkpoint, spawned, tmp_path, capsys, status,
                                                                        returned):
    """The planner failing (a usage status is not convert's own; a signal is 128 + its number): no later stage runs,
    and the commands from the failed one on are printed."""
    calls, statuses = spawned
    statuses["placement"] = status
    work, out = tmp_path / "w", tmp_path / "x.soliton"
    assert soliton("convert", checkpoint, "-o", out, "-w", work) == returned
    assert [argv[0] for _, argv in calls] == ["placement", "author", "trace", "lower", "placement"]
    err = capsys.readouterr().err
    assert "stopped at plan; these commands would finish the conversion:" in err
    for line in (f"soliton placement --plan-all {work}/lowered/coreml --out {work}/residency.json",
                 f"soliton package {work} -o {out} --residency {work}/residency.json --checkpoint {checkpoint}",
                 f"soliton verify {out}", f"soliton inspect {out}"):
        assert f"  {line}\n" in err


def test_the_commands_that_would_finish_it_keep_the_buckets(checkpoint, spawned, tmp_path, capsys):
    """A conversion with --buckets stopped at its first stage: the trace command it prints traces at those buckets,
    as the conversion would have (the hints were the spec's shapes before the trace took --buckets)."""
    calls, statuses = spawned
    statuses["author"] = 1
    work = tmp_path / "w"
    assert soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "-w", work, "--buckets", "8192") == 1
    err = capsys.readouterr().err
    assert f"  soliton trace {checkpoint} -w {work} --device gpu --buckets 8192\n" in err
    assert [argv[0] for _, argv in calls] == ["placement", "author"]


def test_the_first_stage_that_fails_stops_the_conversion(tmp_path, stand_in, capfd):
    """A checkpoint its package refuses, in real processes: author fails, nothing is traced, planned or packaged."""
    (tmp_path / "bad").mkdir()
    checkpoint = write_tiny(tmp_path / "bad", mx.bfloat16)
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"]["hidden_act"] = "gelu"
    (checkpoint / "config.json").write_text(json.dumps(config))
    work, out = tmp_path / "w", tmp_path / "bad.soliton"
    assert soliton("convert", checkpoint, "-o", out, "-w", work) == 1
    err = capfd.readouterr().err
    assert "guard hidden-act-silu" in err and "stopped at author" in err
    assert not (work / "traced").exists() and stand_in() == [["placement", "--ready"]] and not out.exists()


@pytest.mark.parametrize("argv, message", [
    (("--mode", "exact", "--calibration", "stats.safetensors"), "--calibration weights a lut4 mode's tables"),
    (("--head-shards", "0"), "--head-shards and --periods take a positive number"),
    (("--mode", "lut4-g32", "--calibration", "missing.safetensors"), "not a calibration file"),
])
def test_options_are_checked_before_any_stage(checkpoint, spawned, tmp_path, capsys, argv, message):
    calls, _ = spawned
    work = tmp_path / "w"
    assert soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "-w", work, *argv) == 2
    assert message in capsys.readouterr().err and not work.exists() and calls == []


@pytest.mark.parametrize("name, made, message", [("bundle", False, "ends in .soliton"),
                                                 ("notes.soliton", True, "exists and is not a bundle")])
def test_a_bundle_path_packaging_would_refuse_is_refused_first(checkpoint, spawned, tmp_path, capsys, name, made,
                                                                message):
    calls, _ = spawned
    if made:
        (tmp_path / name).mkdir()
    assert soliton("convert", checkpoint, "-o", tmp_path / name, "-w", tmp_path / "w") == 2
    assert message in capsys.readouterr().err and not (tmp_path / "w").exists() and calls == []


def test_a_planner_that_cannot_run_is_found_before_any_stage(checkpoint, spawned, tmp_path, capsys):
    calls, statuses = spawned
    statuses["ready"] = 1
    assert soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "-w", tmp_path / "w") == 2
    assert "the harness's planner cannot run here" in capsys.readouterr().err
    assert calls == [("soliton_harness.cli", ["placement", "--ready"])] and not (tmp_path / "w").exists()


def test_the_buckets_take_positive_capacities(checkpoint, tmp_path, capsys):
    with pytest.raises(SystemExit):
        soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "--buckets", "0,128")
    assert "not a comma-separated list of positive KV capacities" in capsys.readouterr().err


def test_spawn_keeps_the_working_directory_off_the_child_s_imports(tmp_path, monkeypatch):
    """-P: a module in the working directory never shadows the child's imports (a json.py here would exit 7); the
    status and the resident set come back."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "json.py").write_text("raise SystemExit(7)\n")
    status, rss = cli.spawn("json.tool", "--help")
    assert status == 0 and rss > 0


def test_python_m_soliton_cli_runs_the_compiler_s_commands(capfd, tmp_path):
    """The compiler's commands without the `soliton` command (the harness's), as convert runs each stage; with
    --peak-footprint the process writes its peak footprint as it exits, failing or not."""
    report = tmp_path / "models.json"
    status, rss = cli.spawn("soliton.cli", "models", footprint=report)
    assert status == 0 and "qwen3_5: model_type qwen3_5" in capfd.readouterr().out
    peak = cli.peak_footprint(report)
    assert peak is not None and peak > 0 and rss > 0
    report.unlink()
    status, _ = cli.spawn("soliton.cli", "verify", tmp_path / "missing.soliton", footprint=report)
    assert status == 1 and cli.peak_footprint(report) > 0


def test_a_missing_footprint_report_reads_as_none(tmp_path):
    assert cli.peak_footprint(tmp_path / "none.json") is None and cli.peak_footprint(None) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_the_planner_runs_as_the_harness_s_command(checkpoint, tmp_path):
    """The real planner, `soliton placement --plan-all` in a process of its own: the bundle records the residency it
    planned for every function. At the tiny width Core ML plans the small decode and head graphs on the CPU (EXP-0007;
    test_lower_stage.py's wider model is planned wholly on the Neural Engine), so the bundle is degraded, which
    --allow-degraded lets it be. Core ML only plans; nothing runs."""
    from soliton_harness import placement

    if reason := placement.ready():
        pytest.skip(f"no plan here: {reason}")
    out, work = tmp_path / "tiny.soliton", tmp_path / "w"
    assert soliton("convert", checkpoint, "-o", out, "-w", work, "--buckets", BUCKET, "--allow-degraded") == 0
    manifest = json.loads((out / "manifest.json").read_text())
    residency = json.loads((work / "residency.json").read_text())
    assert residency["format"] == "soliton-residency"
    assert json.loads((out / "reports" / "residency.json").read_text()) == residency
    planned = {(pathlib.Path(f["package"]).stem, f["name"]): f["planned_residency"] for c in manifest["components"]
               for f in c["functions"]}
    assert planned == {(pkg, fn): share for pkg, p in residency["packages"].items()
                       for fn, share in p["functions"].items()}
    wholly = all(share == {"neural_engine": 1.0} for share in planned.values())
    assert manifest["status"] == ("converted" if wholly else "degraded")
