"""`soliton convert` (02-workflow.md's one-shot command) on tiny checkpoints: every stage in turn, each from its own
command line, so the bundle is the staged commands' bundle; options checked before any stage runs; the first stage
that fails stops it; the planned residency from `soliton placement --plan-all` in a process of its own (the compiler
never imports the harness). Nothing runs on the Neural Engine here."""
import argparse
import hashlib
import json
import pathlib
import re
import sys

import mlx.core as mx
import pytest

from soliton import bundle, cli
from soliton.models.qwen3_5.tests.configs import write_tiny

BUCKET = "128"          # a small KV capacity keeps the tiny packages small


def soliton(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in (cli.add_author, cli.add_trace, cli.add_lower, cli.add_package, cli.add_verify, cli.add_convert):
        add(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


def all_on_the_neural_engine(coreml, out):
    """A stand-in for the harness's planner: every function of the back end's output planned wholly on the Neural
    Engine, in the residency file's format (tests/compiler/test_bundle.py's)."""
    index = json.loads((coreml / "functions.json").read_text())
    out.write_text(json.dumps({"format": "soliton-residency", "format_version": 1, "packages": {
        pkg: {"compiled_digest": bundle.tree_digest(coreml / info["compiled"]),
              "functions": {fn: {"neural_engine": 1.0} for fn in info["functions"]}}
        for pkg, info in index["packages"].items()}}))
    return 0


@pytest.fixture
def planned(monkeypatch):
    """The planner's calls, each (back end output, residency file), while it is the stand-in."""
    calls = []

    def plan(coreml, out):
        calls.append((pathlib.Path(coreml), pathlib.Path(out)))
        return all_on_the_neural_engine(coreml, out)
    monkeypatch.setattr(cli, "plan_residency", plan)
    return calls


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


def files(root):
    """{path: sha256} of a bundle's files but its packages' Manifest.json, whose item ids coremltools draws at random,
    so that two lowerings of one workspace never write the same bytes there."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file() and not (p.name == "Manifest.json" and p.parent.suffix == ".mlpackage")}


def comparable(manifest):
    """A manifest without what follows from those random ids: its content hash and the package digest in each
    function's display name."""
    text = re.sub(r"soliton-[0-9a-f]{8}-", "soliton-<package>-", json.dumps(manifest, sort_keys=True))
    return {k: v for k, v in json.loads(text).items() if k != "content_hash"}


def test_a_conversion_is_the_staged_commands(checkpoint, staged, planned, tmp_path, capsys):
    """Every stage in order on one workspace, the planner given the back end's output: the bundle is the staged
    commands' bundle (its manifest, and every file whose bytes coremltools does not draw at random), and it
    verifies."""
    out, work = tmp_path / "out" / "tiny.soliton", tmp_path / "w"
    (tmp_path / "out").mkdir()
    assert soliton("convert", checkpoint, "-o", out, "-w", work, "--mode", "exact", "--buckets", BUCKET) == 0
    printed = capsys.readouterr().out
    order = [line.removeprefix("soliton convert: ").split()[0] for line in printed.splitlines()
             if line.startswith("soliton convert: ")]
    assert order == ["author", "trace", "lower", "plan", "package", "verify", "inspect"]
    assert planned == [(work / "lowered" / "coreml", work / "residency.json")]
    manifest, theirs = (json.loads((b / "manifest.json").read_text()) for b in (out, staged))
    assert manifest["status"] == "converted" and comparable(manifest) == comparable(theirs)
    mine, staged_files = files(out), files(staged)
    assert mine.keys() == staged_files.keys()
    assert [k for k in mine if mine[k] != staged_files[k] and k != "manifest.json"] == []
    kv = next(s for s in manifest["components"][0]["states"] if s["kind"] == "kv")
    assert kv["buckets"] == [int(BUCKET)]
    assert soliton("verify", out) == 0


def test_the_buckets_set_every_bucketed_entry_point_s_capacity(checkpoint):
    """Each entry point that has a KV capacity at each bucket, each head at its rows (its own and verify's)."""
    assert cli.bucket_shapes(str(checkpoint), [], [128, 256]) == [
        "decode=1,128", "decode=1,256", "prefill=64,128", "prefill=64,256", "verify=8,128", "verify=8,256",
        "head=1", "head=8"]


@pytest.mark.parametrize("argv, message", [
    (("--mode", "exact", "--calibration", "stats.safetensors"), "--calibration weights a lut4 mode's tables"),
    (("--head-shards", "0"), "--head-shards and --periods take a positive number"),
])
def test_options_are_checked_before_any_stage(checkpoint, planned, tmp_path, capsys, argv, message):
    work = tmp_path / "w"
    assert soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "-w", work, *argv) == 2
    assert message in capsys.readouterr().err and not work.exists() and not planned


def test_a_bundle_path_that_is_not_one_is_refused_first(checkpoint, planned, tmp_path, capsys):
    assert soliton("convert", checkpoint, "-o", tmp_path / "bundle", "-w", tmp_path / "w") == 2
    assert "ends in .soliton" in capsys.readouterr().err and not (tmp_path / "w").exists()


def test_the_buckets_take_positive_capacities(checkpoint, tmp_path, capsys):
    with pytest.raises(SystemExit):
        soliton("convert", checkpoint, "-o", tmp_path / "x.soliton", "--buckets", "0,128")
    assert "not a comma-separated list of positive KV capacities" in capsys.readouterr().err


def test_the_first_stage_that_fails_stops_the_conversion(tmp_path, planned, capsys):
    """A checkpoint its package refuses: author fails, nothing is traced, planned or packaged."""
    (tmp_path / "bad").mkdir()
    checkpoint = write_tiny(tmp_path / "bad", mx.bfloat16)
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"]["hidden_act"] = "gelu"
    (checkpoint / "config.json").write_text(json.dumps(config))
    work, out = tmp_path / "w", tmp_path / "bad.soliton"
    assert soliton("convert", checkpoint, "-o", out, "-w", work) == 1
    assert "guard hidden-act-silu" in capsys.readouterr().err
    assert not (work / "traced").exists() and not planned and not out.exists()


def test_a_failed_plan_writes_no_bundle(checkpoint, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "plan_residency", lambda coreml, out: 3)
    out = tmp_path / "tiny.soliton"
    assert soliton("convert", checkpoint, "-o", out, "-w", tmp_path / "w", "--buckets", BUCKET) == 3
    assert "planning the residency failed (status 3)" in capsys.readouterr().err and not out.exists()


def test_the_workspace_defaults_to_work_and_the_bundle_s_name(checkpoint, planned, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert soliton("convert", checkpoint, "-o", "q.soliton", "--buckets", BUCKET) == 0
    assert planned == [(pathlib.Path("work/q/lowered/coreml"), pathlib.Path("work/q/residency.json"))]
    assert (tmp_path / "work" / "q" / "authored" / "spec.json").is_file()


def no_driver():
    """Why the harness's planner cannot run here (it asks the bench driver for each function's plan), or None."""
    from soliton_harness import hardware
    try:
        path = hardware.driver_path()
    except hardware.HardwareError as exc:
        return str(exc)
    return None if path.exists() else f"no bench driver at {path}"


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_the_planner_runs_as_the_harness_s_command(checkpoint, staged, tmp_path):
    """The real planner, `soliton placement --plan-all` in a process of its own: the bundle records the residency it
    planned, every function wholly on the Neural Engine, as the stand-in assumed. Core ML only plans; nothing runs."""
    if reason := no_driver():
        pytest.skip(f"no plan here: {reason}")
    out = tmp_path / "tiny.soliton"
    assert soliton("convert", checkpoint, "-o", out, "-w", tmp_path / "w", "--buckets", BUCKET) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "converted"
    assert all(f["planned_residency"] == {"neural_engine": 1.0} for c in manifest["components"]
               for f in c["functions"])
    residency = json.loads((out / "reports" / "residency.json").read_text())
    assert residency["format"] == "soliton-residency" and residency == json.loads(
        (tmp_path / "w" / "residency.json").read_text())
