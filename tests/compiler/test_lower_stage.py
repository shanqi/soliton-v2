"""`soliton lower` (stage 3's IR half in 02-workflow.md) on the tiny checkpoint: lowered/text/ holds, per traced module,
the step program and the functions it calls, each passing the verifier with its Neural Engine rules; a new run
replaces the old output whole, and a workspace with nothing traced is refused with a message."""
import argparse
import json
import pathlib
from collections import Counter

import jsonschema
import mlx.core as mx
import pytest

from soliton import cli, ir
from soliton.models.qwen3_5.tests.configs import write_tiny

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json").read_text())


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_trace(subparsers)
    cli.add_lower(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


@pytest.fixture(scope="module")
def traced_work(tmp_path_factory):
    checkpoint = write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)
    work = tmp_path_factory.mktemp("work") / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1", "--no-check") == 0
    return work


@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_lower_writes_a_verified_program_per_traced_module(traced_work, mode, capsys):
    assert run("lower", traced_work, "--mode", mode, "--head-shards", "4") == 0
    out = capsys.readouterr().out
    lowered = traced_work / "lowered" / "text"
    assert sorted(p.name for p in lowered.iterdir()) == ["decode@S1,T128.ir.json", "head@S1.ir.json",
                                                         "prefill@S64,T128.ir.json"]
    assert "decode@S1,T128: program decode: 1 calls (segment × 1" in out and "head@S1: program head: 4 calls" in out
    for path in lowered.iterdir():
        module = ir.loads(path.read_text())
        assert ir.verify(module) == [], path.name
        jsonschema.validate(ir.to_dict(module), SCHEMA)
        program = module.functions[0]
        assert program.regions[0].device == "host" and all(f.regions[0].device == "ne" for f in module.functions[1:])
    decode = ir.loads((lowered / "decode@S1,T128.ir.json").read_text())
    kinds = Counter(op.kind for f in decode.functions[1:] for op in f.ops)
    assert ("ne.grouped_conv1x1" in kinds) == (mode == "exact")
    assert sorted(p.name for p in traced_work.iterdir()) == ["authored", "lowered", "traced"]


def test_lower_takes_entry_points_at_several_kv_capacities(tmp_path, capsys):
    """Each KV capacity has KV buffers of its own shape; the DeltaNet states, one buffer for all, still agree."""
    (tmp_path / "tiny").mkdir()
    checkpoint = write_tiny(tmp_path / "tiny", mx.bfloat16)
    work = tmp_path / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "decode=1,256",
               "--shape", "prefill=64,128", "--no-check") == 0
    assert run("lower", work) == 0, capsys.readouterr().err
    assert sorted(p.name for p in (work / "lowered" / "text").iterdir()) == [
        "decode@S1,T128.ir.json", "decode@S1,T256.ir.json", "prefill@S64,T128.ir.json"]


def test_lower_needs_the_traced_modules(tmp_path, capsys):
    assert run("lower", tmp_path / "empty") == 1
    assert "run soliton trace first" in capsys.readouterr().err


def test_lower_refuses_a_count_that_is_not_positive(traced_work, capsys):
    assert run("lower", traced_work, "--head-shards", "0") == 2
    assert "positive" in capsys.readouterr().err
