"""`soliton trace` (stage 2 of 02-workflow.md) on the tiny checkpoint: traced/ holds a verified IR module per entry
point and shape (block templates with an instance per block, the head alone), the weight index and the goldens; it
refuses a workspace whose authored spec is missing or stale, and its refusals end in a message."""
import argparse
import json

import mlx.core as mx
import pytest

from soliton import authoring, cli, ir
from soliton.models.qwen3_5.tests.configs import write_tiny
from soliton.trace import stage


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_trace(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)


def test_trace_writes_the_stage_two_artifacts(checkpoint, tmp_path, capsys):
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,32", "--shape", "prefill=16,32",
               "--shape", "head=1") == 0
    traced = work / "traced"
    out = capsys.readouterr().out
    assert "decode S=1 T=32: linear × 3, full × 1" in out and f"wrote {traced}" in out
    names = sorted(p.name for p in (traced / "text").iterdir())
    assert names == ["decode@S1,T32.ir.json", "head@S1.ir.json", "prefill@S16,T32.ir.json"]
    decode = ir.loads((traced / "text" / "decode@S1,T32.ir.json").read_text())
    assert ir.verify(decode) == []
    assert [(t.name, t.function, [i.name for i in t.instances]) for t in decode.templates] == [
        ("linear", "block_linear", ["layer0", "layer1", "layer2"]), ("full", "block_full", ["layer3"])]
    assert {s.name for s in decode.states} == {"conv[0]", "conv[1]", "conv[2]", "recurrent[0]", "recurrent[1]",
                                               "recurrent[2]", "kv_k[3]", "kv_v[3]"}
    kv = next(s for s in decode.states if s.name == "kv_k[3]")
    assert (kv.kind, kv.shape[2], kv.capacity, kv.update) == ("kv", 32, "bucketed", "positional")
    store = ir.WeightStore(checkpoint)
    assert all(w.content_hash == store.content_hash(w.path) for w in decode.weights)
    head = ir.loads((traced / "text" / "head@S1.ir.json").read_text())
    assert [f.name for f in head.functions] == ["head"] and {w.path for w in head.weights} == {
        "language_model.model.norm.weight", "language_model.lm_head.weight"}
    index = json.loads((traced / "weights.index.json").read_text())
    lm_head = index["language_model.lm_head.weight"]
    assert lm_head["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    assert sorted(lm_head["tensors"]) == ["language_model.lm_head.biases", "language_model.lm_head.scales",
                                          "language_model.lm_head.weight"]
    goldens = json.loads((traced / "goldens" / "histograms.json").read_text())
    assert goldens["decode@S1,T32"]["linear"]["soliton.gated_delta"] == 1
    assert goldens["head@S1"]["head"] == {"QuantizedMatmul": 1, "RMSNorm": 1}


def test_trace_needs_the_authored_spec(checkpoint, tmp_path, capsys):
    work = tmp_path / "work"
    assert run("trace", checkpoint, "-w", work, "--shape", "head=1") == 1
    assert "run soliton author first" in capsys.readouterr().err
    (work / "authored").mkdir(parents=True)
    spec = authoring.author(checkpoint)
    spec.fidelity_modes = ["fp16"]
    (work / "authored" / "spec.json").write_text(spec.dumps())
    assert run("trace", checkpoint, "-w", work, "--shape", "head=1") == 1
    assert "re-run soliton author" in capsys.readouterr().err


def test_the_spec_s_entry_points_and_buckets_are_the_default_shapes(checkpoint):
    assert stage.shapes_of(authoring.author(checkpoint)) == [("decode", 1, 8192), ("prefill", 64, 8192),
                                                             ("head", 1, None)]


@pytest.mark.parametrize("bad", ["decode", "decode=0", "decode=1,2,3", "=1", "decode=x"])
def test_shapes_are_checked(bad):
    with pytest.raises(SystemExit):
        run("trace", "x", "-w", "w", "--shape", bad)
