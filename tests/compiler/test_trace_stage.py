"""`soliton trace` (stage 2 of 02-workflow.md) on the tiny checkpoint: traced/ holds a verified IR module per entry
point and shape (block templates with an instance per block, the head alone), the weight index and the goldens; it
refuses a workspace whose authored spec is missing or stale, and its refusals end in a message."""
import argparse
import json
import pathlib

import jsonschema
import mlx.core as mx
import pytest
from mlx_lm.utils import load_model

from soliton import authoring, cli, ir
from soliton.lower import stage as lower_stage
from soliton.models.qwen3_5 import FAMILY
from soliton.models.qwen3_5.tests.configs import tiny_drafter, write_tiny, write_tiny_drafter
from soliton.trace import TraceError, replay, stage

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json").read_text())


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
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1") == 0
    traced = work / "traced"
    out = capsys.readouterr().out
    assert "decode S=1 T=128: linear × 3, full × 1" in out and f"wrote {traced}" in out
    names = sorted(p.name for p in (traced / "text").iterdir())
    assert names == ["decode@S1,T128.ir.json", "head@S1.ir.json", "prefill@S64,T128.ir.json"]
    assert sorted(p.name for p in work.iterdir()) == ["authored", "traced"]
    decode = ir.loads((traced / "text" / "decode@S1,T128.ir.json").read_text())
    assert ir.verify(decode) == []
    assert decode.metadata["trace"] == {"device": "gpu", "entry": "decode", "seq_len": 1, "capacity": 128,
                                        "spec_sha256": lower_stage.spec_digest(work), "replay": "passed"}
    jsonschema.validate(ir.to_dict(decode), SCHEMA)
    assert [(t.name, t.function, [i.name for i in t.instances]) for t in decode.templates] == [
        ("linear", "block_linear", ["layer0", "layer1", "layer2"]), ("full", "block_full", ["layer3"])]
    assert {s.name for s in decode.states} == {"conv[0]", "conv[1]", "conv[2]", "recurrent[0]", "recurrent[1]",
                                               "recurrent[2]", "kv_k[3]", "kv_v[3]"}
    kv = next(s for s in decode.states if s.name == "kv_k[3]")
    assert (kv.kind, kv.shape[2], kv.capacity, kv.update) == ("kv", 128, "bucketed", "positional")
    store = ir.WeightStore(checkpoint)
    assert all(w.content_hash == store.content_hash(w.path) for w in decode.weights)
    head = ir.loads((traced / "text" / "head@S1.ir.json").read_text())
    assert [f.name for f in head.functions] == ["head"] and {w.path for w in head.weights} == {
        "language_model.model.norm.weight", "language_model.lm_head.weight"}
    assert head.metadata["trace"] == {"device": "gpu", "entry": "head", "seq_len": 1, "capacity": None,
                                      "spec_sha256": lower_stage.spec_digest(work), "replay": "passed"}
    index = json.loads((traced / "weights.index.json").read_text())
    lm_head = index["language_model.lm_head.weight"]
    assert lm_head["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    assert sorted(lm_head["tensors"]) == ["language_model.lm_head.biases", "language_model.lm_head.scales",
                                          "language_model.lm_head.weight"]
    goldens = json.loads((traced / "goldens" / "histograms.json").read_text())
    assert goldens["decode@S1,T128"]["linear"]["soliton.gated_delta"] == 1
    assert goldens["head@S1"]["head"] == {"QuantizedMatmul": 1, "RMSNorm": 1}


def test_a_new_trace_replaces_the_old_one_whole(checkpoint, tmp_path, capsys):
    """traced/ holds one run's files: a second run with fewer shapes leaves none of the first's, and a failing run
    leaves the last good one as it was."""
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,32", "--shape", "head=1") == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,16") == 0
    traced = work / "traced"
    assert sorted(p.name for p in (traced / "text").iterdir()) == ["decode@S1,T16.ir.json"]
    assert "language_model.lm_head.weight" not in json.loads((traced / "weights.index.json").read_text())
    assert list(json.loads((traced / "goldens" / "histograms.json").read_text())) == ["decode@S1,T16"]
    before = {p: p.read_bytes() for p in traced.rglob("*") if p.is_file()}
    (work / "authored" / "spec.json").write_text("{}")
    assert run("trace", checkpoint, "-w", work, "--shape", "head=1") == 1
    assert {p: p.read_bytes() for p in traced.rglob("*") if p.is_file()} == before
    assert sorted(p.name for p in work.iterdir()) == ["authored", "traced"]


def test_layers_quantized_unlike_the_config_s_default_keep_their_settings(tmp_path, capsys):
    """lm_head and every down projection stored at 8 bits, config.json saying only 4: each weight is recorded with
    the settings mlx-lm's loader infers for it, as the traced op reads it."""
    eight = {"group_size": 64, "bits": 8}
    (tmp_path / "mixed").mkdir()
    d = write_tiny(tmp_path / "mixed", mx.bfloat16, predicate=lambda path, m: eight if path.endswith(
        ("down_proj", "lm_head")) else hasattr(m, "to_quantized"))
    work = tmp_path / "work"
    assert run("author", d, "-w", work) == 0
    assert run("trace", d, "-w", work, "--shape", "decode=1,32", "--shape", "head=1") == 0
    decode = ir.loads((work / "traced" / "text" / "decode@S1,T32.ir.json").read_text())
    bits = {w.path: w.source_format["bits"] for w in decode.weights if w.source_format["kind"] == "affine"}
    assert bits["language_model.model.layers.0.mlp.down_proj.weight"] == 8
    assert bits["language_model.model.layers.0.mlp.up_proj.weight"] == 4
    index = json.loads((work / "traced" / "weights.index.json").read_text())
    assert index["language_model.lm_head.weight"]["format"]["bits"] == 8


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
    """The head at its own row and at verify's eight, whose program gives logits for every row (ADR-042)."""
    assert stage.shapes_of(authoring.author(checkpoint)) == [("decode", 1, 8192), ("prefill", 64, 8192),
                                                             ("verify", 8, 8192), ("head", 1, None), ("head", 8, None)]


def test_buckets_replace_every_bucketed_entry_point_s_capacity(checkpoint):
    """--buckets (soliton convert's, the M1 contract's): each entry point that has a KV capacity at each bucket, sorted
    and distinct, the head at its rows as before."""
    assert stage.shapes_of(authoring.author(checkpoint), [256, 128, 128]) == [
        ("decode", 1, 128), ("decode", 1, 256), ("prefill", 64, 128), ("prefill", 64, 256), ("verify", 8, 128),
        ("verify", 8, 256), ("head", 1, None), ("head", 8, None)]


def test_the_trace_command_traces_at_the_buckets_given(checkpoint, tmp_path, capsys):
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--buckets", "128", "--no-check") == 0
    assert sorted(p.name for p in (work / "traced" / "text").glob("*.ir.json")) == [
        "decode@S1,T128.ir.json", "head@S1.ir.json", "head@S8.ir.json", "prefill@S64,T128.ir.json",
        "verify@S8,T128.ir.json"]
    for path in (work / "traced" / "text").glob("*.ir.json"):         # each module says its trace was not replayed
        module = ir.loads(path.read_text())
        assert module.metadata["trace"]["replay"] == "skipped", path.name
        assert module.metadata["trace"]["spec_sha256"] == lower_stage.spec_digest(work)
        jsonschema.validate(ir.to_dict(module), SCHEMA)
    assert run("trace", checkpoint, "-w", work, "--buckets", "128", "--shape", "head=1") == 1
    assert "give the shapes or the buckets to trace at, not both" in capsys.readouterr().err


def test_a_spec_without_verify_traces_the_head_at_one_row(checkpoint):
    spec = authoring.author(checkpoint)
    text = spec.component("text")
    text.entry_points = [e for e in text.entry_points if e.name != "verify"]
    assert stage.shapes_of(spec) == [("decode", 1, 8192), ("prefill", 64, 8192), ("head", 1, None)]
    with pytest.raises(ValueError, match="the head takes S = 1 rows per call"):
        stage.check_shapes(spec, [("head", 8, None)])


@pytest.mark.parametrize("shape, message", [
    ("bogus=1,32", "bogus is not an entry point of qwen3_5's text component"),
    ("prefill=16,32", "prefill takes S = 64 new tokens per call, not 16"),
    ("verify=4,32", "verify takes S = 8 new tokens per call, not 4"),
    ("head=4", "the head takes S = 1 or 8 rows per call (its own and each verify entry point's), not 4"),
    ("decode=1", "decode needs a KV capacity T of at least S = 1"),
    ("verify=8", "verify needs a KV capacity T of at least S = 8"),
    ("prefill=64,32", "prefill needs a KV capacity T of at least S = 64"),
    ("head=1,32", "head has no KV capacity; give it as head=1"),
])
def test_shapes_are_checked_against_the_spec(checkpoint, tmp_path, capsys, shape, message):
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", shape) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["decode", "decode=0", "decode=1,2,3", "=1", "decode=x"])
def test_shapes_are_checked(bad):
    with pytest.raises(SystemExit):
        run("trace", "x", "-w", "w", "--shape", bad)


@pytest.fixture(scope="module")
def tiny_traced(checkpoint):
    """The tiny checkpoint's model, spec and dtypes, its prefill stack (S = 64, T = 128) and its head."""
    model = load_model(checkpoint, lazy=True)[0]
    spec = authoring.author(checkpoint)
    weights = stage.Weights(ir.WeightStore(checkpoint))
    with FAMILY.patched():
        types = FAMILY.tracing.types(model)
        stack, _ = stage.trace_stack(model, FAMILY, spec, 64, 128, weights, types, entry="prefill")
        head, _ = stage.trace_head(model, FAMILY, spec, 1, weights, types)
    return model, spec, types, stack, head


def upcast(xs, a):
    """The head's projection replayed in float32: the same values as MLX's bfloat16, another dtype."""
    w, scales, biases = xs[1]
    return [mx.quantized_matmul(xs[0], w, scales, biases, transpose=True, group_size=a["group_size"],
                                bits=a["bits"]).astype(mx.float32)]


@pytest.mark.parametrize("kind, op, wrong", [
    ("linear", "mlx.Less", lambda xs, a: [mx.less_equal(*xs)]),     # only a partial chunk tells them apart
    ("full", "mlx.RoPE", lambda xs, a: [mx.fast.rope(xs[0], a["dims"], traditional=a["traditional"], base=a["base"],
                                                     scale=a["scale"], offset=0)]),    # only a later position tells
    ("head", "mlx.QuantizedMatmul", upcast),                         # only the dtype tells
])
def test_the_replay_check_catches_a_wrong_replay(tiny_traced, monkeypatch, kind, op, wrong):
    """The stage's check runs at another position and length besides the examples', and compares dtypes."""
    model, spec, types, stack, head = tiny_traced
    with FAMILY.patched():
        if kind == "head":
            module, name, step = head, "head", FAMILY.tracing.head_step(model, 1, types)
        else:
            block = next(b for b in FAMILY.tracing.blocks(model) if b.kind == kind)
            module, name, step = stack, f"block_{kind}", FAMILY.tracing.block_step(block, 64, 128, types)
        weights = stage.model_weights(model, module)
        stage.check_replay(module, step, name, weights, "gpu", mx.random.key(0))
        monkeypatch.setitem(replay.OPS, op, wrong)
        with pytest.raises(TraceError, match="replays unlike the MLX run"):
            stage.check_replay(module, step, name, weights, "gpu", mx.random.key(0))


def test_mlx_s_own_refusals_name_the_block(tiny_traced, checkpoint):
    """Without the no-contiguous override, MLX cannot export mlx-lm's conv window: the error names the block."""
    model, spec, types, _, _ = tiny_traced
    pure_ops = FAMILY.overrides[0]
    with authoring.installed(pure_ops, *(m.override() for m in FAMILY.markers)), pytest.raises(
            TraceError, match=r"qwen3_5 block 0 \(language_model.model.layers.0\): .*Contiguous"):
        stage.trace_stack(model, FAMILY, spec, 1, 32, stage.Weights(ir.WeightStore(checkpoint)), types)


@pytest.fixture(scope="module")
def drafter(tmp_path_factory):
    """A drafter checkpoint of the tiny bfloat16 checkpoint's MTP head."""
    return write_tiny_drafter(tmp_path_factory.mktemp("drafter"), dtype=mx.bfloat16)


DRAFTED = ["--shape", "mtp.prefill=64,128", "--shape", "mtp.extend=8,128", "--shape", "mtp.draft=1,128",
           "--shape", "mtp.head=1", "--shape", "mtp.head=8"]


def test_a_component_from_a_checkpoint_of_its_own_traces_into_its_own_directory(checkpoint, drafter, tmp_path,
                                                                                capsys):
    """`soliton trace` finds the drafter checkpoint from the authored spec: traced/mtp/ holds its block at each entry
    point and its bare head at one row and eight, each naming its component; their weights are the drafter's under
    `mtp.` and the main model's final norm and LM head, the index naming the drafter's; every module replays MLX."""
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work, "--component", f"mtp={drafter}") == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", *DRAFTED) == 0
    out = capsys.readouterr().out
    assert "mtp.extend S=8 T=128: mtp × 1" in out and "mtp.head S=8: head, 1 ops" in out
    traced = work / "traced"
    assert sorted(p.name for p in (traced / "mtp").iterdir()) == [
        "draft@S1,T128.ir.json", "extend@S8,T128.ir.json", "head@S1.ir.json", "head@S8.ir.json",
        "prefill@S64,T128.ir.json"]
    assert sorted(p.name for p in (traced / "text").iterdir()) == ["decode@S1,T128.ir.json"]
    extend = ir.loads((traced / "mtp" / "extend@S8,T128.ir.json").read_text())
    assert ir.verify(extend) == []
    jsonschema.validate(ir.to_dict(extend), SCHEMA)
    assert extend.metadata["trace"] == {"device": "gpu", "entry": "extend", "seq_len": 8, "capacity": 128,
                                        "component": "mtp", "spec_sha256": lower_stage.spec_digest(work),
                                        "replay": "passed"}
    assert [(t.name, t.function, [i.name for i in t.instances]) for t in extend.templates] == [
        ("mtp", "block_mtp", ["layer0"])]
    assert [p.role for p in extend.function("block_mtp").args] == ["embeddings", "hidden", "position", "mask", "kv_k",
                                                                  "kv_v"]
    assert {s.name for s in extend.states} == {"kv_k[0]", "kv_v[0]"}
    paths = {w.path for w in extend.weights}
    assert "language_model.model.norm.weight" in paths and "mtp.fc.weight" in paths and len(paths) == 16
    drafted = ir.WeightStore(drafter)
    assert all(w.content_hash == drafted.content_hash(w.path.removeprefix("mtp.")) for w in extend.weights
               if w.path.startswith("mtp."))
    head = ir.loads((traced / "mtp" / "head@S8.ir.json").read_text())
    assert {w.path for w in head.weights} == {"language_model.lm_head.weight"}
    assert head.metadata["trace"]["component"] == "mtp"
    index = json.loads((traced / "weights.index.json").read_text())
    assert index["mtp.fc.weight"]["component"] == "mtp" and "component" not in index["language_model.lm_head.weight"]
    assert index["mtp.fc.weight"]["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    goldens = json.loads((traced / "goldens" / "histograms.json").read_text())
    assert goldens["mtp.draft@S1,T128"]["mtp"]["RMSNorm"] == 7 and goldens["mtp.extend@S8,T128"]["mtp"]["RMSNorm"] == 8
    assert json.loads((traced / "checks.json").read_text()) == {"replay": "passed"}


def test_the_default_shapes_take_every_component(checkpoint, drafter):
    spec = authoring.author(checkpoint, components={"mtp": drafter})
    assert stage.shapes_of(spec)[5:] == [("mtp.prefill", 64, 8192), ("mtp.extend", 8, 8192), ("mtp.draft", 1, 8192),
                                         ("mtp.head", 1, None), ("mtp.head", 8, None)]


@pytest.mark.parametrize("shape, message", [
    ("mtp.verify=8,32", "verify is not an entry point of qwen3_5's mtp component"),
    ("mtp.extend=4,32", "extend takes S = 8 new tokens per call, not 4"),
    ("mtp.head=4", "the head takes S = 1 or 8 rows per call (its own and each extend entry point's), not 4"),
    ("vision.decode=1,32", "qwen3_5's spec has no component vision"),
])
def test_a_components_shapes_are_checked_against_its_spec(checkpoint, drafter, tmp_path, capsys, shape, message):
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work, "--component", f"mtp={drafter}") == 0
    assert run("trace", checkpoint, "-w", work, "--shape", shape) == 1
    assert message in capsys.readouterr().err


def test_a_spec_authored_with_other_verify_rows_is_traced_and_lowered_at_them(checkpoint, drafter, tmp_path, capsys):
    """The stages after the author stage take the rows from the authored spec, with no option of their own: 4 rows for
    the text's verify, the drafter's extend and their heads, and no 8; the modules lower and pass the verifier."""
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work, "--component", f"mtp={drafter}", "--verify-rows", "4") == 0
    spec = authoring.author(checkpoint, components={"mtp": drafter}, verify=4)
    assert [s[:2] for s in stage.shapes_of(spec)] == [
        ("decode", 1), ("prefill", 64), ("verify", 4), ("head", 1), ("head", 4), ("mtp.prefill", 64),
        ("mtp.extend", 4), ("mtp.draft", 1), ("mtp.head", 1), ("mtp.head", 4)]
    assert run("trace", checkpoint, "-w", work, "--shape", "verify=8,32") == 1
    assert "verify takes S = 4 new tokens per call, not 8" in capsys.readouterr().err
    shapes = ("verify=4,32", "head=4", "mtp.extend=4,32", "mtp.head=4")
    assert run("trace", checkpoint, "-w", work, *(a for s in shapes for a in ("--shape", s))) == 0
    for path in ("text/verify@S4,T32", "text/head@S4", "mtp/extend@S4,T32", "mtp/head@S4"):
        module = ir.loads((work / "traced" / f"{path}.ir.json").read_text())
        assert module.metadata["trace"]["seq_len"] == 4 and ir.verify(lower_stage.lower_module(module, "exact")) == []
    assert set(cli.weight_store(work).tensors) == set(cli.weight_store(work, checkpoint).tensors)


def test_trace_needs_the_components_the_spec_was_authored_with(checkpoint, drafter, tmp_path):
    work = tmp_path / "work"
    authoring.write_authored(checkpoint, work, components={"mtp": drafter})
    with pytest.raises(ValueError, match=r"with the components given: none\): re-run soliton author"):
        stage.trace(checkpoint, work, [("decode", 1, 32)])


def test_a_drafter_quantized_unlike_the_text_keeps_its_own_settings(checkpoint, tmp_path):
    """An 8-bit drafter in groups of 32 beside the 4-bit text in groups of 64 (the guards take any MLX affine setting
    for it): its weights trace with its own settings, as the index records them, the text's with the text's, and the
    drafter's extend lowers and passes the verifier."""
    config = tiny_drafter()
    config["quantization"] = config["quantization_config"] = {"group_size": 32, "bits": 8, "mode": "affine"}
    (tmp_path / "drafter").mkdir()
    drafter = write_tiny_drafter(tmp_path / "drafter", config, dtype=mx.bfloat16)
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work, "--component", f"mtp={drafter}") == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "mtp.extend=8,32", "--shape", "head=1") == 0
    extend = ir.loads((work / "traced" / "mtp" / "extend@S8,T32.ir.json").read_text())
    formats = {w.path: w.source_format for w in extend.weights}
    assert formats["mtp.fc.weight"] == {"kind": "affine", "bits": 8, "group_size": 32}
    assert all(f == {"kind": "affine", "bits": 8, "group_size": 32} for p, f in formats.items()
               if p.startswith("mtp.") and f["kind"] == "affine")
    index = json.loads((work / "traced" / "weights.index.json").read_text())
    assert index["mtp.layers.0.mlp.down_proj.weight"]["format"]["bits"] == 8
    assert index["language_model.lm_head.weight"]["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    assert ir.verify(lower_stage.lower_module(extend, "exact")) == []


def test_a_component_without_a_trace_plan_is_refused(checkpoint, drafter, tmp_path, monkeypatch):
    """A component the package declares without a trace plan, or one that is no ExtraComponent at all, has no plan;
    the trace stage refuses to trace it."""
    import dataclasses

    from soliton.models.qwen3_5 import MTP

    assert stage.plan_of(FAMILY, "vision") is None and stage.plan_of(FAMILY, "mtp") is not None
    work = tmp_path / "work"
    authoring.write_authored(checkpoint, work, components={"mtp": drafter})
    monkeypatch.setitem(FAMILY.components, "mtp", dataclasses.replace(MTP, tracing=None))
    with pytest.raises(TraceError, match="the qwen3_5 model package has no trace plan for mtp"):
        stage.trace(checkpoint, work, [("decode", 1, 32)], components={"mtp": drafter})
