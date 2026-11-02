"""P10 `partition`: the step program against the blocks run one after another (exact) at decode and prefill, in both
fidelity modes; segments by schedule period, each holding only device work; host work computed once per step."""
import json
import pathlib
from collections import Counter

import jsonschema
import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, layout, partition
from soliton.lower import weights as P5


def lowered(module, mode="fp16"):
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else run(module)
    return module


def inputs(module, rng):
    """{role or state name: array}: the hidden rows, the position and real length, and every state."""
    f = next(f for f in module.functions if f.entry == "block")
    hidden = next(f.value_map()[p.value] for p in f.args if p.role == "hidden")
    out = {"hidden": (rng.standard_normal(hidden.shape) * 0.5).astype(np.float32),
           "position": np.array(5, np.int32), "lengths": np.array([13], np.int32)}
    out.update({s.name: (rng.standard_normal(s.shape) * 0.5).astype(np.float32) for s in module.states})
    return out


def run_blocks(module, data, weights):
    """The stack's blocks one after another: the hidden result and every next state, by state name."""
    order = sorted(((int(i.name.removeprefix("layer")), t) for t in module.templates for i in t.instances),
                   key=lambda b: b[0])
    h, states = data["hidden"], {}
    for L, t in order:
        f = module.function(t.function)
        args = {p.value: h if p.role == "hidden" else data[p.role] if p.state is None else
                data[f"{p.state.split('[')[0]}[{L}]"] for p in f.args}
        out = interp.run(module, f.name, args, weights, instance=f"layer{L}")
        h = out[next(p.value for p in f.results if p.role == "hidden_out")]
        states.update({f"{p.state.split('[')[0]}[{L}]": out[p.value] for p in f.results if p.state is not None})
    return h, states


def store(traced, entry):
    return traced["store" + entry[entry.index("/"):] if "/" in entry else "store"]


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry", ["decode/deep", "prefill/deep", "decode", "prefill", "decode/bf16", "prefill/bf16"])
def test_the_step_program_runs_the_blocks_exactly(traced, entry, mode):
    before = lowered(traced[entry][0], mode)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, store(traced, entry))
    data = inputs(before, np.random.default_rng(0))
    want_h, want_states = run_blocks(before, data, weights)
    program = after.function(entry.split("/")[0])
    got = interp.run(after, program.name, {p.value: data[p.state or p.role] for p in program.args}, weights)
    np.testing.assert_array_equal(got[next(p.value for p in program.results if p.role == "hidden_out")], want_h)
    states = {p.state: got[p.value] for p in program.results if p.state is not None}
    assert states.keys() == want_states.keys()
    for name, want in want_states.items():
        np.testing.assert_array_equal(states[name], want, err_msg=name)


@pytest.mark.parametrize("entry", ["decode/deep", "prefill/deep"])
def test_segments_follow_the_schedule_and_hold_only_device_work(traced, entry):
    """Two schedule periods give two instances of one 4-block segment; the program computes the RoPE tables, the
    mask and each row mask and selection once, stores each block's K and V after its segment's call, and calls each
    segment for its instance, whose bindings are its blocks' weights."""
    before = lowered(traced[entry][0])
    after = partition.run(before)
    (template,) = after.templates
    assert [i.name for i in template.instances] == ["segment0", "segment1"]
    seg = after.function(template.function)
    assert not [op.kind for op in seg.ops if op.kind.startswith("host.")]
    program = after.function(entry.split("/")[0])
    kinds = Counter(op.kind for op in program.ops)
    assert kinds["host.predict"] == 2 and kinds["host.kv_store"] == 4, kinds
    assert kinds["host.rope_tables"] == 1 and kinds["host.make_mask"] == 1, kinds
    if entry.startswith("prefill"):
        assert kinds["host.conv_select"] == 1 and kinds["host.row_mask"] == 1, kinds     # P3's and P8b's: fp32
    layers = {i.name: i.bindings for t in before.templates for i in t.instances}
    for s, inst in enumerate(template.instances):
        for slot, weight in inst.bindings.items():
            j, name = slot.split(":", 1)
            assert layers[f"layer{4 * s + int(j[1:])}"][name] == weight
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    jsonschema.validate(ir.to_dict(after), schema)


def test_host_inputs_of_one_kind_are_numbered(traced):
    """A bfloat16 model's prefill reads two row masks: P3's in bfloat16 for the rows, P8b's in float32 for the gates."""
    after = partition.run(lowered(traced["prefill/bf16"][0]))
    roles = [p.role for p in after.function("segment").args if p.state is None]
    assert len(roles) == len(set(roles)) and {"row_mask", "row_mask_1"} <= set(roles), roles
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    jsonschema.validate(ir.to_dict(after), schema)                     # roles are names: no dots


def test_two_periods_per_segment_make_one_call(traced):
    after = partition.run(lowered(traced["decode/deep"][0]), periods=2)
    (template,) = after.templates
    assert [i.name for i in template.instances] == ["segment0"]
    assert Counter(op.kind for op in after.function("decode").ops)["host.predict"] == 1


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("shards", [1, 4, 3])
@pytest.mark.parametrize("entry", ["head", "head/bf16"])
def test_the_head_program_merges_its_shards_exactly(traced, entry, shards, mode):
    """P6 lowers the logits' projection in row shards, and P10 makes each a function: the head program's (S, V)
    logits equal the unsharded head's, for an even split, an uneven one (1024 rows in 3) and one shard."""
    module = traced[entry][0]
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else layout.run(module, head_shards=shards) if run is layout.run \
            else run(module)
    after = partition.run(module)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    assert [f.name for f in after.functions] == ["head", *(f"head_shard_{j}" for j in range(shards))]
    reference = lowered(traced[entry][0], mode)
    weights = P5.bind(reference, store(traced, entry))
    f = reference.function("head")
    x = (np.random.default_rng(3).standard_normal(f.value_map()[f.args[0].value].shape) * 0.5).astype(np.float32)
    want = interp.run(reference, "head", {f.args[0].value: x}, weights)[f.results[0].value]
    program = after.function("head")
    got = interp.run(after, "head", {program.args[0].value: x}, weights)[program.results[0].value]
    np.testing.assert_array_equal(got, want.reshape(got.shape))
    for j in range(shards):
        rows = {v.const["rows"][1] - v.const["rows"][0] for v in after.function(f"head_shard_{j}").values
                if v.const and "rows" in v.const}
        assert len(rows) == (shards > 1), rows
