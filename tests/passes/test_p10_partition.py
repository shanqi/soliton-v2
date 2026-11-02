"""P10 `partition`: the step program against the blocks run one after another (exact) at decode and prefill, in both
fidelity modes; segments by schedule period, each holding only device work; host work computed once per step."""
import json
import pathlib
from collections import Counter

import jsonschema
import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, canonicalize, hoist, layout, partition, raising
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


SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json").read_text())


def distinct(weights, seed=0):
    """The weights with each dense one moved by its own noise: the tiny model's norms and dt_bias are equal in every
    layer, so a weight bound to the wrong block would otherwise go unseen."""
    rng = np.random.default_rng(seed)
    return {w: x if isinstance(x, tuple) else (np.asarray(x, np.float32) * (1 + 0.05 * rng.standard_normal(
        np.shape(x)))).astype(np.float32) for w, x in sorted(weights.items())}


def assert_runs_the_blocks(before, after, weights, entry):
    data = inputs(before, np.random.default_rng(0))
    want_h, want_states = run_blocks(before, data, weights)
    program = after.function(entry)
    got = interp.run(after, program.name, {p.value: data[p.state or p.role] for p in program.args}, weights)
    np.testing.assert_array_equal(got[next(p.value for p in program.results if p.role == "hidden_out")], want_h)
    states = {p.state: got[p.value] for p in program.results if p.state is not None}
    assert states.keys() == want_states.keys()
    for name, want in want_states.items():
        np.testing.assert_array_equal(states[name], want, err_msg=name)


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry, periods", [("decode/deep", 1), ("prefill/deep", 1), ("decode/deep", 2),
                                            ("prefill/deep", 2), ("decode", 1), ("prefill", 1), ("decode/bf16", 1),
                                            ("prefill/bf16", 1), ("decode/hd256", 1), ("prefill/hd256", 1),
                                            ("decode/gdn", 1), ("prefill/gdn", 1), ("prefill/mixed", 1)])
def test_the_step_program_runs_the_blocks_exactly(traced, entry, periods, mode):
    """Bit for bit, each block's weights moved apart from the others', and the module valid against the format's
    schema; its calls are consecutive, the host's work after them."""
    before = lowered(traced[entry][0], mode)
    after = partition.run(before, periods)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    jsonschema.validate(ir.to_dict(after), SCHEMA)
    assert_runs_the_blocks(before, after, distinct(P5.bind(before, store(traced, entry))), entry.split("/")[0])
    kinds = [op.kind for op in after.functions[0].ops]
    calls = [i for i, k in enumerate(kinds) if k == "host.predict"]
    assert calls == list(range(calls[0], calls[0] + len(calls))), kinds
    for f in after.functions[1:]:
        assert len({p.role for p in f.results if p.state is None}) == len([p for p in f.results if p.state is None])


def _truncated(module, n):
    """The stack's first n blocks."""
    keep = {f"layer{i}" for i in range(n)}
    templates = [ir.Template(t.name, t.structural_hash, t.function, t.weight_slots,
                             [i for i in t.instances if i.name in keep]) for t in module.templates]
    templates = [t for t in templates if t.instances]
    functions = [f for f in module.functions if f.name in {t.function for t in templates}]
    states = [s for s in module.states if int(s.name.split("[")[1].rstrip("]")) < n]
    return ir.Module(module.stage, module.metadata, functions, module.weights, states, templates)


@pytest.mark.parametrize("entry", ["decode/deep", "prefill/deep"])
def test_a_schedule_with_a_tail_takes_a_second_segment(traced, entry):
    """Six blocks of the period-4 schedule: one 4-block segment and a 2-block one, each a template of its own."""
    before = _truncated(lowered(traced[entry][0]), 6)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    assert sorted((t.name, len(t.weight_slots) > 0, [i.name for i in t.instances]) for t in after.templates) == [
        ("segment0", True, ["segment0"]), ("segment1", True, ["segment1"])]
    assert_runs_the_blocks(before, after, distinct(P5.bind(before, store(traced, entry))), entry.split("/")[0])


def _stack(block, weights=(), states=(), slots=()):
    """A synthetic stack of two blocks of one template: block(L) makes the function (written for block 0)."""
    f = block
    refs = [ir.WeightRef(w, w, shape, {"kind": "fp32"}, "fp16", "sha256:" + "0" * 64) for w, shape in weights]
    template = ir.Template("blk", "sha256:" + "1" * 64, f.name, list(slots),
                           [ir.Instance(f"layer{L}", {slot: f"{slot}{L}" for slot in slots}) for L in (0, 1)])
    return ir.Module("lowered", {}, [f], refs, list(states), [template])


def test_a_host_op_over_a_blocks_own_state_is_computed_for_each_block():
    """A host op reading the block's KV cache, whose result the device reads: never shared between blocks."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("pos", (), "int32"),
              ir.Value("kv", (1, 4, 1, 8), "fp32", "bc1s"), ir.Value("zeros", (1, 4, 1, 1), "fp32", const={
                  "inline": [[[[0.0]]] * 4]}), ir.Value("stored", (1, 4, 1, 8), "fp32", "bc1s"),
              ir.Value("sum", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "host.kv_store", ["kv", "zeros", "pos"], ["stored"]),
           ir.Op("op1", "ne.reduce_sum", ["stored"], ["sum"], {"axes": [3], "keep_dims": True}),
           ir.Op("op2", "ne.add", ["h", "sum"], ["out"])]
    f = ir.Function("block_t", "block", [ir.Port("h", "hidden"), ir.Port("pos", "position"),
                                         ir.Port("kv", "kv_k", "kv_k[0]")],
                    [ir.Port("out", "hidden_out"), ir.Port("stored", "kv_k_out", "kv_k[0]")], ["kv_k[0]"], values, ops)
    states = [ir.StateDecl(f"kv_k[{L}]", "kv", (1, 4, 1, 8), "fp32", "bucketed", "positional") for L in (0, 1)]
    before = _stack(f, states=states)
    assert ir.verify(before) == [], ir.verify(before)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)
    assert [op.kind for op in after.function("decode").ops].count("host.kv_store") == 2
    assert_runs_the_blocks(before, after, {}, "decode")


def test_an_mlx_op_over_weights_stays_with_its_blocks_weights():
    """An mlx.* op over a weight constant is the device's, each block reading its own weight."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("w", (4,), "fp32", const={"weight": "w0"}),
              ir.Value("ww", (4,), "fp32"), ir.Value("w4", (1, 4, 1, 1), "fp32"),
              ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "mlx.Multiply", ["w", "w"], ["ww"]),
           ir.Op("op1", "mlx.Reshape", ["ww"], ["w4"], {"shape": [1, 4, 1, 1]}),
           ir.Op("op2", "ne.mul", ["h", "w4"], ["out"])]
    f = ir.Function("block_t", "block", [ir.Port("h", "hidden")], [ir.Port("out", "hidden_out")], [], values, ops)
    before = _stack(f, weights=[("w0", (4,)), ("w1", (4,))], slots=["w"])
    assert ir.verify(before) == [], ir.verify(before)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)
    assert not [op for op in after.function("decode").ops if op.kind.startswith("mlx.")]
    rng = np.random.default_rng(4)
    assert_runs_the_blocks(before, after, {"w0": rng.standard_normal(4).astype(np.float32),
                                           "w1": rng.standard_normal(4).astype(np.float32)}, "decode")


def test_arguments_the_partition_cannot_route_are_refused():
    def block(arg_dtype, role, reads):
        values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("a", (1, 4, 1, 1) if arg_dtype == "fp32"
                                                                      else (), arg_dtype),
                  ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
        ops = [ir.Op("op0", "ne.add" if reads == "add" else "ne.mul", ["h", "a"], ["out"])]
        f = ir.Function("block_t", "block", [ir.Port("h", "hidden"), ir.Port("a", role)],
                        [ir.Port("out", "hidden_out")], [], values, ops)
        return _stack(f)
    with pytest.raises(ValueError, match="neither the hidden, a state nor an integer"):
        partition.run(block("fp32", "decay_c", "add"))
    with pytest.raises(ValueError, match="reads an integer argument"):
        partition.run(block("int32", "position", "mul"))


@pytest.mark.parametrize("change, message", [(lambda attrs: attrs.pop("instance"), "for no instance"),
                                             (lambda attrs: attrs.update(instance="segment9"), "unknown instance")])
def test_the_verifier_checks_each_calls_instance(traced, change, message):
    after = partition.run(lowered(traced["decode/deep"][0]))
    call = next(op for op in after.function("decode").ops if op.kind == "host.predict" and op.id == "call1")
    change(call.attrs)
    assert any(message in p for p in ir.verify(after)), ir.verify(after)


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


def head(module, mode, shards):
    """The head module through the pipeline with its logits in `shards` row shards, then partitioned."""
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else layout.run(module, head_shards=shards) if run is layout.run \
            else run(module)
    return partition.run(module)


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("shards", [1, 4, 3])
@pytest.mark.parametrize("entry", ["head", "head/bf16", "head/mixed"])
def test_the_head_program_merges_its_shards(traced, entry, shards, mode):
    """P6 lowers the logits' projection in row shards and P10 makes each a function: the head program's (S, V)
    logits equal the unsharded lowered head's bit for bit, and the raised head's within 1e-5 of the largest (the exact
    decomposition sums in another order), for an even split, an uneven one (1024 rows in 3) and one shard, an 8-bit
    head in groups of 32 included. The shards' rows are disjoint and cover the vocabulary."""
    after = head(traced[entry][0], mode, shards)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    jsonschema.validate(ir.to_dict(after), SCHEMA)
    assert [f.name for f in after.functions] == ["head", *(f"head_shard_{j}" for j in range(shards))]
    reference = lowered(traced[entry][0], mode)
    raised = P5.run(hoist.run(raising.run(canonicalize.run(traced[entry][0]))), mode)
    weights = P5.bind(reference, store(traced, entry))
    f = reference.function("head")
    x = (np.random.default_rng(3).standard_normal(f.value_map()[f.args[0].value].shape) * 0.5).astype(np.float32)
    program = after.function("head")
    got = interp.run(after, "head", {program.args[0].value: x}, weights)[program.results[0].value]
    want = interp.run(reference, "head", {f.args[0].value: x}, weights)[f.results[0].value]
    np.testing.assert_array_equal(got, want.reshape(got.shape))
    r = raised.function("head")
    semantic = interp.run(raised, "head", {r.args[0].value: np.transpose(x[:, :, 0, :], (0, 2, 1))}, weights)
    semantic = semantic[r.results[0].value].reshape(got.shape)
    np.testing.assert_allclose(got, semantic, rtol=0, atol=1e-5 * float(np.abs(semantic).max()))
    ranges = sorted({tuple(v.const["rows"]) for j in range(shards) for v in after.function(f"head_shard_{j}").values
                     if v.const and "rows" in v.const})
    vocab = got.shape[-1]
    assert ranges == ([] if shards == 1 else [(vocab * j // shards, vocab * (j + 1) // shards) for j in range(shards)])


def _with_softcap(module):
    """The raised head with a softcap, tanh(logits / 30) · 30, after its projection."""
    f = module.function("head")
    logits = next(p for p in f.results if p.role == "logits")
    v = f.value_map()[logits.value]
    raw = ir.Value(f"{v.id}.raw", v.shape, v.dtype)
    ops = [ir.Op(op.id, op.kind, op.operands, [raw.id if r == v.id else r for r in op.results], op.attrs,
                 op.provenance, op.composite) for op in f.ops]
    ops.append(ir.Op("softcap", "mlx.Tanh", [raw.id], [v.id]))
    g = ir.Function(f.name, f.entry, f.args, f.results, f.states, [*f.values, raw], ops, f.regions)
    return ir.Module(module.stage, module.metadata, [g], module.weights, module.states, module.templates)


def test_a_head_that_cannot_be_sharded_is_refused(traced):
    """An unquantized LM head (traced as rank-2 rows, which P6 does not lower yet), a head whose projection a softcap
    follows, and more shards than logits are refused with the reason, never left as one shard."""
    raised = P5.run(hoist.run(raising.run(canonicalize.run(traced["head/densehead"][0]))), "fp16")
    with pytest.raises(ValueError, match="no projection P6 lowers makes the logits"):
        layout.run(raised, head_shards=4)
    with pytest.raises(ValueError, match="not made by a projection lowered to the Neural Engine"):
        partition.run(layout.run(raised))
    capped = _with_softcap(P5.run(hoist.run(raising.run(canonicalize.run(traced["head"][0]))), "fp16"))
    with pytest.raises(ValueError, match="no projection P6 lowers makes the logits"):
        layout.run(capped, head_shards=4)
    with pytest.raises(ValueError, match="head shards for 1024 rows"):
        head(traced["head"][0], "fp16", 2048)
