"""P10 `partition`: the step program against the blocks run one after another (exact) at decode and prefill, in both
fidelity modes; segments by schedule period, each holding only device work; host work computed once per step."""
import dataclasses
import json
import pathlib
from collections import Counter

import jsonschema
import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, canonicalize, hoist, layout, partition, precision, raising, stage
from soliton.lower import weights as P5


def lowered(module, mode="fp16"):
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else run(module)
    return module


def inputs(module, rng):
    """{role or state name: array}: the hidden rows (and the drafter's token rows, `embeddings`), the position and
    real length (13 rows, or all but three of fewer), and every state."""
    f = next(f for f in module.functions if f.entry == "block")
    rows = {p.role: f.value_map()[p.value] for p in f.args if p.role in ("hidden", "embeddings")}
    S = rows["hidden"].shape[-1 if rows["hidden"].layout == "bc1s" else 1]
    out = {role: (rng.standard_normal(v.shape) * 0.5).astype(np.float32) for role, v in rows.items()}
    out.update(position=np.array(5, np.int32), lengths=np.array([13 if S >= 16 else max(1, S - 3)], np.int32))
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
                                            ("decode/gdn", 1), ("prefill/gdn", 1), ("prefill/mixed", 1),
                                            ("mtp.prefill", 1), ("mtp.extend", 1), ("mtp.draft", 1),
                                            ("mtp.extend/bf16", 1), ("decode/eight", 1), ("prefill/eight", 1),
                                            ("decode/eight", 2), ("decode/ratio2", 1), ("prefill/ratio2", 1)])
def test_the_step_program_runs_the_blocks_exactly(traced, entry, periods, mode):
    """Bit for bit, each block's weights moved apart from the others', and the module valid against the format's
    schema; its calls are consecutive, the host's work after them."""
    before = lowered(traced[entry][0], mode)
    after = partition.run(before, periods)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    jsonschema.validate(ir.to_dict(after), SCHEMA)
    assert_runs_the_blocks(before, after, distinct(P5.bind(before, store(traced, entry))),
                           entry.split("/")[0].rpartition(".")[2])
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
        ("segment", True, ["segment0"]), ("segment_b", True, ["segment1"])]
    assert_runs_the_blocks(before, after, distinct(P5.bind(before, store(traced, entry))),
                           entry.split("/")[0].rpartition(".")[2])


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
    with pytest.raises(ValueError, match=r"neither the hidden, a row input \(embeddings, layer_embeddings\), a state "):
        partition.run(block("fp32", "decay_c", "add"))
    with pytest.raises(ValueError, match="reads an integer"):
        partition.run(block("int32", "position", "mul"))


def _rows_block(host_reads=False):
    """A block reading the hidden rows and the token rows (`embeddings`, the mtp drafter's second row input): out =
    h·w + e, or a host op over e when `host_reads`."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("e", (1, 4, 1, 1), "fp32", "bc1s"),
              ir.Value("w", (1, 4, 1, 1), "fp32", const={"weight": "w0"}),
              ir.Value("hw", (1, 4, 1, 1), "fp32", "bc1s"),
              ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.mul", ["h", "w"], ["hw"]), ir.Op("op1", "ne.add", ["hw", "e"], ["out"])]
    if host_reads:
        values.append(ir.Value("m", (1, 1, 1, 1), "fp32"))
        ops.insert(0, ir.Op("op9", "host.row_mask", ["e"], ["m"], {"chunk": 1}))
    f = ir.Function("block_t", "block", [ir.Port("h", "hidden"), ir.Port("e", "embeddings")],
                    [ir.Port("out", "hidden_out")], [], values, ops)
    return _stack(f, weights=[("w0", (1, 4, 1, 1)), ("w1", (1, 4, 1, 1))], slots=["w"])


def test_a_row_input_is_one_program_argument_every_segment_reads():
    """The token rows are an argument of the step program once, after the hidden rows, handed to each block's segment
    (they do not pass from block to block as the hidden rows do); the program runs the blocks exactly."""
    before = _rows_block()
    assert ir.verify(before) == [], ir.verify(before)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)
    program = after.function("decode")
    assert [p.role for p in program.args] == ["hidden", "embeddings"]
    e = program.args[1].value
    calls = [op for op in program.ops if op.kind == "host.predict"]
    assert len(calls) == 2 and all(e in op.operands for op in calls)
    rng = np.random.default_rng(5)
    weights = {w: rng.standard_normal((1, 4, 1, 1)).astype(np.float32) for w in ("w0", "w1")}
    data = {"hidden": rng.standard_normal((1, 4, 1, 1)).astype(np.float32),
            "embeddings": rng.standard_normal((1, 4, 1, 1)).astype(np.float32)}
    got = interp.run(after, "decode", {p.value: data[p.role] for p in program.args}, weights)
    h = data["hidden"]
    for L in (0, 1):
        h = h * weights[f"w{L}"] + data["embeddings"]
    np.testing.assert_array_equal(got[program.results[0].value], h)


def test_a_host_op_over_a_row_input_is_refused():
    with pytest.raises(ValueError, match="host op op9 .* reads the embeddings rows"):
        partition.run(_rows_block(host_reads=True))


@pytest.mark.parametrize("results", [["rows", "rows"], ["passed"]])
def test_other_results_need_a_role_each_and_a_device_value(results):
    """A block's results besides its hidden and its states (each row's states, P8b's `positions`) are named by block in
    the program, so two of one role in a block, or one the device does not make (an argument passed through), are
    refused rather than one overwriting the other."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s"),
              ir.Value("x", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.add", ["h", "h"], ["out"]), ir.Op("op1", "ne.mul", ["h", "h"], ["x"])]
    others = [ir.Port("x" if r == "rows" else "h", r) for r in results]
    f = ir.Function("block_t", "block", [ir.Port("h", "hidden")], [ir.Port("out", "hidden_out"), *others], [], values,
                    ops)
    with pytest.raises(ValueError, match="neither the hidden nor a state .* role of its own"):
        partition.run(_stack(f))


@pytest.mark.parametrize("change, message", [(lambda attrs: attrs.pop("instance"), "for no instance"),
                                             (lambda attrs: attrs.update(instance="segment9"), "unknown instance")])
def test_the_verifier_checks_each_calls_instance(traced, change, message):
    after = partition.run(lowered(traced["decode/deep"][0]))
    call = next(op for op in after.function("decode").ops if op.kind == "host.predict" and op.id == "call1")
    change(call.attrs)
    assert any(message in p for p in ir.verify(after)), ir.verify(after)


@pytest.mark.parametrize("entry, periods", [("decode/deep", 2), ("prefill/deep", 2), ("decode/eight", 8),
                                            ("prefill/eight", 8)])
def test_segments_follow_the_schedule_and_hold_only_device_work(traced, entry, periods):
    """Two schedule periods give two instances of one 4-block segment, and eight (Qwen3.5-9B's superblocks) eight; the
    program computes the RoPE tables, the mask and each row mask and selection once, stores each block's K and V
    after its segment's call, and calls each segment for its instance, whose bindings are its blocks' weights."""
    before = lowered(traced[entry][0])
    after = partition.run(before)
    (template,) = after.templates
    assert [i.name for i in template.instances] == [f"segment{s}" for s in range(periods)]
    seg = after.function(template.function)
    assert not [op.kind for op in seg.ops if op.kind.startswith("host.")]
    program = after.function(entry.split("/")[0])
    kinds = Counter(op.kind for op in program.ops)
    assert kinds["host.predict"] == periods and kinds["host.kv_store"] == 2 * periods, kinds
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


def _followed_by(module, kind, **attrs):
    """The raised head with an op of `kind` after its projection."""
    f = module.function("head")
    logits = next(p for p in f.results if p.role == "logits")
    v = f.value_map()[logits.value]
    raw = ir.Value(f"{v.id}.raw", v.shape, v.dtype)
    ops = [ir.Op(op.id, op.kind, op.operands, [raw.id if r == v.id else r for r in op.results], op.attrs,
                 op.provenance, op.composite) for op in f.ops]
    ops.append(ir.Op("last", kind, [raw.id], [v.id], attrs))
    g = ir.Function(f.name, f.entry, f.args, f.results, f.states, [*f.values, raw], ops, f.regions)
    return ir.Module(module.stage, module.metadata, [g], module.weights, module.states, module.templates)


def test_a_head_that_cannot_be_sharded_is_refused(traced):
    """An unquantized LM head (traced as rank-2 rows, which P6 does not lower yet), a head whose projection an op over
    all the logits follows (not one over each alone, as a softcap is), and more shards than logits are refused with
    the reason, never left as one shard."""
    raised = P5.run(hoist.run(raising.run(canonicalize.run(traced["head/densehead"][0]))), "fp16")
    with pytest.raises(ValueError, match="no projection P6 lowers makes the logits"):
        layout.run(raised, head_shards=4)
    with pytest.raises(ValueError, match="not made by a projection lowered to the Neural Engine"):
        partition.run(layout.run(raised))
    head4 = P5.run(hoist.run(raising.run(canonicalize.run(traced["head"][0]))), "fp16")
    with pytest.raises(ValueError, match="no projection P6 lowers makes the logits"):
        layout.run(_followed_by(head4, "mlx.Softmax", axes=[-1]), head_shards=4)
    capped = partition.run(layout.run(_followed_by(head4, "mlx.Tanh"), head_shards=4))
    assert [Counter(op.kind for op in f.ops)["ne.tanh"] for f in capped.functions[1:]] == [1] * 4
    with pytest.raises(ValueError, match="head shards for 1024 rows"):
        head(traced["head"][0], "fp16", 2048)


def _block(values, ops, args, results, states=()):
    return ir.Function("block_t", "block", args, results, list(states), values, ops)


def test_a_state_a_shared_host_op_makes_is_every_blocks_next_state():
    """A state whose next value a host op makes from the lengths alone: computed once, the next state of both blocks."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("lengths", (1,), "int32"),
              ir.Value("st", (1, 1, 1, 4), "fp32", "bc1s"), ir.Value("rm", (1, 1, 1, 4), "fp32", "bc1s"),
              ir.Value("sum", (1, 1, 1, 1), "fp32", "bc1s"), ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "host.row_mask", ["lengths"], ["rm"], {"chunk": 4, "dtype": "fp32"}),
           ir.Op("op1", "ne.reduce_sum", ["st"], ["sum"], {"axes": [3], "keep_dims": True}),
           ir.Op("op2", "ne.add", ["h", "sum"], ["out"])]
    f = _block(values, ops, [ir.Port("h", "hidden"), ir.Port("lengths", "lengths"), ir.Port("st", "conv", "conv[0]")],
               [ir.Port("out", "hidden_out"), ir.Port("rm", "conv_out", "conv[0]")], ["conv[0]"])
    states = [ir.StateDecl(f"conv[{L}]", "conv", (1, 1, 1, 4), "fp32", "fixed", "overwrite") for L in (0, 1)]
    before = _stack(f, states=states)
    after = partition.run(before)
    assert ir.verify(after) == [], ir.verify(after)
    assert [op.kind for op in after.function("decode").ops].count("host.row_mask") == 1
    assert_runs_the_blocks(before, after, {}, "decode")


def test_an_integer_state_stays_each_blocks_own():
    """An int8 cache that a host op stores into: a state of each block, never a shared integer argument."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("pos", (), "int32"),
              ir.Value("kv", (1, 4, 1, 8), "int8", "bc1s"), ir.Value("cols", (1, 4, 1, 1), "int8", const={
                  "inline": [[[[1]]] * 4]}), ir.Value("stored", (1, 4, 1, 8), "int8", "bc1s"),
              ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "host.kv_store", ["kv", "cols", "pos"], ["stored"]),
           ir.Op("op1", "ne.mul", ["h", "h"], ["out"])]
    f = _block(values, ops, [ir.Port("h", "hidden"), ir.Port("pos", "position"), ir.Port("kv", "kv_k", "kv_k[0]")],
               [ir.Port("out", "hidden_out"), ir.Port("stored", "kv_k_out", "kv_k[0]")], ["kv_k[0]"])
    states = [ir.StateDecl(f"kv_k[{L}]", "kv", (1, 4, 1, 8), "int8", "bucketed", "positional") for L in (0, 1)]
    before = _stack(f, states=states)
    after = partition.run(before)
    program = after.function("decode")
    assert [p.state for p in program.args if p.role == "kv_k"] == ["kv_k[0]", "kv_k[1]"]
    segment = after.function("segment")                 # no device op reads the cache: it stays in the program
    assert [p.role for p in segment.args] == ["hidden"] and ir.verify(precision.run(after)) == []
    stores = [op for op in program.ops if op.kind == "host.kv_store"]
    assert len({op.operands[0] for op in stores}) == 2
    rng = np.random.default_rng(6)
    data = {"hidden": rng.standard_normal((1, 4, 1, 1)).astype(np.float32), "position": np.array(2, np.int32),
            **{f"kv_k[{L}]": rng.integers(-5, 5, (1, 4, 1, 8)).astype(np.int8) for L in (0, 1)}}
    got = interp.run(after, "decode", {p.value: data[p.state or p.role] for p in program.args}, {})
    for p in program.results:
        if p.state is not None:
            want = data[p.state].copy()
            want[..., 2] = 1
            np.testing.assert_array_equal(got[p.value], want, err_msg=p.state)


def test_a_device_op_that_reads_an_integer_state_is_refused():
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("kv", (1, 4, 1, 1), "int8", "bc1s"),
              ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    f = _block(values, [ir.Op("op0", "ne.mul", ["h", "kv"], ["out"])],
               [ir.Port("h", "hidden"), ir.Port("kv", "kv_k", "kv_k[0]")], [ir.Port("out", "hidden_out")], ["kv_k[0]"])
    states = [ir.StateDecl(f"kv_k[{L}]", "kv", (1, 4, 1, 1), "int8", "bucketed", "positional") for L in (0, 1)]
    with pytest.raises(ValueError, match="device op op0 .ne.mul. reads an integer"):
        partition.run(_stack(f, states=states))


def _conv_block(written, dtype="fp32"):
    """A block with one state: its device ops make the next value from the hidden alone (`written`), which the hidden
    result also reads, or the state passes through as is; either way no op reads the state."""
    values = [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("st", (1, 4, 1, 1), dtype, "bc1s"),
              ir.Value("nst", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.mul", ["h", "h"], ["nst"]), ir.Op("op1", "ne.add", ["h", "nst"], ["out"])]
    f = _block(values, ops, [ir.Port("h", "hidden"), ir.Port("st", "conv", "conv[0]")],
               [ir.Port("out", "hidden_out"), ir.Port("nst" if written else "st", "conv_out", "conv[0]")], ["conv[0]"])
    return _stack(f, states=[ir.StateDecl(f"conv[{L}]", "conv", (1, 4, 1, 1), dtype, "fixed", "overwrite")
                             for L in (0, 1)])


@pytest.mark.parametrize("written", [True, False])
def test_a_segment_takes_the_states_its_device_ops_write_and_the_program_the_rest(written):
    """A state the device writes but does not read is still the segment's (a Core ML state is an input too); one that
    passes through as is stays in the program, which returns its own argument."""
    before = _conv_block(written)
    after = partition.run(before)
    segment = after.function("segment")
    assert [p.role for p in segment.args] == (["hidden", "conv"] if written else ["hidden"])
    assert [p.role for p in segment.results] == (["hidden_out", "conv_out"] if written else ["hidden_out"])
    assert ir.verify(precision.run(after)) == [], ir.verify(precision.run(after))
    assert_runs_the_blocks(before, after, {}, "decode")


def test_an_integer_state_that_passes_through_stays_in_the_program():
    after = partition.run(_conv_block(False, "int8"))
    assert [p.role for p in after.function("segment").args] == ["hidden"]
    assert ir.verify(precision.run(after)) == [], ir.verify(precision.run(after))
    program = after.function("decode")
    kept = {p.state: p.value for p in program.args if p.state is not None}
    assert {p.state: p.value for p in program.results if p.state is not None} == kept


@pytest.mark.parametrize("case", ["mlx_host_work", "host_reads_hidden", "device_reads_an_integer_result"])
def test_host_work_the_programs_cannot_hold_is_refused(case):
    h, out = ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("out", (1, 4, 1, 1), "fp32", "bc1s")
    pos = ir.Value("pos", (), "int32")
    if case == "mlx_host_work":
        values = [h, out, pos, ir.Value("one", (), "int32", const={"inline": 1}), ir.Value("next", (), "int32")]
        ops = [ir.Op("op0", "mlx.Add", ["pos", "one"], ["next"]), ir.Op("op1", "ne.mul", ["h", "h"], ["out"])]
        message = "outside the step programs' host ops"
    elif case == "host_reads_hidden":
        values = [h, out, pos, ir.Value("mask", (1, 1, 1, 1), "fp16", "bc1s")]
        ops = [ir.Op("op0", "host.row_mask", ["h"], ["mask"], {"chunk": 1}),
               ir.Op("op1", "ne.mul", ["h", "h"], ["out"])]
        message = "reads the hidden rows"
    else:                                                  # an integer a host op makes, read on the device
        values = [h, out, pos, ir.Value("logits", (1, 4), "fp32", const={"inline": [[0.0, 1.0, 0.0, 0.0]]}),
                  ir.Value("ids", (1,), "int32")]
        ops = [ir.Op("op0", "host.sample", ["logits"], ["ids"]), ir.Op("op1", "ne.mul", ["h", "ids"], ["out"])]
        message = "reads an integer"
    f = _block(values, ops, [ir.Port("h", "hidden"), ir.Port("pos", "position")], [ir.Port("out", "hidden_out")])
    with pytest.raises(ValueError, match=message):
        partition.run(_stack(f))


def test_the_verifier_keeps_step_programs_to_host_ops_and_calls(traced):
    after = partition.run(lowered(traced["decode/deep"][0]))
    program = after.function("decode")
    h = next(p.value for p in program.args if p.role == "hidden")
    extra = ir.Value("h.extra", program.value_map()[h].shape, "fp32")
    program.values.append(extra)
    program.ops.append(ir.Op("extra", "ne.mul", [h, h], [extra.id]))
    program.results.append(ir.Port(extra.id, "extra"))
    assert any("holds host ops and calls alone" in p for p in ir.verify(after)), ir.verify(after)


def test_entry_points_that_disagree_on_a_shared_state_are_refused(traced):
    decode, prefill = lowered(traced["decode"][0]), lowered(traced["prefill"][0])
    stage.shared_states({"decode": decode, "prefill": prefill})
    prefill.states = [dataclasses.replace(s, scale=1.0) for s in prefill.states]
    with pytest.raises(ValueError, match="disagree on the states they share"):
        stage.shared_states({"decode": decode, "prefill": prefill})


def test_kv_buffers_follow_their_capacity_and_agree_on_the_rest(traced):
    """A bucketed state's last axis is each module's KV capacity; the rest of its shape, its dtype and its scale agree
    across capacities (a bucket migration copies into the next bucket's buffer); a fixed state agrees whole."""
    decode, prefill = lowered(traced["decode"][0]), lowered(traced["prefill"][0])
    trace = {**decode.metadata["trace"], "capacity": 2 * decode.metadata["trace"]["capacity"]}
    wide = dataclasses.replace(decode, metadata={**decode.metadata, "trace": trace})

    def kv(shape, module=decode, **change):
        return [dataclasses.replace(s, shape=shape(s.shape), **change) if s.capacity == "bucketed" else s
                for s in module.states]

    def double(x):
        return (*x[:-1], 2 * x[-1])

    wide.states = kv(double)
    stage.shared_states({"decode": decode, "prefill": prefill, "wide": wide})
    cases = {"dtype": ("wide", kv(double, dtype="bf16")), "scale": ("wide", kv(double, scale=2.0)),
             "channels": ("wide", kv(lambda x: (x[0], x[1] // 2, *x[2:-1], 2 * x[-1]))),
             "capacity on another axis": ("wide", kv(lambda x: (*x[:-2], 2 * x[-1], x[-2]))),
             "the other capacity's buffers": ("wide", decode.states),
             "a fixed state": ("wide", [dataclasses.replace(s, shape=(*s.shape, 1)) if s.capacity == "fixed" else s
                                        for s in kv(double)]),
             "one capacity": ("prefill", kv(lambda x: (x[0], x[1] // 2, *x[2:]), prefill))}
    for case, (which, states) in cases.items():
        modules = {"decode": decode, "prefill": prefill, "wide": dataclasses.replace(wide, states=kv(double))}
        modules[which] = dataclasses.replace(modules[which], states=states)
        with pytest.raises(ValueError, match="disagree on the states they share"):
            stage.shared_states(modules)
            pytest.fail(case)
