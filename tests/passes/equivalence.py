"""The pass tests' check (05-ir-and-passes.md: every pass is checked against the reference interpreter): every
function an entry point runs (a template's for each instance) before and after a pass, on the same inputs; and a
small builder for functions written for one rewrite."""
import numpy as np

from soliton import interp, ir

ENTRIES = ["decode", "prefill", "head", "decode/hd256", "prefill/hd256", "decode/bf16", "prefill/bf16", "head/bf16",
           "verify", "verify/bf16", "head_s8", "mtp.prefill", "mtp.extend", "mtp.draft", "mtp.head", "mtp.head_s8",
           "mtp.extend/bf16", "mtp.draft/bf16", "mtp.head/bf16", "decode/gemma4", "prefill/gemma4", "verify/gemma4",
           "head/gemma4", "decode/gemma4-bf16", "prefill/gemma4-bf16", "head/gemma4-bf16", "decode/gemma4-limits",
           "prefill/gemma4-limits", "encode/pictures", "encode/pictures-bf16"]


class Builder:
    """Values and ops of one function; op() declares its results from the type rules."""

    def __init__(self):
        self.values, self.ops = [], []

    def value(self, shape, dtype="fp32", **fields):
        v = ir.Value(f"v{len(self.values)}", tuple(shape), dtype, **fields)
        self.values.append(v)
        return v.id

    def op(self, kind, *operands, params=(), **attrs):
        values = {v.id: v for v in self.values}
        results = [self.value(shape, dtype) for shape, dtype in ir.infer(kind, [values[o] for o in operands], attrs)]
        self.ops.append(ir.Op(f"op{len(self.ops)}", kind, list(operands), results, attrs,
                              {"primitive": kind.removeprefix("mlx."), "params": list(params), "passes": []}))
        return results[0] if len(results) == 1 else results

    def weight(self, path, shape, dtype="fp32"):
        """A weight constant bound to `path` (the module's WeightRefs come with module())."""
        self.paths = getattr(self, "paths", {})
        vid = self.value(shape, dtype, const={"weight": path})
        self.paths[path] = (tuple(shape), dtype)
        return vid

    def module(self, args, results, roles=None):
        roles = roles or ["hidden"] * len(args)
        f = ir.Function("f", "block", [ir.Port(a, r) for a, r in zip(args, roles, strict=True)],
                        [ir.Port(r) for r in results], [], self.values, self.ops)
        refs = [ir.WeightRef(path, path, shape, {"kind": "fp32"}, None, "sha256:" + "0" * 64)
                for path, (shape, _) in getattr(self, "paths", {}).items()]
        return ir.Module("traced", {}, [f], refs)


def random_inputs(f, rng):
    """Random float arguments; a position and real rows that fit the capacity: 13 of a 16-row chunk, 5 of verify's 8
    (some rows padded in each)."""
    values = f.value_map()
    rows = next((values[p.value].shape[1] for p in f.args if p.role == "hidden"), 16)
    fixed = {"position": np.array(5, np.int32), "lengths": np.array([13 if rows >= 16 else max(1, rows - 3)], np.int32)}
    return {p.value: fixed[p.role] if p.role in fixed else
            (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32) for p in f.args}


def runs(module):
    """[(function name, instance or None)] covering every function an entry point runs."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    out = []
    for f in module.functions:
        template = next((t for t in module.templates if t.function == f.name), None)
        if template is not None:
            out += [(f.name, i.name) for i in template.instances]
        elif f.name not in references:
            out.append((f.name, None))
    return out


def assert_equivalent(before, after, weights, exact=True, rtol=0.0, atol=0.0):
    """Every function of `before` and `after` (each template function for each instance) gives the same results on
    the same random inputs: identical when `exact`, else within the tolerances."""
    assert ir.verify(after) == [], ir.verify(after)[:5]
    rng = np.random.default_rng(0)
    for name, instance in runs(before):
        f, g = before.function(name), after.function(name)
        inputs = random_inputs(f, rng)
        assert [p.role for p in f.args] == [p.role for p in g.args]
        mine = interp.run(before, name, inputs, weights, instance=instance)
        theirs = interp.run(after, name, {q.value: inputs[p.value] for p, q in zip(f.args, g.args, strict=True)},
                            weights, instance=instance)
        for p, q in zip(f.results, g.results, strict=True):
            if exact:
                np.testing.assert_array_equal(mine[p.value], theirs[q.value], err_msg=f"{name} {instance} {p.role}")
            else:
                np.testing.assert_allclose(mine[p.value], theirs[q.value], rtol=rtol, atol=atol,
                                           err_msg=f"{name} {instance} {p.role}")
