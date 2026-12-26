"""A real checkpoint through the compiler: mlx-community/Qwen3.5-0.8B-4bit, at the revision qwen3.5-0.8b-4bit.json
names, authored, traced and lowered as `soliton convert` does it (each stage a process of its own), to the IR alone.

The tiny models of the other tests have random weights, whose values stay small; a real checkpoint's do not, and a
lowering can be right on the first and wrong on the second (a fixed-point scale that overflows fp16 only at a real
model's magnitudes). Two things are held here, on any machine, with no Core ML and no Neural Engine:

- what the lowered programs compute: the prefill, decode and head programs run in the reference interpreter with
  the device's declared rounding (fp16 values, subnormals flushed), on texts written for this test, against the
  checkpoint in MLX at fp32. The logit gates are `soliton eval`'s for the fidelity mode, read from its module and
  not restated. This is the interpreter's emulation, not the device: it says nothing of Core ML, of either runtime
  or of the Neural Engine's own arithmetic, and its numbers are no measurement of a bundle;
- what they cost: the calls a step makes, the ops of each kind on the host and on the device, the states, and the
  weights in each encoding, against the record in qwen3.5-0.8b-4bit.json. A change that adds a call or an op to
  every token, or moves a weight to another encoding, changes the record, so it is seen and reviewed as such.

Without the checkpoint in the local Hugging Face cache the tests are skipped; CI downloads it and expects no skip.
"""
import collections
import difflib
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from soliton import cli, interp, ir
from soliton.lower import weights as P5
from soliton_harness.eval import gates, metrics

HERE = pathlib.Path(__file__).resolve().parent
RECORD = HERE / "qwen3.5-0.8b-4bit.json"
RECORDED = json.loads(RECORD.read_text(encoding="utf-8"))
CHECKPOINT = f"{RECORDED['checkpoint']}@{RECORDED['revision']}"
PREFILL, STEPS = 48, 6        # tokens in the prefill's one call (its 64 rows, padded), then decode steps


def process(*argv, **env):
    proc = subprocess.run([sys.executable, *map(str, argv)], capture_output=True, text=True, env={**os.environ, **env})
    assert proc.returncode == 0, (f"{' '.join(map(str, argv))} exited with {proc.returncode}:\n"
                                  f"{proc.stdout}{proc.stderr}")


@pytest.fixture(scope="module")
def checkpoint():
    try:
        return cli.checkpoint_directory(CHECKPOINT)
    except FileNotFoundError:
        pytest.skip(f"{CHECKPOINT} is not in the local cache")


@pytest.fixture(scope="module")
def work(checkpoint, tmp_path_factory):
    work = tmp_path_factory.mktemp("qwen3_5_0_8b") / "w"
    process("-m", "soliton.cli", "author", CHECKPOINT, "-w", work)
    process("-m", "soliton.cli", "trace", CHECKPOINT, "-w", work, *RECORDED["trace"])
    process("-m", "soliton.cli", "lower", work, "--backend", "none", *RECORDED["lower"])
    return work


def lowered(work):
    """{file stem: module} of the workspace's lowered programs, such as `decode@S1,T512`."""
    return {path.name.removesuffix(".ir.json"): ir.loads(path.read_text())
            for path in sorted((work / "lowered" / "text").glob("*.ir.json"))}


def cost(module):
    """What one step of a lowered program costs: its calls of device functions, the host's ops by kind, the device's
    ops by kind over those calls (a function called six times counts six times), its states, and its weights by
    encoding: how many tensors, and the values they hold."""
    program = module.functions[0]
    functions = {f.name: f for f in module.functions}
    calls = [op.attrs["function"] for op in program.ops if op.kind == "host.predict"]
    weights = collections.defaultdict(lambda: {"tensors": 0, "values": 0})
    for w in module.weights:
        weights[w.target_encoding]["tensors"] += 1
        weights[w.target_encoding]["values"] += math.prod(w.shape)
    return {"calls": len(calls), "functions": len(set(calls)),
            "host_ops": dict(sorted(collections.Counter(op.kind for op in program.ops).items())),
            "device_ops": dict(sorted(collections.Counter(op.kind for name in calls
                                                          for op in functions[name].ops).items())),
            "states": len(module.states), "weights": dict(sorted(weights.items()))}


def test_the_lowered_programs_cost_what_is_recorded(work):
    measured = {name: cost(module) for name, module in lowered(work).items()}
    if measured != RECORDED["cost"]:
        was, now = (json.dumps(value, indent=1).splitlines() for value in (RECORDED["cost"], measured))
        pytest.fail(f"the lowered programs of {CHECKPOINT} do not cost what {RECORD.name} records. If the change is "
                    "meant, record the new cost there, in the same change, for review:\n"
                    + "\n".join(difflib.unified_diff(was, now, "recorded", "measured", lineterm="", n=2))
                    + "\nthe measured cost, whole:\n" + json.dumps(measured, indent=1))


def emulate(modules, weights, embeddings):
    """The logits of the emulated device, (STEPS + 1, vocabulary): the prefill program on the first PREFILL
    embeddings, then one decode step per later one, the head after the prefill's last row and after each step."""
    (prefill,), (decode,) = ([m for name, m in modules.items() if name.startswith(f"{entry}@")]
                             for entry in ("prefill", "decode"))
    head = modules["head@S1"]

    def step(module, hidden, position, length, states):
        f = module.functions[0]
        fixed = {"hidden": hidden, "position": np.array(position, np.int32), "lengths": np.array([length], np.int32)}
        out = interp.run(module, f.name, {p.value: fixed[p.role] if p.role in fixed else states[p.state]
                                          for p in f.args}, weights, rounding="declared")
        return out[f.results[0].value], {p.state: out[p.value] for p in f.results if p.state is not None}

    def logits(row):                                  # (1, D, 1, 1) -> (V,)
        f = head.functions[0]
        return interp.run(head, f.name, {f.args[0].value: row}, weights, rounding="declared")[f.results[0].value][0]

    def rows(x):                                      # (S, D) -> (1, D, 1, S)
        return np.ascontiguousarray(x.T[None, :, None, :])

    f = prefill.functions[0]
    capacity = f.value_map()[next(p.value for p in f.args if p.role == "hidden")].shape[3]
    assert PREFILL <= capacity, (PREFILL, capacity)
    padded = np.zeros((capacity, embeddings.shape[1]), np.float32)
    padded[:PREFILL] = embeddings[:PREFILL]
    states = {s.name: np.zeros(s.shape, np.float32) for s in prefill.states}
    hidden, states = step(prefill, rows(padded), 0, PREFILL, states)
    out = [logits(hidden[..., PREFILL - 1:PREFILL])]
    for i in range(PREFILL, PREFILL + STEPS):
        hidden, states = step(decode, rows(embeddings[i:i + 1]), i, 1, states)
        out.append(logits(hidden))
    return np.stack(out)


def test_the_emulated_device_agrees_with_mlx_at_fp32(work, checkpoint, tmp_path, capsys):
    mode = dict(zip(RECORDED["lower"][::2], RECORDED["lower"][1::2], strict=True))["--mode"]
    process(HERE / "mlx_reference.py", checkpoint, tmp_path / "reference.npz", PREFILL, STEPS, MLX_ENABLE_TF32="0")
    reference = np.load(tmp_path / "reference.npz")
    texts = sum(name.startswith("tokens") for name in reference.files)
    modules = {name: m for name, m in lowered(work).items() if name.split("@")[0] in ("prefill", "decode", "head")}
    store, weights = cli.weight_store(work), {}
    for module in modules.values():
        for name, value in P5.bind(module, store).items():
            weights.setdefault(name, value)
    positions = []
    for i in range(texts):
        tokens, wanted = reference[f"tokens{i}"], reference[f"logprobs{i}"]
        got = emulate(modules, weights, reference[f"embeddings{i}"])
        assert got.shape == wanted.shape, (got.shape, wanted.shape)
        following = [*map(int, tokens[PREFILL:]), None]                       # the text's next token, where it has one
        positions += [metrics.position(g, w, t) for g, w, t in zip(got, wanted, following, strict=True)]
    summary = metrics.summary(positions)
    judged = gates.logits(mode, summary)
    with capsys.disabled():                                                   # the values, in a passing run's log too
        print(f"\n{CHECKPOINT[:CHECKPOINT.index('@') + 9]}, {mode}, emulated against MLX fp32 at {len(positions)} "
              f"positions of {texts} texts: " + "; ".join(f"{g['name']} {g['value']:.3g} ({g['op']} "
                                                           f"{g['threshold']:g})" for g in judged)
              + f"; largest KL {summary['kl_max']:.3g}, near ties {summary['near_ties']}")
    assert len(judged) == 3, judged
    failed = [f"{g['name']} is {g['value']:.3g}, not {g['op']} {g['threshold']:g}" for g in judged if not g["passed"]]
    assert not failed, f"the lowered programs of {CHECKPOINT}, emulated, against MLX at fp32: {'; '.join(failed)}"
