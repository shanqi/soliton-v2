"""The prototype runtime (step 1.7) and `soliton run` on a tiny bundle, against MLX in float32. With every `predict`
step run by the compiler's interpreter in float32, the bundle's step programs, the runtime's host ops and its session
(prefill chunks, KV stores, states carried from prefill to decode) give MLX's logits; on Core ML's CPU, in fp16, they
stay within fp16's error. Nothing runs on the Neural Engine here."""
import argparse
import json
import shutil

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import load_model

from soliton import bundle, cli, interp, ir
from soliton.lower import weights as P5
from soliton.models.qwen3_5.tests.configs import write_tiny
from soliton_runtime import prototype
from soliton_runtime.bundle import BundleError

VOCAB = 1024
PROMPT = [int(t) for t in np.random.default_rng(0).integers(2, VOCAB, 80)]  # 79 prefilled: chunks of 64 and 15


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in (cli.add_author, cli.add_trace, cli.add_lower, cli.add_package, cli.add_run):
        add(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


def tokenizer_files():
    """A word-level tokenizer, token i ≥ 2 the word `w<i>` (0 and 1 the unknown word and the end of text, which match
    anywhere in a text), as the tokenizers library saves it."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = {"<unk>": 0, "<eos>": 1, **{f"w{i}": i for i in range(2, VOCAB)}}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "eos_token": "<eos>"}
    return {"tokenizer.json": tokenizer.to_str(), "tokenizer_config.json": json.dumps(config)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny checkpoint packaged as a bundle (its functions planned on the CPU, so degraded), its workspace, and
    MLX's model of it in float32."""
    root = tmp_path_factory.mktemp("runtime")
    (root / "tiny").mkdir()
    checkpoint = write_tiny(root / "tiny", mx.bfloat16)
    for name, text in tokenizer_files().items():
        (checkpoint / name).write_text(text)
    work = root / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1") == 0
    assert run("lower", work) == 0
    coreml = work / "lowered" / "coreml"
    index = json.loads((coreml / "functions.json").read_text())
    plan = {"format": "soliton-residency", "format_version": 1, "packages": {
        p: {"compiled_digest": bundle.tree_digest(coreml / i["compiled"]),
            "functions": {f: {"cpu": 1.0} for f in i["functions"]}} for p, i in index["packages"].items()}}
    (root / "residency.json").write_text(json.dumps(plan))
    assert run("package", work, "-o", root / "tiny.soliton", "--residency", root / "residency.json",
               "--allow-degraded") == 0
    model, _ = load_model(checkpoint)
    model.set_dtype(mx.float32)
    return root / "tiny.soliton", work, model


def errors(model, prompt, tokens, logits):
    """Each generated step's largest logit error against MLX's (the whole sequence in one call), relative to MLX's
    largest logit; whether their argmax agree; and MLX's margin between its top two logits, relative likewise (an
    error below half of it cannot change the argmax)."""
    ref = np.asarray(model(mx.array([prompt + tokens[:-1]]))[0].astype(mx.float32))
    rows = ref[len(prompt) - 1:]
    return ([float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(logits, rows, strict=True)],
            [int(a.argmax()) == int(b.argmax()) for a, b in zip(logits, rows, strict=True)],
            [float(np.diff(np.sort(b)[-2:])[0] / np.abs(b).max()) for b in rows])


class InterpretedSession(prototype.Session):
    """A session whose `predict` steps run their lowered IR function in the compiler's interpreter in float32, every
    state (Core ML's too) a host float32 buffer: the step programs, host ops and session logic are the runtime's."""

    def __init__(self, runtime, work):
        super().__init__(runtime)
        self.persistent = {k: v.astype(np.float32) for k, v in self.persistent.items()}
        self.index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())
        self.modules = {m: ir.loads((work / "lowered" / "text" / m).read_text()) for m in self.index["calls"]}
        store = cli.weight_store(work)
        self.weights = {m: P5.bind(module, store) for m, module in self.modules.items()}

    def predict(self, step, bindings):
        package, name = step["function"].split(".")
        desc = self.index["packages"][package]["functions"][name]
        module = self.modules[desc["module"]]
        f = module.function(desc["function"])
        sources = {**step["in"], **dict(zip(desc["states"], step.get("states", []), strict=True))}
        args = {p.value: np.asarray(bindings[sources[n]], np.float32) for p, n in zip(f.args, desc["args"],
                                                                                    strict=True)}
        out = interp.run(module, f.name, args, self.weights[desc["module"]], instance=desc["instance"])
        held = {p.state: sources[n] for p, n in zip(f.args, desc["args"], strict=True) if n in desc["states"]}
        for p in f.results:
            if p.state in held:                         # a Core ML state's next value
                self.persistent[held[p.state]] = out[p.value]
        results = {n: out[p.value] for p, n in zip(f.results, desc["results"], strict=True)}
        return {b: results[n] for n, b in step["out"].items()}


def test_the_step_programs_give_mlxs_logits_when_the_interpreter_runs_each_call(tiny):
    """Prefill 79 tokens in chunks of 64 (a full chunk and a partial one), then decode six: every step within 2e-3
    of MLX in float32 (the host ops' declared fp16 outputs) and its argmax MLX's; the same by decode steps alone."""
    path, work, model = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    session = InterpretedSession(runtime, work)
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, _ = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 2e-3 and all(agree), (errs, agree)
    assert session.position == len(PROMPT) + len(tokens) - 1
    session = InterpretedSession(runtime, work)
    session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
    assert session.generate(PROMPT, 6)[0] == tokens


@pytest.mark.parametrize("prefill", [True, False])
def test_core_ml_runs_the_bundle_within_fp16s_error(tiny, prefill):
    """On Core ML's CPU, with the chunked prefill or decoding token by token: every step within 1e-1 of MLX in float32
    (with every value rounded to its declared fp16, the interpreter is 4e-2 off here, Core ML 7e-2), the argmax MLX's
    wherever that error cannot change it; after decoding, only decode's functions are loaded."""
    path, _, model = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    session = prototype.Session(runtime)
    if not prefill:
        session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, margins = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 1e-1 and all(a or m < 2 * e for a, m, e in zip(agree, margins, errs, strict=True)), \
        (errs, agree, margins)
    assert {runtime.functions[k]["load"] for k in runtime.models} == {"eager"}


def test_a_session_holds_one_entry_points_functions_at_a_time(tiny):
    """While the prefill runs, no decode function or head shard is loaded, and while decode runs no prefill function:
    each function wires its own copy of its weights, and the 27B's two entry points do not fit together (EXP-0036);
    each entry point's functions load again after the other's ran."""
    path, _, _ = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    loaded = []

    class Watched(prototype.Session):
        def predict(self, step, bindings):
            out = super().predict(step, bindings)
            loaded.append((step["function"], set(self.runtime.models)))
            return out

    session = Watched(runtime)
    session.generate(PROMPT, 2)
    session.prefill(PROMPT[:3])
    session.decode(PROMPT[3])
    prefill = {k for k in runtime.functions if runtime.functions[k]["load"] == "on_demand"}
    assert prefill and {f for f, _ in loaded} == set(runtime.functions)
    for function, models in loaded:
        assert models <= prefill if function in prefill else not models & prefill, (function, models)
    assert [f in prefill for f, _ in loaded] == [True] * 2 + [False] * 10 + [True] + [False] * 5


def test_generation_stops_and_the_kv_capacity_bounds_a_session(tiny):
    path, _, _ = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    tokens, _ = prototype.Session(runtime).generate(PROMPT, 4)
    assert prototype.Session(runtime).generate(PROMPT, 4, stop={tokens[1]})[0] == tokens[:2]
    session = prototype.Session(runtime)
    session.position = 127
    session.decode(5)
    with pytest.raises(BundleError, match="overflows it"):
        session.decode(5)
    with pytest.raises(BundleError, match="empty prompt"):
        prototype.Session(runtime).generate([], 1)


def test_soliton_run_prints_the_greedy_continuation(tiny, tmp_path, capsys):
    path, _, _ = tiny
    tokenizer = load_tokenizer(path / "tokenizer")
    want, _ = prototype.Session(prototype.Runtime(path, "cpu_only")).generate(PROMPT, 4,
                                                                               stop=set(tokenizer.eos_token_ids))
    capsys.readouterr()
    assert run("run", path, "--prompt", " ".join(f"w{t}" for t in PROMPT), "--units", "cpu_only",
               "--max-tokens", 4) == 0
    out = capsys.readouterr()
    assert out.out == tokenizer.decode(want) + "\n"
    assert f"[{len(PROMPT)} prompt tokens, {len(want)} generated;" in out.err
    assert run("run", path, "--prompt", "w5", "--max-tokens", 0) == 2
    assert run("run", tmp_path / "none.soliton", "--prompt", "w5") == 1


def test_a_runtime_refuses_a_bundle_with_a_host_op_it_lacks(tiny, tmp_path):
    path, _, _ = tiny
    copy = tmp_path / "copy.soliton"
    shutil.copytree(path, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["components"][0]["step_programs"]["decode_t128"].insert(0, {"op": "host.decay_scale"})
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="no host op host.decay_scale"):
        prototype.Runtime(copy, "cpu_only")
