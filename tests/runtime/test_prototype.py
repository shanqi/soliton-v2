"""The prototype runtime (step 1.7) and `soliton run` on a tiny bundle, against MLX in float32. With every `predict`
step run by the compiler's interpreter in float32, the bundle's step programs, the runtime's host ops and its session
(prefill chunks, KV stores, states carried from prefill to decode) give MLX's logits; on Core ML's CPU, in fp16, they
stay within fp16's error. Nothing runs on the Neural Engine here."""
import argparse
import collections
import json
import shutil
import types

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import load_model
from swift_fixtures import drawn

from soliton import bundle, cli, interp, ir
from soliton.lower import weights as P5
from soliton.models.gemma4 import FAMILY as GEMMA4
from soliton.models.gemma4 import assistant, vision
from soliton.models.gemma4.tests import configs as gemma4_configs
from soliton.models.qwen3_5.tests.configs import write_tiny, write_tiny_drafter
from soliton.trace.stage import loaded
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


def packaged(root, capacity=128, verify=False, drafter=False, decay="plain", write=None, pictures=False,
             assistant=False, lower=(), **text):
    """The tiny checkpoint (`write`'s, or write_tiny's, its text config changed by `text`) packaged as a bundle at KV
    capacity `capacity`, with verify (S = 8, or `verify` rows where it is a number, as `--verify-rows` gives them), its
    `states` variant and the head at as many rows when `verify`, with its
    MTP drafter as the `mtp` component (its prefill, extend, draft and bare head) when `drafter`, its own picture
    encoder as the `vision` component (for 72 patches) when `pictures`, the tiny gemma4 drafter as the `assistant`
    component when `assistant`, its DeltaNet states decaying as `decay` says
    (ADR-052) and lowered with the options `lower`, its functions planned on the CPU (so degraded): the bundle, its
    workspace and the checkpoint."""
    (root / "tiny").mkdir()
    checkpoint = (write or write_tiny)(root / "tiny", mx.bfloat16, **text)
    for name, contents in tokenizer_files().items():
        (checkpoint / name).write_text(contents)
    work = root / "w"
    if drafter:
        (root / "drafter").mkdir()
        write_tiny_drafter(root / "drafter", dtype=mx.bfloat16)
    if assistant:
        (root / "drafter").mkdir()
        gemma4_configs.write_assistant(root / "drafter", mx.float16)
    rows = 8 if verify is True else verify
    assert run("author", checkpoint, "-w", work, *(("--component", f"mtp={root / 'drafter'}") if drafter else ()),
               *(("--verify-rows", str(rows)) if verify and verify is not True else ()),
               *(("--component", f"vision={checkpoint}") if pictures else ()),
               *(("--component", f"assistant={root / 'drafter'}") if assistant else ())) == 0
    shapes = [f"decode=1,{capacity}", f"prefill=64,{capacity}", "head=1",
              *((f"verify={rows},{capacity}", f"head={rows}") if verify else ()),
              *(("vision.encode=72",) if pictures else ()),
              *((f"mtp.prefill=64,{capacity}", f"mtp.extend={rows or 8},{capacity}", f"mtp.draft=1,{capacity}",
                 "mtp.head=1", f"mtp.head={rows or 8}") if drafter else ()),
              *((f"assistant.extend=1,{capacity}", f"assistant.draft=1,{capacity}") if assistant else ())]
    assert run("trace", checkpoint, "-w", work, *(a for s in shapes for a in ("--shape", s))) == 0
    options = (*(("--verify-states",) if verify else ()), "--decay", decay, *lower)                 # named: ADR-053
    assert run("lower", work, *options) == 0
    coreml = work / "lowered" / "coreml"
    index = json.loads((coreml / "functions.json").read_text())
    plan = {"format": "soliton-residency", "format_version": 1, "packages": {
        p: {"compiled_digest": bundle.tree_digest(coreml / i["compiled"]),
            "functions": {f: {"cpu": 1.0} for f in i["functions"]}} for p, i in index["packages"].items()}}
    (root / "residency.json").write_text(json.dumps(plan))
    assert run("package", work, "-o", root / "tiny.soliton", "--residency", root / "residency.json",
               "--allow-degraded") == 0
    return root / "tiny.soliton", work, checkpoint


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny checkpoint packaged as a bundle, its workspace, and MLX's model of it in float32."""
    path, work, checkpoint = packaged(tmp_path_factory.mktemp("runtime"))
    model, _ = load_model(checkpoint)
    model.set_dtype(mx.float32)
    return path, work, model


@pytest.fixture(scope="module")
def two_part(tmp_path_factory):
    """The tiny checkpoint packaged with its recurrent states in two halves (`--decay two-part`), its workspace, and
    MLX's model of it in float32."""
    path, work, checkpoint = packaged(tmp_path_factory.mktemp("two_part"), decay="two-part")
    model, _ = load_model(checkpoint)
    model.set_dtype(mx.float32)
    return path, work, model


@pytest.fixture(scope="module")
def gemma4(tmp_path_factory):
    """The tiny gemma4 checkpoint (two segments whose blocks own KV caches, sliding-window ones among them, then two
    whose blocks share those) packaged as a bundle, its workspace, and MLX's model of it in float32."""
    path, work, checkpoint = packaged(tmp_path_factory.mktemp("gemma4"), write=gemma4_configs.write_tiny)
    model, _ = load_model(checkpoint)
    model.set_dtype(mx.float32)
    return path, work, model


@pytest.fixture(scope="module")
def joined(tmp_path_factory):
    """`borrowing`'s bundle with each call's KV cache windows and new rows joined (`--join-caches`) and four rows a
    verify call (`--verify-rows 4`), its workspace, and MLX's model of it in float32."""
    path, work, checkpoint = packaged(tmp_path_factory.mktemp("joined"), verify=4, assistant=True,
                                      write=gemma4_configs.write_tiny, lower=("--join-caches",))
    model, _ = load_model(checkpoint)
    model.set_dtype(mx.float32)
    return path, work, model


@pytest.fixture(scope="module")
def pictured(tmp_path_factory):
    """The tiny gemma4 checkpoint packaged with its picture encoder as a second component: the bundle, its workspace
    and the checkpoint."""
    return packaged(tmp_path_factory.mktemp("pictured"), write=gemma4_configs.write_pictures, pictures=True)


@pytest.fixture(scope="module")
def pictured_joined(tmp_path_factory):
    """`joined`'s kind of bundle, of a checkpoint that reads pictures, with its picture encoder as a third component."""
    return packaged(tmp_path_factory.mktemp("pictured_joined"), verify=4, assistant=True, pictures=True,
                    write=gemma4_configs.write_pictures, lower=("--join-caches",))


@pytest.fixture(scope="module")
def drafted(tmp_path_factory):
    """The tiny checkpoint packaged with its MTP drafter as a second component, which no ABI 1 pipeline runs."""
    path, work, _ = packaged(tmp_path_factory.mktemp("drafted"), drafter=True)
    return path, work


@pytest.fixture(scope="module")
def verifying(tmp_path_factory):
    """The tiny checkpoint packaged with verify, its `states` variant and the head at eight rows, and its workspace."""
    path, work, _ = packaged(tmp_path_factory.mktemp("verify"), verify=True)
    return path, work


@pytest.fixture(scope="module")
def speculating(tmp_path_factory):
    """The tiny checkpoint packaged with verify, its `states` variant and the head at eight rows, and its MTP drafter:
    a `speculative` pipeline names the text and the drafter (ABI 2, ADR-048). The bundle and its workspace."""
    path, work, _ = packaged(tmp_path_factory.mktemp("speculating"), verify=True, drafter=True)
    return path, work


@pytest.fixture(scope="module")
def speculating_in_fours(tmp_path_factory):
    """`speculating`'s bundle with four rows a verify call and an extend call (`--verify-rows 4`): the bundle and its
    workspace."""
    path, work, _ = packaged(tmp_path_factory.mktemp("speculating_in_fours"), verify=4, drafter=True)
    return path, work


@pytest.fixture(scope="module")
def borrowing(tmp_path_factory):
    """The tiny gemma4 checkpoint packaged with verify, the head at eight rows and its drafter, which reads the text's
    KV caches and has none: a `speculative` pipeline names both. The bundle, its workspace and the checkpoint."""
    return packaged(tmp_path_factory.mktemp("borrowing"), verify=True, assistant=True, write=gemma4_configs.write_tiny)


@pytest.fixture(scope="module")
def speculating_two_part(tmp_path_factory):
    """`speculating`'s bundle with its DeltaNet recurrent states in two halves (`--decay two-part`, ADR-052): the bundle
    and its workspace."""
    path, work, _ = packaged(tmp_path_factory.mktemp("speculating_two_part"), verify=True, drafter=True,
                             decay="two-part")
    return path, work


@pytest.fixture(scope="module")
def two_segments(tmp_path_factory):
    """The tiny model at 8 layers, two periods of its schedule and so two segments, each with a prefill function,
    packaged at KV capacity 256."""
    return packaged(tmp_path_factory.mktemp("segments"), 256, num_hidden_layers=8,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2)[0]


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
        self.modules = {m: ir.loads((work / "lowered" / "text" / m).read_text()) for m in self.index["calls"]
                        if "/" not in m}                # another component's, which this session does not run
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


@pytest.mark.parametrize("program", ["verify_t128", "verify_states_t128"])
@pytest.mark.parametrize("live", [1, 5, 8])
def test_a_verify_call_of_decodes_own_continuation_gives_it_back(verifying, program, live):
    """Greedy decode after the prompt; then, after the same prompt, one verify call of the token decode took first and
    the tokens it made after it, `live` rows of eight: the call's next tokens on those rows are decode's next ones, its
    logits decode's within 1e-4 of the largest, and the decode step after the call continues as decode did, from the
    KV columns and DeltaNet states the call left. Every call run by the interpreter in float32 (ADR-042's verify: a
    drafter that offers plain decode's own continuation has every draft accepted)."""
    path, work = verifying
    runtime = prototype.Runtime(path, "cpu_only")
    plain = InterpretedSession(runtime, work)
    tokens, logits = plain.generate(PROMPT, live + 1)
    session = InterpretedSession(runtime, work)
    session.prefill(PROMPT[:-1])
    rows = np.zeros(8, np.int32)
    rows[:live] = [PROMPT[-1], *tokens[:live - 1]]
    out = session.run(program, {"tokens": rows, "position": np.array(session.position, np.int32),
                                "lengths": np.array([live], np.int32)})
    assert [int(t) for t in np.asarray(out["next_token"])[:live]] == tokens[:live]
    got = np.asarray(out["logits"], np.float32)[:live]
    assert max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(got, logits[:live], strict=True)) < 1e-4
    session.position += live
    assert session.decode(tokens[live - 1])[1] == tokens[live]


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
    """While a prefill function runs it is the only function loaded, and while decode runs no prefill function is:
    each function wires its own copy of its weights, and the 27B's two entry points do not fit together, nor its 16
    prefill functions beside anything else (EXP-0036); decode's functions load again after a prefill."""
    path, _, _ = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    assert not runtime.models                       # nothing loads before a program runs
    loads, model = [], runtime.model

    def watched(key):
        new = key not in runtime.models
        out = model(key)
        if new:
            loads.append((key, set(runtime.models)))
        return out

    runtime.model = watched
    session = prototype.Session(runtime)
    session.generate(PROMPT, 2)                     # 78 tokens prefilled: two chunks
    session.prefill(PROMPT[:3])                     # a third
    session.prepare("decode_t128")
    prefill = {k for k in runtime.functions if runtime.functions[k]["load"] == "on_demand"}
    assert set(runtime.models) == set(runtime.functions) - prefill
    ready = len(loads)
    session.decode(PROMPT[3])
    assert len(loads) == ready                      # prepare loaded what decode calls
    assert prefill and {f for f, _ in loads} == set(runtime.functions)
    for function, models in loads:
        assert models == {function} if function in prefill else not models & prefill, (function, models)
    counts = {f: sum(g == f for g, _ in loads) for f in runtime.functions}
    assert counts == {f: 2 for f in runtime.functions}, counts      # a load per prefill, however many chunks it has;
    assert not prefill & set(runtime.models)                        # decode's again after each prefill


def test_a_prefill_runs_each_stage_over_every_chunk(two_segments, monkeypatch):
    """A 150-token prefill (chunks of 64, 64 and 22) through two segments runs in three stages, each over every chunk:
    the host steps that need no call, then each segment's function with its KV stores. Each prefill function loads
    once, alone, where run chunk by chunk it loads for each chunk; the states, the KV caches and the next logits are
    bitwise those of the run chunk by chunk (Core ML's CPU is deterministic)."""
    ids = [int(t) for t in np.random.default_rng(1).integers(2, VOCAB, 151)]
    runs = []
    for staged in (True, False):
        if not staged:
            monkeypatch.setattr(prototype, "stages", lambda steps, persistent: [list(steps)])
        runtime = prototype.Runtime(two_segments, "cpu_only")
        loads, model = [], runtime.model

        def watched(key, runtime=runtime, model=model, loads=loads):
            new = key not in runtime.models
            out = model(key)
            if new:
                loads.append((key, set(runtime.models)))
            return out

        runtime.model = watched
        session = prototype.Session(runtime)
        session.prefill(ids[:-1])
        assert not runtime.models                   # each prefill function released after its last call
        prefill = list(loads)
        logits, _ = session.decode(ids[-1])
        runs.append((prefill, logits, dict(session.persistent), session))
    (loads, a, held_a, session), (chunked, b, held_b, _) = runs
    assert [len(group) for group in session.staged["prefill_t256", False]] == [6, 3, 3]
    functions = ["sb00.prefill_t256", "sb01.prefill_t256"]
    assert loads == [(f, {f}) for f in functions] and [f for f, _ in chunked] == functions * 3, (loads, chunked)
    assert np.array_equal(a, b) and held_a.keys() == held_b.keys()
    assert all(np.array_equal(np.asarray(held_a[k], np.float32), np.asarray(held_b[k], np.float32)) for k in held_a)


def test_stages_keep_the_order_each_chunk_sees():
    """A host step that needs no call runs first, and a KV store with the call that makes its columns, or with the
    first that reads the cache it writes. A later stage may read the cache too, and a window of it is read with the
    first call that takes it; a cache read in a stage before its store's (whether or not the store names it as its
    output), a state group that two calls bind, or draws from the sampler in two stages leave the program a single
    stage, and draws in one stage keep their order."""
    def host(op, inputs, outputs):
        return {"op": op, "in": inputs, "out": outputs}

    def call(function, inputs, outputs, states=()):
        return {"op": "predict", "function": function, "in": inputs, "out": outputs, "states": list(states)}

    program = [host("host.embedding_lookup", "tokens", "h"),
               call("a.f", {"x": "h", "k": "kv[0]"}, {"y": "h1", "n": "new0"}, ["s[0]"]),
               host("host.make_mask", ["position"], ["mask"]),
               call("b.f", {"x": "h1", "m": "mask", "k": "kv[1]"}, {"y": "h2", "n": "new1"}),
               host("host.kv_store", ["kv[0]", "new0", "position"], ["kv[0]"]),
               host("host.kv_store", ["kv[1]", "new1", "position"], ["kv[1]"])]

    def order():
        return [[program.index(s) for s in group] for group in prototype.stages(program, {"kv[0]", "kv[1]", "s[0]"})]

    assert order() == [[0, 2], [1, 4], [3, 5]]
    two = [*program[:5], host("host.kv_store", ["kv[1]", "kv[2]", "new1", "position"], ["kv[1]", "kv[2]"])]
    two[5]["attrs"] = {"caches": 2}                 # one store of two caches: both are KV caches, written with b
    two[3] = call("b.f", {"x": "h1", "m": "mask", "k": "kv[1]", "k2": "kv[2]"}, {"y": "h2", "n": "new1"})
    assert [[two.index(s) for s in group] for group in prototype.stages(two, {"kv[0]", "kv[1]", "kv[2]", "s[0]"})] == \
        [[0, 2], [1, 4], [3, 5]]
    program[3]["in"]["k0"] = "kv[0]"                # b reads the cache stored in a's stage
    assert order() == [[0, 2], [1, 4], [3, 5]]
    program[4]["in"][1] = "new1"                    # b makes the columns: a's next chunk would miss them
    assert order() == [list(range(6))]
    del program[4]["out"]                           # the store writes it in place all the same
    assert order() == [list(range(6))]
    del program[3]["in"]["k0"]
    program[4]["in"][1] = "new0"
    program[2] = host("host.kv_window", ["kv[0]", "position"], ["mask"])        # b reads a window of a's cache
    assert order() == [[0], [1, 4], [2, 3, 5]]
    program[2], program[1] = program[1], program[2]
    program[2]["in"]["k"] = "mask"                  # and a too: the window goes with a
    assert order() == [[0], [1, 2, 4], [3, 5]]
    program[2]["in"]["k"] = "kv[0]"
    program[1], program[2] = program[2], host("host.make_mask", ["position"], ["mask"])
    program[4]["in"][1] = "mask"                    # columns no call made, stored after a reads the cache
    assert order() == [[0, 2], [1, 4], [3, 5]]
    program[3]["states"] = ["s[0]"]                 # b binds a's state group
    assert order() == [list(range(6))]
    program[3]["states"] = []
    program += [host("host.sample", ["h2"], ["t2"]), host("host.sample", ["h1"], ["t1"])]
    assert order() == [[0, 2], [1, 4], [3, 5, 6, 7]]
    program[6:] = program[7:5:-1]                   # a draw in a's stage, then one in b's
    assert order() == [list(range(8))]


def mixed(seed, values):
    """An integer that depends on a seed and on values, in order."""
    for v in values:
        seed = (seed * 31 + int(np.asarray(v).reshape(-1)[0])) % 1_000_003
    return seed


class FakeRuntime:
    """Functions that load as named, recording the most on-demand ones loaded at once; nothing runs."""

    def __init__(self, loads):
        self.functions, self.models, self.most = {f: {"load": load} for f, load in loads.items()}, {}, 0

    def model(self, key):
        self.models[key] = key
        self.most = max(self.most, sum(self.functions[k]["load"] == "on_demand" for k in self.models))
        return key

    def hold(self, keys):
        for key in [k for k in self.models if k not in keys]:
            del self.models[key]


def picture_session():
    """A session whose prefill, in chunks of 4, stores its token rows as its KV cache: token t's row is t everywhere,
    token 3 stands for a row the caller gives."""
    attrs = {"shape": [1, 2, 1, 4], "dtype": "fp32", "placeholders": [{"token": 3}]}
    program = [{"op": "host.embedding_lookup", "in": "tokens", "out": "h", "attrs": attrs},
               {"op": "host.kv_store", "in": ["kv[0]", "h", "position", "lengths"], "out": ["kv[0]"]}]
    component = {"states": [{"kind": "kv", "buckets": [16], "shape_per_layer": [1, 2, 1, "T"], "names": ["kv"],
                             "layers": [0]}], "step_programs": {"prefill_t16": program}}
    table = types.SimpleNamespace(rows=lambda ids: np.repeat(np.float32(ids)[:, None], 2, axis=1))
    return prototype.Session(types.SimpleNamespace(component=component, table=table, sessions=set(), functions={},
                                                   hold=lambda keys: None))


def test_a_prompts_placeholders_take_the_callers_rows_across_its_chunks():
    """Rows go to the placeholders in the prompt's order, whichever chunk holds each; a chunk without one takes none,
    and the next prompt without rows reads the table for every token."""
    ids = [1, 3, 3, 2, 5, 6, 7, 8, 3, 9, 3]
    session, rows = picture_session(), np.float32([[10, 11], [20, 21], [30, 31], [40, 41]])
    session.prefill(ids, rows=rows)
    want = np.repeat(np.float32(ids)[:, None], 2, axis=1)
    want[[1, 2, 8, 10]] = rows
    np.testing.assert_array_equal(session.persistent["kv[0]"][0, :, 0, :11].T, want)
    session.prefill([3, 4])
    np.testing.assert_array_equal(session.persistent["kv[0]"][0, 0, 0, 11:13], [3, 4])
    assert session.position == 13


PICTURE_SIZES = ((24, 48), (50, 33), (12, 130))          # kept as it is, resized, and one cell high


def picture_prompt(rows):
    """A prompt of text around a picture's `rows` placeholder tokens."""
    return [5, 6, 7, *[gemma4_configs.IMAGE_TOKEN] * rows, 8, 9, 10]


def mlx_rows(checkpoint, attrs, picture):
    """The rows MLX's picture encoder gives in float32, over what the interpreter's reference makes of the picture."""
    table = mx.load(str(checkpoint / "model.safetensors"))[vision.POSITIONS].astype(mx.float32)
    patches, rows, cos, sin, mask = interp.OPS["host.image_patches"]([np.array(table), picture],
                                                                     {**attrs, "dtype": "fp32"})
    encoder = vision.load(checkpoint)
    encoder.set_dtype(mx.float32)
    with mx.stream(mx.cpu):
        out = encoder(*(mx.array(a) for a in (patches[0].transpose(1, 2, 0), rows[0].transpose(1, 2, 0),
                                              cos.transpose(0, 3, 1, 2), sin.transpose(0, 3, 1, 2), mask)))
        return np.array(out)[0, :int((mask == 0).sum()) // attrs["cell"] ** 2]


def mlx_logits(checkpoint, prompt, rows):
    """The last logits MLX's text model gives in float32 for `prompt`, `rows` in place of its placeholder tokens' own
    embeddings and token 0's rows for each block."""
    model, _ = load_model(checkpoint, strict=False)
    model.set_dtype(mx.float32)
    text, at = model.language_model, np.array(prompt) == gemma4_configs.IMAGE_TOKEN
    ids = mx.array(np.where(at, 0, prompt))[None]
    with mx.stream(mx.cpu):
        embedded = np.array(text.model.embed_tokens(ids)[0])
        embedded[at] = rows / text.model.embed_scale
        return np.array(text(ids, input_embeddings=mx.array(embedded)[None]))[0, -1]


@pytest.mark.parametrize("size", PICTURE_SIZES, ids=str)
def test_a_pictures_rows_are_mlx_vlms_and_its_answer_mlxs(pictured, size):
    """The bundle's encoder on Core ML's CPU gives mlx-vlm's rows for a picture within fp16's error, one for each cell
    of nine patches; and a prompt that holds them prefills and decodes to the logits MLX's text model gives over the
    same rows."""
    from soliton_runtime.pictures import PictureEncoder

    path, _, checkpoint = pictured
    encoder, picture = PictureEncoder(path, units="cpu_only"), drawn(*size)
    rows = encoder.encode(picture)
    want = mlx_rows(checkpoint, encoder.host["attrs"], picture)
    assert rows.shape == want.shape == (encoder.rows(*size), 256)
    assert np.abs(rows - want).max() < 0.02 * np.abs(want).max()
    prompt = picture_prompt(len(rows))
    session = prototype.Session(prototype.Runtime(path, units="cpu_only"))
    session.prefill(prompt[:-1], rows=rows)
    logits = np.asarray(session.decode(prompt[-1])[0], np.float32).reshape(-1)
    exact = mlx_logits(checkpoint, prompt, rows)
    assert np.abs(logits - exact).max() < 0.05 * np.abs(exact).max()


def test_an_encoder_has_no_sessions_and_a_bundle_without_one_no_pictures(pictured, gemma4):
    from soliton_runtime.pictures import PictureEncoder

    with pytest.raises(BundleError, match="is an encoder, which has no sessions"):
        prototype.Runtime(pictured[0], component="vision")
    with pytest.raises(BundleError, match="no picture encoder"):
        PictureEncoder(gemma4[0])
    with pytest.raises(ValueError, match=r"not \(4, 4\) of uint8"):
        PictureEncoder(pictured[0], units="cpu_only").encode(np.zeros((4, 4), np.uint8))


def test_a_table_of_positions_for_other_than_two_axes_is_refused(pictured, tmp_path):
    """A table whose rows would be read for the wrong axis, as many as they are."""
    from soliton_runtime.pictures import PictureEncoder

    path = tmp_path / "b.soliton"
    shutil.copytree(pictured[0], path)
    stored = path / PictureEncoder(path, units="cpu_only").host["table"] / "embedding.safetensors"
    data = stored.read_bytes()
    size = int.from_bytes(data[:8], "little")
    (name, table), = json.loads(data[8:8 + size]).items()
    axes, longest, width = table["shape"]
    header = json.dumps({name: {**table, "shape": [1, axes * longest, width]}}).encode()
    stored.write_bytes(len(header).to_bytes(8, "little") + header + data[8 + size:])
    with pytest.raises(BundleError, match=r"positions \(1, \d+, \d+\), not \(2, P, D\)"):
        PictureEncoder(path, units="cpu_only")


@pytest.mark.parametrize("shape, message", [((3, 2), "for 2 placeholder tokens of width 2"),
                                            ((2, 3), "for 2 placeholder tokens of width 2"),
                                            ((4,), "for 2 placeholder tokens of width 2")])
def test_rows_that_are_not_the_placeholders_are_refused(shape, message):
    session = picture_session()
    with pytest.raises(BundleError, match=message):
        session.prefill([3, 1, 3], rows=np.zeros(shape, np.float32))
    assert session.position == 0 and not session.persistent["kv[0]"].any()
    del session.programs["prefill_t16"][0]["attrs"]["placeholders"]
    with pytest.raises(BundleError, match="takes no rows from the caller"):
        session.prefill([1], rows=np.zeros((0, 2), np.float32))


def test_a_run_needs_the_steps_that_make_what_it_keeps():
    """The first call makes a cache's columns; the second reads the cache and makes hidden rows alone, from token rows
    that only it reads. Keeping the cache needs neither those rows nor the call; keeping its rows needs every step, as
    does a draw from the sampler that reads them."""
    program = [{"op": "host.embedding_lookup", "in": "tokens", "out": "h"},
               {"op": "host.embedding_lookup", "in": "tokens", "out": "r1"},
               {"op": "predict", "function": "a.f", "in": {"x": "h", "k": "kv[0]"}, "out": {"y": "h1", "n": "new0"}},
               {"op": "predict", "function": "b.f", "in": {"x": "h1", "r": "r1", "k": "kv[0]"}, "out": {"y": "h_out"}},
               {"op": "host.kv_store", "in": ["kv[0]", "new0", "position"]}]

    def needed(*kept):
        return [program.index(s) for s in prototype.needed(program, kept)]

    assert needed("kv[0]") == [0, 2, 4]
    assert needed("kv[0]", "h_out") == [0, 1, 2, 3, 4]
    assert needed() == []
    program.append({"op": "host.sample", "in": "h_out", "out": "t"})
    assert needed("kv[0]") == [0, 1, 2, 3, 4, 5]


class FakeSession(prototype.Session):
    """A session of one step program on a fake runtime: a call's results, and its states' next values, are integers
    mixed from its inputs and states, which are held in `persistent`; the sampler draws an integer from a counter. A
    KV cache is an integer per chunk, of which a call sees those of the chunks before its own, as its mask shows it."""

    def __init__(self, runtime, program, persistent):
        self.runtime, self.programs, self.mlstates, self.staged, self.draws = runtime, {"p": program}, {}, {}, 0
        self.persistent = {k: v.copy() for k, v in persistent.items()}

    def sampler(self, logits):
        self.draws += 1
        return np.array([mixed(self.draws, [logits])])

    def predict(self, step, bindings):
        self.runtime.model(step["function"])
        return called(self, step, bindings)


def seen(cache, chunk):
    """What a call at chunk `chunk`, or a window read there, sees of a KV cache."""
    return np.array([mixed(7, cache[:int(chunk[0])])])


def called(session, step, bindings):
    seed = mixed(step["id"], [*(seen(bindings[b], bindings["chunk"]) if b.startswith("kv") else bindings[b]
                                for b in step["in"].values()), *(session.persistent[s] for s in step["states"])])
    for s in step["states"]:
        session.persistent[s] = np.array([mixed(seed, [session.persistent[s]])])
    return {b: np.full(4 if b.startswith("kv") else 1, seed + k) for k, b in enumerate(step["out"].values())}


def in_order(session, chunks):
    """The program as written, chunk by chunk: each chunk's bindings, those it writes that persist written there."""
    out = []
    for inputs in chunks:
        local = dict(inputs)
        for step in session.programs["p"]:
            bindings = collections.ChainMap(local, session.persistent)
            results = called(session, step, bindings).items() if step["op"] == "predict" else \
                zip(step.get("out", []), prototype.HOST[step["op"]](session, [bindings[b] for b in step["in"]],
                                                                     step.get("attrs", {})), strict="out" in step)
            for b, r in results:
                (session.persistent if b in session.persistent else local)[b] = r
        out.append(local)
    return out


def random_program(rng):
    """2 to 9 steps over the inputs, two KV caches and two states: calls of four functions (some called twice), KV
    stores in place or rebinding their cache, windows of a cache, host steps that mix bindings and draws, some
    rebinding a binding. Each call is given its chunk, which says what it sees of a cache."""
    available, steps = ["tokens", "position"], []
    for i in range(rng.integers(2, 10)):
        kind, reads = rng.random(), [str(b) for b in rng.choice(available + ["kv[0]", "kv[1]"], rng.integers(1, 4))]
        outs = list(dict.fromkeys([f"v{i}", *([str(rng.choice(available))] if rng.random() < 0.2 else [])]))
        if kind < 0.35:
            writes = outs + ([f"kv[{rng.integers(2)}]"] if rng.random() < 0.1 else [])     # some write a cache
            steps.append({"op": "predict", "function": f"f{rng.integers(4)}", "id": i,
                          "in": {"c": "chunk", **{f"i{k}": b for k, b in enumerate(reads)}},
                          "out": {f"o{k}": b for k, b in enumerate(writes)},
                          "states": [s for s in ("s[0]", "s[1]") if rng.random() < 0.4]})
        elif kind < 0.6:
            rebind = bool(rng.random() < 0.5)
            steps.append({"op": "host.kv_store", "in": [f"kv[{rng.integers(2)}]", str(rng.choice(available)), "chunk"],
                          "attrs": {"id": i, "rebind": rebind}})
            if rebind or rng.random() < 0.5:
                steps[-1]["out"] = steps[-1]["in"][:1]
            outs = []
        elif kind < 0.7:
            steps.append({"op": "host.sample", "in": [str(rng.choice(available))], "out": outs[:1]})
            outs = outs[:1]
        elif kind < 0.85:
            outs = outs[-1:]
            steps.append({"op": "host.kv_window", "in": [f"kv[{rng.integers(2)}]", "chunk"], "out": outs})
        else:
            reads = [b for b in reads if not b.startswith("kv")]
            steps.append({"op": "host.mix", "in": reads, "out": outs, "attrs": {"id": i, "n": len(outs)}})
        available += [b for b in outs if b not in available]
    return steps


def test_a_staged_run_ends_as_the_program_run_chunk_by_chunk(monkeypatch):
    """2,000 random step programs on a fake runtime, each over 1 to 4 chunks: run stage by stage, keeping each chunk's
    bindings or not, every persistent binding and every kept binding ends as the program run as written, chunk by
    chunk, leaves it; not kept, no chunk's binding is left; and no two on-demand functions are ever loaded at once."""
    def kv_store(session, args, attrs):
        cache = args[0].copy() if attrs["rebind"] else args[0]
        cache[int(args[2][0])] = mixed(attrs["id"], args[1:2])
        return [cache]

    monkeypatch.setitem(prototype.HOST, "host.kv_store", kv_store)
    monkeypatch.setitem(prototype.HOST, "host.kv_window", lambda session, args, attrs: [seen(*args)])
    monkeypatch.setitem(prototype.HOST, "host.mix", lambda session, args, attrs: [
        np.array([mixed(attrs["id"] + k, args)]) for k in range(attrs["n"])])
    persistent = {"kv[0]": np.arange(1, 5), "kv[1]": np.arange(5, 9), "s[0]": np.array([3]), "s[1]": np.array([4])}
    loads = {f"f{k}": "on_demand" if k % 2 else "eager" for k in range(4)}
    rng, staged, shared = np.random.default_rng(0), 0, 0
    for _ in range(2000):
        program = random_program(rng)
        chunks = [{"tokens": np.array([100 + c]), "position": np.array([64 * c]), "chunk": np.array([c])}
                  for c in range(rng.integers(1, 5))]
        reference = FakeSession(FakeRuntime(loads), program, persistent)
        want = in_order(reference, chunks)
        for keep in (True, False):
            session = FakeSession(FakeRuntime(loads), program, persistent)
            got = [{b: v for b, v in values.items() if b not in persistent}
                   for values in session._run("p", chunks, keep=keep)]
            assert all(np.array_equal(session.persistent[b], reference.persistent[b]) for b in persistent), program
            if keep:
                assert all(g.keys() == w.keys() and all(np.array_equal(g[b], w[b]) for b in w)
                           for g, w in zip(got, want, strict=True)), program
            else:
                assert not any(got), program
            assert session.runtime.most <= 1, program
        stages = prototype.stages(program, persistent)
        staged += len(stages) > 1
        shared += any(len({n for n, group in enumerate(stages) for s in group if b in prototype._footprint(s)[0]}) > 1
                      and any(s["op"] == "host.kv_store" and s["in"][0] == b for s in program)
                      for b in ("kv[0]", "kv[1]"))
    assert staged > 600 and shared > 150, (staged, shared)      # 809, and 225 that read a cache in later stages


def test_a_failed_run_leaves_no_on_demand_function_beside_the_next():
    """A run that fails in its second function's stage leaves that function loaded; the next run releases it before
    it loads its first, so no two on-demand functions are loaded at once. (The failed run leaves the states part-way,
    so only the memory rule is checked.)"""
    runtime = FakeRuntime({"f1": "on_demand", "f3": "on_demand"})
    session = FakeSession(runtime, [
        {"op": "predict", "function": "f1", "id": 0, "in": {"x": "tokens"}, "out": {"y": "h"}, "states": []},
        {"op": "predict", "function": "f3", "id": 1, "in": {"x": "h"}, "out": {"y": "h2"}, "states": []}], {})
    chunks, calls = [{"tokens": np.array([c])} for c in range(2)], []

    def failing(step, bindings):
        calls.append(step["function"])
        if len(calls) == 3:
            runtime.model(step["function"])         # loaded, then its call fails
            raise RuntimeError("the call failed")
        return FakeSession.predict(session, step, bindings)

    session.predict = failing
    with pytest.raises(RuntimeError, match="the call failed"):
        session._run("p", chunks)
    assert calls == ["f1", "f1", "f3"] and set(runtime.models) == {"f3"}
    del session.predict
    session._run("p", chunks)
    assert runtime.most == 1 and not runtime.models


def test_releasing_functions_changes_no_result(tiny):
    """Two prompts on one session, the second after decoding the first, give logits and states bitwise equal to the
    same session on a runtime that never releases a function (Core ML's CPU is deterministic): no state is lost,
    stale or swapped at a release, whatever its effect on the logits."""
    path, _, _ = tiny
    runs = []
    for release in (True, False):
        runtime = prototype.Runtime(path, "cpu_only")
        if not release:
            runtime.hold = lambda keys: None
        session = prototype.Session(runtime)
        logits = session.generate(PROMPT, 3)[1]
        session.prefill(PROMPT[5:40])                # at position 82, in the cache's second half
        logits += [session.decode(t)[0] for t in (11, 12)]
        runs.append((logits, dict(session.persistent)))
    (a, held_a), (b, held_b) = runs
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert held_a.keys() == held_b.keys()
    assert all(np.array_equal(np.asarray(held_a[k], np.float32), np.asarray(held_b[k], np.float32)) for k in held_a)


def test_core_ml_carries_the_states_from_prefill_into_decode(tiny):
    """After the chunked prefill on Core ML's CPU, every conv and recurrent state the session holds and every KV cache
    is within 1e-1 of the interpreter's in float32, relative to its largest value; again after decode steps, which take
    the states the prefill returned. Measured: states within
    1.7e-2, the KV caches 4.9e-2, where the interpreter with every value rounded to its declared fp16 is 2.9e-2 off; a
    lost or misplaced state is off by its whole size. (The logits at this size barely see a lost recurrent state, so
    this checks the states themselves.)"""
    path, work, _ = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    core, ref = prototype.Session(runtime), InterpretedSession(runtime, work)

    def compare():
        assert core.persistent.keys() == ref.persistent.keys() and not core.mlstates
        for b, v in core.persistent.items():
            want = np.asarray(ref.persistent[b], np.float32).reshape(-1)
            err = np.abs(np.asarray(v, np.float32).reshape(-1) - want).max() / np.abs(want).max()
            assert err < 1e-1, (b, err)

    for session in (core, ref):
        session.prefill(PROMPT[:-1])
    compare()
    for token in (PROMPT[-1], 7, 9):
        for session in (core, ref):
            session.decode(token)
    compare()


def test_generation_stops_and_the_kv_capacity_bounds_a_session(tiny):
    """Generation stops at a stop token; a decode step or a prefill that would pass the KV capacity is refused before
    any call runs, so the states still match the position."""
    path, _, _ = tiny
    runtime = prototype.Runtime(path, "cpu_only")
    tokens, _ = prototype.Session(runtime).generate(PROMPT, 4)
    assert prototype.Session(runtime).generate(PROMPT, 4, stop={tokens[1]})[0] == tokens[:2]
    calls = []

    class Counted(prototype.Session):
        def predict(self, step, bindings):
            calls.append(step["function"])
            return super().predict(step, bindings)

    session = Counted(runtime)
    session.position = 127
    session.decode(5)
    made = len(calls)
    with pytest.raises(BundleError, match="would overflow"):
        session.decode(5)
    with pytest.raises(BundleError, match="would overflow"):
        Counted(runtime).prefill(list(range(2, 131)))
    assert len(calls) == made and session.position == 128
    with pytest.raises(BundleError, match="empty prompt"):
        prototype.Session(runtime).generate([], 1)


def test_the_sampler_draws_from_the_tokens_it_keeps():
    """`top_k` 1, a tiny `top_p` or temperature 0 is greedy; otherwise draws follow the probabilities, over
    `temperature`, of the tokens `top_k` and `top_p` keep."""
    logits = np.random.default_rng(0).standard_normal((4, 50)).astype(np.float32)
    for sample in (prototype.sampler(top_k=1), prototype.sampler(top_p=1e-6), prototype.sampler(temperature=0)):
        assert (sample(logits) == prototype.greedy(logits)).all()
    row = np.log(np.array([[0.5, 0.3, 0.15, 0.05]], np.float32))
    for kwargs, want in (({}, [0.5, 0.3, 0.15, 0.05]), ({"top_p": 0.7}, [0.625, 0.375, 0, 0]),
                         ({"top_k": 3}, np.array([0.5, 0.3, 0.15, 0]) / 0.95),
                         ({"temperature": 0.5}, np.array([0.25, 0.09, 0.0225, 0.0025]) / 0.365)):
        draw = prototype.sampler(seed=1, **kwargs)
        counts = np.bincount([int(draw(row)[0]) for _ in range(4000)], minlength=4) / 4000
        np.testing.assert_allclose(counts, want, atol=0.03, err_msg=str(kwargs))


def test_soliton_run(tiny, tmp_path, capsys):
    """`soliton run` prints the greedy continuation without its stop token (the tokenizer's end token or one of the
    manifest's end-of-text ids), and at the KV capacity what it generated; it samples, or wraps the prompt in the chat
    template, on request; it refuses an empty prompt, one longer than the capacity and a path that is not a bundle,
    before loading anything."""
    path, _, _ = tiny
    tokenizer = load_tokenizer(path / "tokenizer")
    stop = set(tokenizer.eos_token_ids)

    def cli(*argv):
        capsys.readouterr()
        return run("run", path, "--units", "cpu_only", *argv), capsys.readouterr()

    def words(tokens):
        return " ".join(f"w{t}" for t in tokens)

    want, _ = prototype.Session(prototype.Runtime(path, "cpu_only")).generate(PROMPT, 4, stop=stop)
    want = want[:-1] if want[-1] in stop else want
    code, out = cli("--prompt", words(PROMPT), "--max-tokens", 4)
    assert code == 0 and out.out == tokenizer.decode(want) + "\n", out
    assert f"[{len(PROMPT)} prompt tokens, {len(want)} generated, ending at " in out.err
    assert "packaged before" not in out.err       # its manifest records the checkpoint's (no) end-of-text ids
    code, out = cli("--prompt", words((PROMPT * 2)[:126]), "--max-tokens", 8)
    assert code == 0 and "3 generated, ending at the KV capacity (128 positions)" in out.err, out
    code, greedy = cli("--prompt", words(PROMPT), "--max-tokens", 4)
    code_s, sampled = cli("--prompt", words(PROMPT), "--max-tokens", 4, "--sample")
    assert code == code_s == 0 and sampled.out != greedy.out
    chat = tokenizer.apply_chat_template([{"role": "user", "content": "w5 w6"}], add_generation_prompt=True)
    code, out = cli("--prompt", "w5 w6", "--max-tokens", 2, "--chat")
    assert code == 0 and f"[{len(chat)} prompt tokens" in out.err and len(chat) != 2
    assert cli("--prompt", "", "--max-tokens", 2)[0] == 2
    assert cli("--prompt", "w5", "--max-tokens", 0)[0] == 2
    code, out = cli("--prompt", words((PROMPT * 2)[:129]))
    assert code == 1 and "the prompt is 129 tokens" in out.err
    assert run("run", tmp_path / "none.soliton", "--prompt", "w5") == 1
    tokens, _ = prototype.Session(prototype.Runtime(path, "cpu_only")).generate(PROMPT, 4)
    assert not set(tokens[:2]) & stop               # so the manifest's id, not the tokenizer's, stops it
    copy = tmp_path / "eos.soliton"
    shutil.copytree(path, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["eos_token_ids"] = [tokens[1]]
    (copy / "manifest.json").write_text(json.dumps(manifest))
    capsys.readouterr()
    assert run("run", copy, "--units", "cpu_only", "--prompt", words(PROMPT), "--max-tokens", 4) == 0
    out = capsys.readouterr()
    assert out.out == tokenizer.decode(tokens[:tokens.index(tokens[1])]) + "\n", out
    assert "ending at the end of text" in out.err
    del manifest["eos_token_ids"]                   # as a bundle packaged before the field
    (copy / "manifest.json").write_text(json.dumps(manifest))
    assert run("run", copy, "--units", "cpu_only", "--prompt", words(PROMPT), "--max-tokens", 1) == 0
    assert "was packaged before bundles recorded the checkpoint's end-of-text ids" in capsys.readouterr().err


def predict(component):
    return next(s for s in component["step_programs"]["decode_t128"] if s["op"] == "predict")


def step(component, op):
    return next(s for s in component["step_programs"]["decode_t128"] if s["op"] == op)


def state(component, kind):
    return next(s for s in component["states"] if s["kind"] == kind)


class HeldStates:
    """A fake function with Core ML states, as those of a bundle written before states were inputs: a call returns the
    sum of its states and adds one to each."""

    def make_state(self):
        return HeldState()

    def predict(self, feed, state):
        out = {"y": sum(v.copy() for v in state.values.values())}
        for v in state.values.values():
            v += 1
        return out


class HeldState:
    def __init__(self):
        self.values = {}

    def write_state(self, name, value):
        self.values[name] = np.array(value, np.float32)

    def read_state(self, name):
        return self.values[name].copy()


def test_core_ml_states_outlive_their_function_and_another_grouping_is_refused():
    """A bundle whose functions hold their states as Core ML states still runs: the states one function's calls left
    are read out when it is released and written into the next function's MLState; states a step binds in another
    grouping than the step that made them (another order here) would start from zero, and are refused."""
    ports = [{"name": n, "shape": [1]} for n in ("s", "t")]
    runtime = types.SimpleNamespace(functions={f: {"states": ports} for f in ("sb00.prefill", "sb00.decode")},
                                    model=lambda key: HeldStates())
    session = object.__new__(prototype.Session)
    session.runtime, session.mlstates = runtime, {}

    def call(function, *states):
        return session.predict({"function": function, "in": {}, "out": {"y": "h"}, "states": list(states)}, {})["h"]

    assert [float(call("sb00.prefill", "s[0]", "s[1]")[0]) for _ in range(2)] == [0, 2]
    session.read_out({"sb00.prefill"})
    assert float(call("sb00.decode", "s[0]", "s[1]")[0]) == 4
    with pytest.raises(BundleError, match="would start from zero"):
        call("sb00.decode", "s[1]", "s[0]")


@pytest.mark.parametrize("change, message", [
    (lambda c: c["step_programs"]["decode_t128"].insert(0, {"op": "host.decay_scale"}), "host op host.decay_scale"),
    (lambda c: predict(c).update(repeat=2), "predict steps with repeat"),
    (lambda c: state(c, "kv").update(pattern="state_blend"), "KV pattern state_blend"),
    (lambda c: state(c, "recurrent").update(decay="scaled"), "scaled decay"),
    (lambda c: step(c, "host.kv_store").update(pattern="state_blend"), "host.kv_store pattern state_blend"),
    (lambda c: step(c, "host.logits_merge").update({"in": {"a": "h_out"}}), "named host-step bindings"),
    (lambda c: step(c, "host.kv_store").update(out=["alias"]), "host.kv_store results bound to another name"),
])
def test_a_runtime_refuses_what_it_does_not_implement(tiny, tmp_path, change, message):
    path, _, _ = tiny
    copy = tmp_path / "copy.soliton"
    shutil.copytree(path, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    change(manifest["components"][0])
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match=message):
        prototype.Runtime(copy, "cpu_only")


def test_a_bundle_with_a_drafter_runs_its_text_as_before(tiny, drafted):
    """The drafter's component beside the text's (ADR-045): the runtime reads the bundle, and greedy generation through
    the chunked prefill and decode gives the same tokens and logits as the bundle without it, bit for bit (the text's
    packages are the same; Core ML's CPU is deterministic)."""
    def run_bundle(path):
        return prototype.Session(prototype.Runtime(path, "cpu_only")).generate(PROMPT, 6)
    want_tokens, want_logits = run_bundle(tiny[0])
    tokens, logits = run_bundle(drafted[0])
    assert tokens == want_tokens
    assert all(np.array_equal(a, b) for a, b in zip(logits, want_logits, strict=True))


def test_a_drafter_reads_the_texts_caches_and_drafts_as_mlx_does(borrowing):
    """The drafter's session on the text's caches as they fill, on Core ML's CPU in fp16: from the hidden row of the
    text's last row, its first guess, and from its own, two more, each at that row's position. Its rows are MLX's over
    the same caches within fp16's error, its token the one of its clusters' that its own scores and row pick, and it
    writes none of the caches."""
    path, _, checkpoint = borrowing
    text = prototype.Session(prototype.Runtime(path, "cpu_only"))
    drafts = prototype.Session(prototype.Runtime(path, "cpu_only", component="assistant"), lender=text)
    assert drafts.persistent and all(drafts.persistent[b] is text.persistent[b] for b in drafts.persistent)
    model = assistant.load_model(checkpoint.parent / "drafter", loaded(checkpoint, GEMMA4))
    ours, main = model.assistant, model.language_model.model
    with mx.stream(mx.cpu):
        table = np.array(main.embed_tokens(mx.arange(VOCAB)).astype(mx.float32))
        ours.set_dtype(mx.float32)
        main.norm.set_dtype(mx.float32)
        text.prefill(PROMPT[:9])
        for position in range(9, 16):                                     # past the window of 12
            step = {"tokens": np.array([PROMPT[position]], np.int32), "position": np.array(position, np.int32)}
            hidden = text.run("decode_t128", step)["h_out"]
            text.position += 1
            before = {b: x.copy() for b, x in drafts.persistent.items()}
            kv = {kind: tuple(mx.array(before[f"kv_{r}[{b}]"][:, :, 0].transpose(0, 2, 1)[:, None], mx.float32)
                              for r in "kv") for kind, b in (("sliding_attention", 4), ("full_attention", 5))}
            read = {k: (np.arange(128) <= position) & (np.arange(128) > position - w)
                    for k, w in (("sliding_attention", 12), ("full_attention", 128))}
            masks = {k: mx.array(np.where(x, 0, -np.inf).astype(np.float32))[None, None, None] for k, x in read.items()}
            token, h = PROMPT[position + 1], main.norm(mx.array(hidden[0, :, 0].T[None], mx.float32))
            for program in ("extend_t128", "draft_t128", "draft_t128"):
                out = drafts.run(program, {**step, "tokens": np.array([token], np.int32), "h": hidden})
                want = ours(mx.array(table[token])[None, None] * main.embed_scale, h, kv, masks, mx.array(position))
                for b, w in zip(("h_out", "cluster_scores_0", "cluster_rows_0"), want, strict=True):
                    w = np.array(w).reshape(-1)
                    assert np.abs(out[b].reshape(-1) - w).max() <= 5e-2 * np.abs(w).max(), (position, program, b)
                picked = prototype.cluster_sample(drafts, [out["cluster_scores_0"], out["cluster_rows_0"]],
                                                  {"clusters": 32, "top": 4}, "host/assistant_clusters")
                assert out["next_token"].tolist() == picked[0].tolist()
                token, hidden = int(out["next_token"][0]), out["h_out"]
                h = mx.array(hidden[0, :, 0].T[None], mx.float32)
            assert all(np.array_equal(before[b], x) for b, x in drafts.persistent.items())


def test_a_component_that_reads_anothers_caches_needs_a_session_of_its(borrowing, tmp_path):
    path, _, _ = borrowing
    runtime = prototype.Runtime(path, "cpu_only", component="assistant")
    text = prototype.Session(prototype.Runtime(path, "cpu_only"))
    for lender in (None, prototype.Session(runtime, lender=text)):
        with pytest.raises(BundleError, match="is a state of component text"):
            prototype.Session(runtime, lender=lender)

    def writes(component):
        component["step_programs"]["draft_t128"].append({"op": "host.kv_store", "pattern": "readonly_io", "in": [
            "kv_k[4]", "h_out", "position"], "attrs": {}})
    copy = tmp_path / "writes.soliton"
    shutil.copytree(path, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    writes(next(c for c in manifest["components"] if c["name"] == "assistant"))
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="steps that write another component's states"):
        prototype.Runtime(copy, "cpu_only", component="assistant")


def test_a_two_part_bundle_gives_mlxs_logits_when_the_interpreter_runs_each_call(two_part):
    """ADR-052: the manifest's recurrent states hold both halves, `two_part`; the session carries both through the
    prefill's chunks into decode, and in float32 the step programs give MLX's logits, as a plain bundle's do."""
    path, work, model = two_part
    manifest = json.loads((path / "manifest.json").read_text())
    recurrent = state(manifest["components"][0], "recurrent")
    assert recurrent["decay"] == "two_part" and recurrent["names"] == ["recurrent", "recurrent_lo"]
    step = predict(manifest["components"][0])
    bound = [b for b in step["in"].values() if b in step["out"].values()]
    assert bound[:3] == ["conv[0]", "recurrent[0]", "recurrent_lo[0]"], bound
    runtime = prototype.Runtime(path, "cpu_only")
    assert not prototype.unsupported(runtime.component)
    session = InterpretedSession(runtime, work)
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, _ = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 2e-3 and all(agree), (errs, agree)


def test_core_ml_runs_a_two_part_bundle_within_fp16s_error(two_part):
    """On Core ML's CPU in fp16, as a plain bundle (test_core_ml_runs_the_bundle_within_fp16s_error): every step
    within 1e-1 of MLX in float32, the argmax MLX's wherever that error cannot change it."""
    path, _, model = two_part
    session = prototype.Session(prototype.Runtime(path, "cpu_only"))
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, margins = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 1e-1 and all(a or m < 2 * e for a, m, e in zip(agree, margins, errs, strict=True)), \
        (errs, agree, margins)


def test_the_runtime_takes_two_part_decay_and_refuses_the_others(two_part, tmp_path):
    """two_part is the device's alone (ADR-052), so the runtime reads it; any other decay but plain it refuses."""
    path, _, _ = two_part
    copy = tmp_path / "copy.soliton"
    shutil.copytree(path, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    state(manifest["components"][0], "recurrent").update(decay="scaled")
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="scaled decay"):
        prototype.Runtime(copy, "cpu_only")


def test_shared_and_windowed_kv_give_mlxs_logits_when_the_interpreter_runs_each_call(gemma4):
    """The gemma4 bundle's step programs, host ops and session, in float32: 79 tokens in two chunks, both past the
    window of 12, then six decode steps, each step's logits within 2e-3 of MLX's and its argmax MLX's; the same tokens
    by decode steps alone. A prefill runs in a stage per call, and only the calls of the two segments that own KV
    caches: no step reads what the two after them make."""
    path, work, model = gemma4
    runtime = prototype.Runtime(path, "cpu_only")
    session = InterpretedSession(runtime, work)
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, _ = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 2e-3 and all(agree), (errs, agree)
    staged = session.staged["prefill_t128", False]
    assert [[s["function"] for s in group if s["op"] == "predict"] for group in staged] == [
        [], ["sb00.prefill_t128"], ["sb01.prefill_t128"]]
    session = InterpretedSession(runtime, work)
    session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
    assert session.generate(PROMPT, 6)[0] == tokens


@pytest.mark.parametrize("prefill", [True, False])
def test_core_ml_runs_a_bundle_of_shared_and_windowed_kv_within_fp16s_error(gemma4, prefill):
    """As test_core_ml_runs_the_bundle_within_fp16s_error, of the gemma4 bundle, whose fp16 error is 7e-3 here."""
    path, _, model = gemma4
    session = prototype.Session(prototype.Runtime(path, "cpu_only"))
    if not prefill:
        session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
    tokens, logits = session.generate(PROMPT, 6)
    errs, agree, margins = errors(model, PROMPT, tokens, logits)
    assert max(errs) < 3e-2 and all(a or m < 2 * e for a, m, e in zip(agree, margins, errs, strict=True)), \
        (errs, agree, margins)


def test_a_bundle_of_joined_caches_runs_as_the_one_of_each_apart(gemma4, joined):
    """Fewer host steps and call ports, over several caches each (P10b); the interpreter's logits the same bits, a
    prefill's stages the same, and Core ML's logits within its fp16 error of MLX's."""
    steps = {name: json.loads((path / "manifest.json").read_text())["components"][0]["step_programs"]["decode_t128"]
             for name, (path, _, _) in (("apart", gemma4), ("joined", joined))}
    kinds = {name: collections.Counter(s["op"] for s in program) for name, program in steps.items()}
    assert (kinds["apart"]["host.kv_window"], kinds["joined"]["host.kv_window"]) == (8, 6)
    assert kinds["joined"]["host.kv_store"] < kinds["apart"]["host.kv_store"] == 12
    runs = [InterpretedSession(prototype.Runtime(path, "cpu_only"), work) for path, work, _ in (gemma4, joined)]
    (tokens, want), (again, got) = (session.generate(PROMPT, 6) for session in runs)
    assert tokens == again
    np.testing.assert_array_equal(np.stack(got), np.stack(want))
    assert len(runs[0].staged["prefill_t128", False]) == len(runs[1].staged["prefill_t128", False])
    tokens, logits = prototype.Session(prototype.Runtime(joined[0], "cpu_only")).generate(PROMPT, 6)
    errs, agree, margins = errors(joined[2], PROMPT, tokens, logits)
    assert max(errs) < 3e-2 and all(a or m < 2 * e for a, m, e in zip(agree, margins, errs, strict=True)), errs
