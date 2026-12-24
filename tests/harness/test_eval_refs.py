"""soliton_harness.eval: reference mode (fp32 activations, TF32 off) and the reference cache (ADR-019)."""
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys
import tracemalloc

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3_5

from soliton_harness import cli
from soliton_harness.eval import prompts, reference, refs


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 128)
        self.norm = nn.RMSNorm(128)
        self.proj = nn.Linear(128, 192)

    def __call__(self, tokens):
        return self.proj(self.norm(self.embed(tokens)))


def quantized(model):
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def f64(array):
    return np.array(array.astype(mx.float32)).astype(np.float64)  # exact for bf16, fp16 and fp32


def dequantized(layer):
    """A quantized layer's weights in float64, dequantized exactly."""
    scales, biases = layer.scales.astype(mx.float32), layer.biases.astype(mx.float32)
    return f64(mx.dequantize(layer.weight, scales, biases, group_size=64, bits=4))


def float64_forward(model, tokens):
    x = dequantized(model.embed)[tokens]
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + model.norm.eps) * f64(model.norm.weight)
    return x @ dequantized(model.proj).T + f64(model.proj.bias)


def error(model, tokens):
    with mx.stream(mx.cpu):  # the CPU has no TF32 mode
        out = f64(model(mx.array(tokens)))
    exact = float64_forward(model, tokens)
    return np.abs(out - exact).max() / np.abs(exact).max()


def test_reference_precision_keeps_the_weights_and_computes_in_fp32():
    mx.random.seed(0)
    model, tokens = quantized(Tiny()), [3, 17, 255, 0, 64]
    stock = error(model, tokens)
    codes, scales = model.proj.weight, model.proj.scales
    assert reference.to_reference_precision(model) == 4  # the norm, the bias, the embedding's scales and biases
    assert model.proj.weight is codes and model.proj.scales is scales  # quantized matmuls promote these
    assert {model.norm.weight.dtype, model.proj.bias.dtype, model.embed.scales.dtype} == {mx.float32}
    assert error(model, tokens) < 1e-5 < stock


@pytest.mark.parametrize("setting, full_fp32", [("0", True), ("1", False)])
def test_the_matmul_check_sees_tf32(setting, full_fp32):
    code = "from soliton_harness.eval import reference; print(reference.tf32_error())"
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MLX_ENABLE_TF32": setting},
                         capture_output=True, text=True, check=True)
    assert (float(out.stdout) <= reference.TF32_LIMIT) == full_fp32


def tiny_qwen3_5(layers=4, hidden=128):
    """A random hybrid model (three DeltaNet layers, one attention layer, by default), quantized like the target."""
    text = {"model_type": "qwen3_5_text", "hidden_size": hidden, "intermediate_size": 2 * hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 256,
            "linear_num_value_heads": 2, "linear_num_key_heads": 1, "linear_key_head_dim": 64,
            "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
            "rope_parameters": {"rope_theta": 100000.0, "partial_rotary_factor": 0.25, "rope_type": "default"}}
    mx.random.seed(0)
    return quantized(qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text})))


def test_teacher_forced_and_greedy_agree_on_a_hybrid_model():
    model, tokens = tiny_qwen3_5(), [int(t) for t in np.random.default_rng(0).integers(0, 256, 40)]
    with pytest.raises(reference.PrecisionError):
        reference.teacher_forced(model, tokens, 8)  # stock precision: bf16 logits
    reference.to_reference_precision(model)
    logprobs = reference.teacher_forced(model, tokens, 8)
    assert logprobs.shape == (8, 256) and logprobs.dtype == mx.float32
    assert mx.abs(mx.logsumexp(logprobs, axis=-1)).max().item() < 1e-5
    continuation, margins = reference.greedy(model, tokens, 6)
    assert len(continuation) == len(margins) == 6 and min(margins) >= 0
    assert continuation[0] == mx.argmax(logprobs[-1]).item()


def traced_peak(run):
    """What `run()` returns and the peak of the memory Python's allocators trace while it runs (numpy's included)."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = run()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def long_text():
    """A tiny hybrid model in reference precision and a text long enough for many chunks."""
    model = tiny_qwen3_5()
    reference.to_reference_precision(model)
    return model, [int(t) for t in np.random.default_rng(1).integers(0, 256, 1100)]


def test_a_chunked_pass_holds_its_rows_once():
    """EXP-0070: each chunk's rows go into one array as the chunk finishes, rather than a list concatenated at the
    end, which held them twice (at the 27B's long-v1, 1,280 x 248,320 per text, 1.27 GB more)."""
    model, tokens = long_text()
    rows = list(range(100, 1100))
    (lp, hidden), peak = traced_peak(lambda: reference.chunked(model, tokens, rows, 64))
    assert lp.shape == (1000, 256) and lp.dtype == np.float32 and hidden is None
    assert peak < 1.5 * lp.nbytes, (peak, lp.nbytes)
    again = np.concatenate([v for v, _ in reference.chunks(model, tokens, rows, 64) if v is not None])
    assert np.array_equal(lp, again)                                 # the same rows, bit for bit


def test_the_repeat_is_compared_chunk_by_chunk():
    """EXP-0070: the reproducibility repeat of a chunked pass is compared with the first pass as it goes, holding one
    chunk, not a second copy of every row; its value is the one comparison of the two arrays gives, NaN included."""
    model, tokens = long_text()
    rows = list(range(100, 1100))
    lp, _ = reference.chunked(model, tokens, rows, 64)
    repeat, peak = traced_peak(lambda: reference.repeat_difference(model, tokens, rows, 64, lp))
    assert repeat == float(np.abs(lp - reference.chunked(model, tokens, rows, 64)[0]).max()) == 0.0
    assert peak < 0.5 * lp.nbytes, (peak, lp.nbytes)
    shifted = lp.copy()
    shifted[500, 7] += 0.25
    assert reference.repeat_difference(model, tokens, rows, 64, shifted) == pytest.approx(0.25)
    shifted[999, 0] = np.nan
    assert np.isnan(reference.repeat_difference(model, tokens, rows, 64, shifted))


def via_generate_step(model, tokens, count, prefill_step_size=2048):
    """mlx-lm's generate_step's greedy continuation and margins, as the builder took them before EXP-0070."""
    from mlx_lm.generate import generate_step

    continuation, margins = [], []
    for token, logprobs in generate_step(mx.array(tokens), model, max_tokens=count,
                                         prefill_step_size=prefill_step_size):
        top = mx.sort(mx.topk(logprobs, 2))
        continuation.append(token)
        margins.append((top[1] - top[0]).item())
    return continuation, margins


def test_greedy_prefills_layer_by_layer_with_generate_steps_values(monkeypatch):
    """EXP-0070: greedy's prompt prefill is evaluated one decoder layer at a time, holding about two thirds of what
    generate_step's one-step prefill holds at 32 layers (at the 27B that one step ran out of Metal memory on a
    1,482-token prompt); its continuation and margins are generate_step's, bit for bit, over several prefill steps
    too."""
    model = tiny_qwen3_5(layers=32, hidden=256)
    reference.to_reference_precision(model)
    tokens = [int(t) for t in np.random.default_rng(2).integers(0, 256, 1500)]
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    mine = reference.greedy(model, tokens, 2)
    layered = mx.get_peak_memory() - base
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    theirs = via_generate_step(model, tokens, 2)
    whole = mx.get_peak_memory() - base
    assert mine == theirs
    assert layered < 0.8 * whole, (layered, whole)
    monkeypatch.setattr(reference, "PREFILL_STEP", 256)
    assert reference.greedy(model, tokens, 3) == via_generate_step(model, tokens, 3, prefill_step_size=256)
    assert reference.greedy(model, tokens[:1], 3) == via_generate_step(model, tokens[:1], 3)


def chunked_as_before(model, tokens, rows, chunk):
    """The chunk loop as the builder ran it before EXP-0070, each chunk evaluated as one graph."""
    from mlx_lm.models.cache import make_prompt_cache

    cache, out = make_prompt_cache(model), []
    for start in range(0, len(tokens), chunk):
        part = tokens[start:start + chunk]
        keep = [p - start for p in rows if start <= p < start + len(part)]
        logits = model(mx.array(part)[None], cache=cache)[0]
        kept = []
        if keep:
            selected = logits[mx.array(keep)]
            kept = [selected - mx.logsumexp(selected, axis=-1, keepdims=True)]
        mx.eval(*kept, [c.state for c in cache])
        if kept:
            out.append(np.array(kept[0]))
        del logits, kept
        mx.clear_cache()
    return np.concatenate(out), None


def test_a_chunked_pass_is_evaluated_one_layer_at_a_time():
    """EXP-0070: each chunk of a chunked pass is evaluated one decoder layer at a time, holding about half of what the
    chunk evaluated as one graph holds at 32 layers (at the 27B, long-v1's chunks ran out of Metal memory); its rows
    are the one-graph loop's, bit for bit."""
    model = tiny_qwen3_5(layers=32, hidden=256)
    reference.to_reference_precision(model)
    tokens = [int(t) for t in np.random.default_rng(4).integers(0, 256, 1500)]
    rows = list(range(900, 1500))
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    lp, peak = {}, {}
    for name, run in (("layered", reference.chunked), ("one graph", chunked_as_before)):
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        lp[name] = run(model, tokens, rows, 512)[0]
        peak[name] = mx.get_peak_memory() - base
    assert np.array_equal(lp["layered"], lp["one graph"])           # bit for bit
    assert peak["layered"] < 0.75 * peak["one graph"], peak


def build_tiny(monkeypatch, tmp_path, model, texts, protocol):
    """reference.build with `model` loaded in place of a checkpoint, on `texts` given as token ids. TF32 is not
    checked: every value compared is computed in this process."""
    import mlx_lm

    monkeypatch.setattr(mlx_lm, "load", lambda path: (model, None))
    monkeypatch.setattr(reference, "tf32_error", lambda: 0.0)
    job = {"items": [{"mode": "ids", "ids": t} for t in texts], "protocol": protocol}
    return reference.build(tmp_path, job, tmp_path, log=lambda line: None)


def test_a_chunked_sets_build_holds_one_texts_log_probabilities_at_a_time(monkeypatch, tmp_path):
    """EXP-0070: building a chunked set (the document sets) holds one text's fp32 log-probabilities at a time, about
    once, with their float16 copy: a pass writes them into one array, the first text's repeat is compared chunk by
    chunk, and a text's arrays are released before the next text's pass. Before, the first text's pass and repeat held
    them about four times, and the next text's pass ran beside them (at the 27B's long-v1, 1.27 GB a text). The values
    are unchanged."""
    model, tokens = long_text()
    texts = [tokens, [int(t) for t in np.random.default_rng(3).integers(0, 256, 1100)]]
    protocol = refs.document_protocol([100, 100], 1000, chunk=64)
    build, peak = traced_peak(lambda: build_tiny(monkeypatch, tmp_path, model, texts, protocol))
    lp = [reference.chunked(model, t, list(range(100, 1100)), 64)[0] for t in texts]
    assert peak < 2.2 * lp[0].nbytes, (peak, lp[0].nbytes)
    assert [p["repeat_max_abs_diff"] for p in build["prompts"]] == [0.0, None]
    assert np.array_equal(np.load(tmp_path / "logprobs.npy"), np.stack(lp).astype(np.float16))


def test_each_greedy_continuation_starts_with_the_buffer_cache_empty(monkeypatch, tmp_path):
    """EXP-0070: a text evaluated from one pass (the oracle prompts) has its two passes' buffers released before its
    greedy continuation, and the next text the continuation's; before, the continuation ran beside both passes'
    cached buffers (at the 27B, on a 1,482-token prompt, out of Metal memory). The values are unchanged."""
    model, tokens = long_text()
    texts = [tokens[:400], tokens[400:800]]
    mx.synchronize()
    mx.clear_cache()
    first = reference.teacher_forced(model, texts[0], 1)            # the two passes as build ran them before
    mx.eval(first)
    mx.abs(first - reference.teacher_forced(model, texts[0], 1)).max().item()
    mx.synchronize()
    left = mx.get_cache_memory()
    mx.clear_cache()
    seen, original = [], reference.greedy

    def watched(model, tokens, count):
        seen.append(mx.get_cache_memory())
        return original(model, tokens, count)

    monkeypatch.setattr(reference, "greedy", watched)
    build = build_tiny(monkeypatch, tmp_path, model, texts, refs.oracle_protocol(2))
    assert len(seen) == 2 and max(seen) <= left // 10, (seen, left)
    assert [p["repeat_max_abs_diff"] for p in build["prompts"]] == [0.0, 0.0]
    assert [p["continuation"] for p in build["prompts"]] == [via_generate_step(model, t, 2)[0] for t in texts]
    assert np.array_equal(np.load(tmp_path / "logprobs.npy")[0], np.array(first).astype(np.float16))


def fake_reference(argv):
    """What reference mode writes, for a one-prompt set."""
    arg = dict(zip(argv[3::2], argv[4::2], strict=True))
    job = json.loads(pathlib.Path(arg["--job"]).read_text())
    out, positions = pathlib.Path(arg["--out"]), job["protocol"]["teacher_forced"]["positions"]
    np.save(out / "logprobs.npy", np.zeros((1, positions, 4), np.float16))
    build = {"settings": {"mode": "fp32", "device": "Device(gpu, 0)", "activations": "float32",
                          "tf32": {"MLX_ENABLE_TF32": "0", "matmul_error": 6e-7, "limit": 1e-5}},
             "versions": {"mlx": importlib.metadata.version("mlx"), "mlx_lm": importlib.metadata.version("mlx-lm")},
             "prompts": [{"index": 0, "tokens": [1, 2]}]}
    (out / "build.json").write_text(json.dumps(build))


def failing(argv):
    raise refs.RefsError("the reference process exited with status 1")


def checkpoint(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "config.json").write_text('{"vocab_size": 4}')
    return folder


def test_an_entry_is_built_once_then_read_from_the_cache(tmp_path):
    ckpt, root = checkpoint(tmp_path), tmp_path / "results"
    folder, meta, built = refs.refs(ckpt, root=root, runner=fake_reference)
    assert built and sorted(p.name for p in folder.iterdir()) == ["logprobs.npy", "meta.json"]
    assert meta["key"]["mode"] == "fp32" and meta["key"]["dataset"] == prompts.revision("v1")
    assert json.loads((folder / "meta.json").read_text()) == meta
    again, cached, built = refs.refs(ckpt, root=root, runner=failing)
    assert (again, cached, built) == (folder, meta, False)
    other, _, built = refs.refs(ckpt, root=root, positions=16, runner=fake_reference)
    assert built and other != folder


def test_a_failed_build_leaves_no_entry(tmp_path):
    with pytest.raises(refs.RefsError):
        refs.refs(checkpoint(tmp_path), root=tmp_path / "results", runner=failing)
    assert list((tmp_path / "results" / "refs").iterdir()) == []


def test_an_entry_with_another_key_is_an_error(tmp_path):
    ckpt, root = checkpoint(tmp_path), tmp_path / "results"
    folder, meta, _ = refs.refs(ckpt, root=root, runner=fake_reference)
    (folder / "meta.json").write_text(json.dumps({**meta, "key": {**meta["key"], "mlx": "0.0.0"}}))
    with pytest.raises(refs.RefsError, match="another key"):
        refs.refs(ckpt, root=root, runner=fake_reference)


def test_the_key_names_every_input():
    v1 = prompts.revision("v1")
    base = refs.key("sha256:aa", v1, refs.protocol(32))
    assert refs.key("sha256:aa", v1, refs.protocol(32)) == base
    others = {refs.key("sha256:bb", v1, refs.protocol(32))[1], refs.key("sha256:aa", v1, refs.protocol(16))[1],
              refs.key("sha256:aa", prompts.revision("oracles-v1"), refs.protocol(32))[1]}
    assert len({base[1], *others}) == 4
    assert set(base[0]) == {"checkpoint_hash", "mlx", "mode", "dataset", "protocol"}


def test_m0_entries_keep_their_keys():
    """M0's protocol is unchanged, so the entries `soliton eval refs <checkpoint>` built before step 1.8 are read
    again (the 27B's v1 entry, 2dc796e8a0f942a1, has this protocol hash)."""
    assert refs.sha256(refs.protocol(32)) == "sha256:08c0ebaf4c65a3eade59e377966f70bfb422faa728265895d41dfdd43fdc8ac8"


def test_prompt_sets_are_pinned():
    assert prompts.revision("v1") == "soliton-prompts/v1@sha256:8beca2b4352040ef"
    assert prompts.revision("oracles-v1") == "soliton-prompts/oracles-v1@sha256:c976405c36e6a9b2"


def test_document_sets_are_pinned_and_refuse_other_texts(monkeypatch):
    from soliton_harness.eval import documents

    parity = documents.texts("parity-v1")
    assert len(parity) == len(documents.DOCUMENT_SETS["parity-v1"]["prefill"]) == 8
    assert len(documents.texts("long-v1")) == 2
    assert documents.revision("parity-v1") == "soliton-documents/parity-v1@sha256:53d8db2db614ba98"
    real = documents._read
    monkeypatch.setattr(documents, "_read", lambda name: {source: text + " " for source, text in real(name).items()})
    with pytest.raises(documents.DatasetError, match="not the pinned ones"):
        documents.texts("parity-v1")


def test_document_sets_do_not_depend_on_the_running_python(monkeypatch, tmp_path):
    """The texts are the kept copies of Python 3.13.7's, whatever this interpreter's own chapters and modules say
    (they were once read from it, which refused every other patch release of 3.13)."""
    import pydoc_data.topics
    import sysconfig

    from soliton_harness.eval import documents

    monkeypatch.setattr(pydoc_data.topics, "topics", {})
    monkeypatch.setattr(sysconfig, "get_paths", lambda *args, **kwargs: {"stdlib": str(tmp_path)})
    for name, spec in documents.DOCUMENT_SETS.items():
        found = documents.texts(name)
        assert documents.digest(found) == spec["sha256"] and len(found) == len(spec["sources"])


@pytest.mark.parametrize("damage, problem", [
    (lambda kept: kept["documents"].pop(), "a source cannot be read"),
    (lambda kept: kept["documents"][0].update(text=kept["documents"][0]["text"][:-1]), "not the pinned ones"),
    (lambda kept: kept["documents"].reverse(), None),
    (lambda kept: kept.clear(), "a source cannot be read"),
])
def test_a_damaged_document_file_is_refused_or_reads_the_same(monkeypatch, tmp_path, damage, problem):
    from soliton_harness.eval import documents

    kept = json.loads((documents.DATA / "long-v1.json").read_text(encoding="utf-8"))
    damage(kept)
    (tmp_path / "long-v1.json").write_text(json.dumps(kept), encoding="utf-8")
    monkeypatch.setattr(documents, "DATA", tmp_path)
    if problem is None:  # the set's sources give the order, not the file
        assert documents.digest(documents.texts("long-v1")) == documents.DOCUMENT_SETS["long-v1"]["sha256"]
    else:
        with pytest.raises(documents.DatasetError, match=problem):
            documents.texts("long-v1")
    (tmp_path / "long-v1.json").write_text("{", encoding="utf-8")
    with pytest.raises(documents.DatasetError, match="a source cannot be read"):
        documents.texts("long-v1")
    with pytest.raises(documents.DatasetError, match="a source cannot be read"):
        documents.texts("parity-v1")  # no file


def test_the_kept_documents_are_python_3_13_7s():
    """On the Python the sets were pinned from, every kept text equals what that interpreter carries."""
    import sysconfig

    from soliton_harness.eval import documents

    if sys.version_info[:3] != (3, 13, 7):
        pytest.skip(f"compares with Python 3.13.7's own texts; this is {sys.version.split()[0]}")
    from pydoc_data.topics import topics

    stdlib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    for name in documents.DOCUMENT_SETS:
        for (kind, source), text in documents._read(name).items():
            if kind == "topic":
                assert topics[source] == text, source
            elif (stdlib / source).is_file():  # not every install carries LICENSE.txt
                assert (stdlib / source).read_text(encoding="utf-8") == text, source


class Words:
    """A tokenizer of whitespace-separated words, with or without a chat template that renders messages verbatim."""

    def __init__(self, template=True):
        self.chat_template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}" if template else None

    def encode(self, text, add_special_tokens=True):
        return [len(w) for w in text.split()]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}> {m['content']} " for m in messages) + ("<assistant> " if add_generation_prompt
                                                                               else "")
        text += "<think-on> " if enable_thinking else ""
        return self.encode(text) if tokenize else text


def test_render_takes_raw_text_ids_and_chat_messages():
    words = Words()
    chat = {"mode": "chat", "messages": [{"role": "user", "content": "a bb"}]}
    assert prompts.render(words, "a bb ccc") == [1, 2, 3]
    assert prompts.render(words, {"mode": "raw", "text": "a bb"}) == [1, 2]
    assert prompts.render(words, {"mode": "ids", "ids": [7, 8]}) == [7, 8]
    assert prompts.render(words, chat) == words.encode("<user> a bb <assistant> ")
    assert prompts.render(words, {**chat, "mode": "chat-thinking"})[-1] == len("<think-on>")
    assert prompts.render(Words(template=False), chat) == [len("User:"), 1, 2, len("Assistant:")]


def test_the_turn_suffix_is_what_follows_the_first_answer():
    assert prompts.turn_suffix(Words(), "a", "b cc") == Words().encode("<user> b cc <assistant> ")
    assert prompts.turn_suffix(Words(template=False), "a", "b cc") == [len("User:"), 1, 2, len("Assistant:")]


def component(steps, outputs=("hidden_out", "kv_k_new")):
    functions = [{"package": f"components/text/{f}.mlpackage", "name": "decode_t64",
                  "outputs": [{"name": o, "role": o} for o in outputs]} for f in ("sb00", "sb01", "head_00")]
    functions[-1]["outputs"] = [{"name": "logits", "role": "logits"}]
    return {"functions": functions, "step_programs": {"decode_t64": steps, "prefill_t64": []}}


def test_segments_are_placed_at_the_last_layer_they_bind():
    steps = [{"op": "host.embedding_lookup"},
             {"op": "predict", "function": "sb00.decode_t64", "in": {"hidden": "h", "kv_k_3": "kv_k[3]"},
              "states": ["conv[0]", "recurrent[2]"]},
             {"op": "predict", "function": "sb01.decode_t64", "in": {"hidden": "x", "kv_k_3": "kv_k[7]"},
              "states": ["conv[4]"]},
             {"op": "predict", "function": "head_00.decode_t64", "in": {"hidden": "y"}}]
    assert refs.segments(component(steps)) == [("sb00", 3), ("sb01", 7)]
    assert refs.boundary_layers(component(steps)) == [3, 7]
    steps[2]["in"], steps[2]["states"] = {"hidden": "x"}, []
    assert refs.segments(component(steps)) is None                  # a segment that binds no layered state
    steps[2]["in"] = {"hidden": "x", "kv_k_3": "kv_k[1]"}
    assert refs.segments(component(steps)) is None                  # layers that do not rise


def test_a_bundle_names_its_source_checkpoint():
    manifest = {"model": {"source": "org/model", "revision": "a" * 40}}
    assert refs.bundle_source(manifest) == ("org/model", "a" * 40)
    assert refs.bundle_source(manifest, "/local/dir") == ("/local/dir", None)
    with pytest.raises(refs.RefsError, match="--reference"):
        refs.bundle_source({})


def test_eval_refs_rejects_bad_positions():
    for argv in (["refs", "some/checkpoint", "--positions", "0"], ["parity", "b.soliton", "--positions", "-1"],
                 ["long", "b.soliton", "--max-position", "0"], ["parity", "b.soliton", "--boundary-positions", "-2"]):
        with pytest.raises(SystemExit) as stop:
            cli.main(["eval", *argv])
        assert stop.value.code == 2, argv
    with pytest.raises(SystemExit):
        cli.main(["eval", "parity", "b.soliton", "--max-position", "64"])       # long's and refs' option alone


def test_an_entry_built_by_another_mlx_lm_is_refused(tmp_path):
    ckpt, root = checkpoint(tmp_path), tmp_path / "results"
    folder, meta, _ = refs.refs(ckpt, root=root, runner=fake_reference)
    (folder / "meta.json").write_text(json.dumps({**meta, "versions": {**meta["versions"], "mlx_lm": "0.0.1"}}))
    with pytest.raises(refs.RefsError, match="built with mlx-lm 0.0.1"):
        refs.refs(ckpt, root=root, runner=fake_reference)


def test_each_protocol_places_its_evaluated_positions():
    tokens = list(range(100))
    m0 = refs.protocol(8)
    assert reference.evaluated(m0, tokens, 0) == (tokens, [[92, 100]])
    docs = refs.document_protocol((5, 30), 16)
    assert reference.evaluated(docs, tokens, 1) == (tokens[:46], [[30, 46]])
    bands = refs.band_protocol([(0, 32), (32, 64)], 8)
    assert reference.evaluated(bands, tokens, 0) == (tokens[:64], [[24, 32], [56, 64]])
    with pytest.raises(ValueError, match="too few"):
        reference.evaluated(refs.document_protocol((95,), 16), tokens, 0)


def test_long_bands_double_up_to_the_largest_position():
    from soliton_harness.eval import long

    assert long.bands(8192) == [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192)]
    assert long.bands(3000) == [(0, 512), (512, 1024), (1024, 2048), (2048, 3000)]
    assert long.bands(512) == [(0, 512)]


def test_positions_spread_evenly_over_a_dataset():
    from soliton_harness.eval import parity

    data = refs.prompt_dataset("v1")
    assert parity.per_text(data, 256) == 32 and parity.default_positions(data) == 256
    with pytest.raises(refs.RefsError, match="spread evenly"):
        parity.per_text(data, 100)
    with pytest.raises(refs.RefsError):
        parity.per_text(data, 0)


def test_a_document_protocol_names_its_boundaries_and_chunks():
    spec = refs.boundary_spec([3, 7], 64)
    protocol = refs.document_protocol((37, 64), 256, spec)
    assert protocol["boundaries"] == {"layers": [3, 7], "positions": 64, "dtype": "float32"}
    assert protocol["chunk"] == refs.CHUNK and protocol["repeat"] == "first text"
    assert refs.sha256(protocol) != refs.sha256(refs.document_protocol((37, 64), 256))
    assert refs.boundary_spec(None, 64) is None and refs.boundary_spec([3], 0) is None


def test_boundaries_are_placed_from_the_largest_buckets_decode_program():
    steps = {size: [{"op": "predict", "function": f"sb00.decode_t{size}", "in": {"kv": f"kv_k[{layer}]"}}]
             for size, layer in ((512, 3), (4096, 5))}
    found = {"functions": [{"package": "components/text/sb00.mlpackage", "name": f"decode_t{size}",
                            "outputs": [{"name": "hidden_out", "role": "hidden_out"}]} for size in (512, 4096)],
             "states": [{"kind": "kv", "buckets": [512, 4096]}],
             "step_programs": {"decode_t512": steps[512], "decode_t4096": steps[4096]}}
    assert refs.decode_program(found) == "decode_t4096" and refs.segments(found) == [("sb00", 5)]


def test_the_reference_keeps_each_positions_top_two():
    lp = np.log(np.array([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3]], np.float32))
    ids, gaps = reference.top_two(lp)
    assert ids.tolist() == [[1, 2], [0, 2]] and gaps.tolist() == pytest.approx([np.log(2), np.log(5 / 3)])
    assert np.isfinite(lp).all()                                   # the rows are given back as they were
