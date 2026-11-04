"""`soliton eval` end to end on the tiny model's bundle on Core ML's CPU: the reference process (MLX, TF32 off) on
pinned token ids, then `parity` through both runtimes (boundaries through the prototype), `long` in three bands,
`oracles` and `refs`. Every report validates against the schema; the two runtimes measure the same numbers; the
reference process keeps the hidden states its model hands from layer to layer, chunked or not. Nothing runs on the
Neural Engine. The tiny model is random, so the capability oracles (sentinel echo, known answers) fail on it and its
gates are not the point here. The Swift runtime's runs skip without its library (`make build`); the report needs the
bench driver's fingerprint, so the commands skip without it too."""
import argparse
import json
import pathlib
import sys

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runtime"))
from test_prototype import packaged  # noqa: E402

from soliton_harness import hardware  # noqa: E402
from soliton_harness.eval import documents, long, prompts, reference, refs, report  # noqa: E402
from soliton_runtime import binding  # noqa: E402

VOCAB = 1024


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny checkpoint packaged as a bundle at KV capacity 128: (bundle, checkpoint)."""
    path, _, checkpoint = packaged(tmp_path_factory.mktemp("eval"))
    return path, checkpoint


@pytest.fixture
def fingerprint():
    try:
        return hardware.fingerprint(timeout_s=60)
    except hardware.HardwareError as exc:
        pytest.skip(f"no bench driver for the fingerprint: {exc}")


def swift_or_skip():
    try:
        binding.library()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"no runtime library here: {exc}")


def ids(rng, n):
    return {"mode": "ids", "ids": [int(t) for t in rng.integers(2, VOCAB, n)]}


@pytest.fixture
def datasets(monkeypatch):
    """The pinned sets replaced by token ids the tiny tokenizer cannot misread (its checkpoint's tokenizer encodes no
    text under transformers 5), the long bands from 32 positions."""
    rng = np.random.default_rng(5)
    texts = {"parity-v1": [ids(rng, 120) for _ in range(8)], "long-v1": [ids(rng, 140) for _ in range(2)]}
    monkeypatch.setitem(documents.DOCUMENT_SETS, "parity-v1", {"sources": (), "prefill": (5, 20, 37, 64, 70, 3, 1, 40),
                                                               "sha256": "sha256:" + "0" * 64, "pinned_from": "test"})
    monkeypatch.setitem(documents.DOCUMENT_SETS, "long-v1", {"sources": (), "sha256": "sha256:" + "1" * 64,
                                                             "pinned_from": "test"})
    monkeypatch.setattr(documents, "texts", lambda name: texts[name])
    suite = tuple({**{k: v for k, v in item.items() if k in ("id", "role", "answers")}, **ids(rng, 6 + len(item["id"]))}
                  for item in prompts.PROMPT_SETS["oracles-v1"])
    monkeypatch.setitem(prompts.PROMPT_SETS, "oracles-v1", suite)
    monkeypatch.setattr(long, "FIRST_BAND", 32)
    monkeypatch.setattr(long, "POSITIONS", 32)
    return texts


def args(tiny, store, **options):
    bundle, checkpoint = tiny
    base = dict(target=str(bundle), reference=str(checkpoint), revision=None, store=store, dataset=None,
                positions=64, max_position=None, boundary_positions=8, runtime="prototype", units="cpu_only")
    return argparse.Namespace(**{**base, **options})


def reports(store, command):
    found = sorted((store / "eval").glob(f"*-{command}-*[0-9a-f].json"))
    return [json.loads(p.read_text()) for p in found]


def test_parity_through_either_runtime_measures_the_same(tiny, datasets, fingerprint, tmp_path):
    store = tmp_path / "results"
    assert report.run_command(args(tiny, store), "parity", fingerprint=fingerprint) in (0, 1)
    swift_or_skip()
    assert report.run_command(args(tiny, store, runtime="swift"), "parity", fingerprint=fingerprint) in (0, 1)
    proto, swift = reports(store, "parity")
    assert proto["parity"] == swift["parity"] and proto["gates"] == swift["gates"]
    section = proto["parity"]
    assert section["positions"] == 64 and [b["name"] for b in section["boundaries"]] == ["sb00"]
    assert section["logits"]["kl"]["mean"] < 1e-3 and section["boundaries"][0]["cosine"] > 0.99
    assert {g["name"] for g in proto["gates"]} == {"logits.nonfinite", "logits.kl.mean", "logits.top1",
                                                   "boundaries.nonfinite", "boundaries.cosine.min",
                                                   "boundaries.psnr_db.min"}
    assert proto["run"] == {"runtime": "prototype", "units": "cpu_only"} and swift["run"]["runtime"] == "swift"
    assert proto["reference"]["dataset"]["name"] == "parity-v1" and proto["bundle_hash"].startswith("sha256:")
    samples = sorted((store / "eval").glob("*-parity-*.samples.json"))
    assert len(samples) == 2 and len(json.loads(samples[0].read_text())["positions"]) == 64


def test_long_reports_each_band(tiny, datasets, fingerprint, tmp_path):
    store = tmp_path / "results"
    swift_or_skip()
    assert report.run_command(args(tiny, store, runtime="swift", positions=32, max_position=128), "long",
                              fingerprint=fingerprint) in (0, 1)
    (found,) = reports(store, "long")
    assert [(b["start"], b["end"], b["positions"]) for b in found["long"]["bands"]] == [(0, 32, 32), (32, 64, 32),
                                                                                         (64, 128, 32)]
    assert {g["name"].split(".", 1)[0] for g in found["gates"]} == {"band_0_32", "band_32_64", "band_64_128"}


def test_oracles_run_on_the_bundle(tiny, datasets, fingerprint, tmp_path):
    store = tmp_path / "results"
    swift_or_skip()
    assert report.run_command(args(tiny, store, runtime="swift"), "oracles", fingerprint=fingerprint) == 1
    (found,) = reports(store, "oracles")
    by_name = {o["name"]: o for o in found["oracles"]}
    assert list(by_name) == ["greedy_pins", "teacher_forced_top1", "determinism", "fresh_context", "chunk_seam",
                             "turn_seam", "sentinel_echo", "known_answers"]
    for name in ("determinism", "fresh_context", "chunk_seam", "turn_seam"):
        assert by_name[name]["passed"], by_name[name]
    assert "largest logit difference 0" in by_name["fresh_context"]["detail"]
    assert not by_name["sentinel_echo"]["passed"]             # a random model repeats nothing
    assert found["reference"]["dataset"]["name"] == "oracles-v1+parity-v1"


def test_refs_builds_each_entry_once(tiny, datasets, fingerprint, tmp_path, capsys):
    store = tmp_path / "results"
    command = args(tiny, store, max_position=128)
    assert report.run_command(command, "refs", fingerprint=fingerprint) == 0
    assert capsys.readouterr().out.count("reference built") == 3
    assert report.run_command(command, "refs", fingerprint=fingerprint) == 0
    assert capsys.readouterr().out.count("reference cached") == 3
    first = reports(store, "refs")[0]
    assert {e["kind"] for e in first["refs"]["entries"]} == {"logits", "boundaries", "greedy"}
    assert len({e["key"] for e in first["refs"]["entries"]}) == 3 and first["passed"] and first["gates"] == []


def test_the_reference_keeps_each_boundarys_hidden_states(tiny):
    """In float32 on the CPU, the hidden states the tap keeps at the last layer, through the final norm and the head,
    give the reference's log-probabilities; a pass in chunks of 8 gives a one-chunk pass's values."""
    from mlx_lm.utils import load_model

    _, checkpoint = tiny
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model, _ = load_model(checkpoint)
        reference.to_reference_precision(model)
        tokens = [int(t) for t in np.random.default_rng(1).integers(2, VOCAB, 40)]
        rows, kept = list(range(10, 30)), list(range(10, 20))
        tap = reference.LayerTap(model, [1, 3])
        try:
            chunked, hidden = reference.chunked(model, tokens, rows, 8, tap, kept)
            whole, hidden_whole = reference.chunked(model, tokens, rows, 64, tap, kept)
        finally:
            tap.close()
        assert hidden.shape == (10, 2, 256) and np.abs(hidden - hidden_whole).max() < 1e-4
        assert np.abs(chunked - whole).max() < 1e-4
        text = model.language_model
        logits = text.lm_head(text.model.norm(mx.array(hidden[:, 1])))
        lp = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        assert np.abs(lp - chunked[:10]).max() < 1e-4
        assert type(model.layers[0]).__call__.__name__ == "__call__"   # the tap gave the layers back
    finally:
        mx.set_default_device(device)


def test_segments_of_the_tiny_bundle(tiny):
    bundle, _ = tiny
    manifest = json.loads((bundle / "manifest.json").read_text())
    (component,) = manifest["components"]
    assert refs.segments(component) == [("sb00", 3)]
