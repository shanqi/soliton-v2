"""soliton_harness.eval's judge on synthetic data with known answers: the parity metrics (KL, top-1 and near-ties,
top-5, Δp, boundary cosine and PSNR), the gates of each fidelity mode, and eval reports, which validate against the
schema or are not written."""
import argparse
import json
import math

import numpy as np
import pytest

from soliton_harness.eval import gates, metrics, refs, report, runner

V = 50


def logprobs16(logits):
    return metrics.log_softmax(logits).astype(np.float16)


def test_identical_distributions_agree_everywhere():
    logits = np.random.default_rng(0).normal(0, 3, V)
    m = metrics.position(logits, logprobs16(logits), correct=4)
    assert m["kl"] < 1e-6 and m["top1"] == m["top1_ref"] == int(np.argmax(logits)) and m["top5"] == 1.0
    assert abs(m["delta_p"]) < 1e-3 and m["finite"]


def test_kl_matches_its_definition():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 2, V), rng.normal(0, 2, V)
    p = np.exp(np.asarray(logprobs16(a), np.float64))
    p /= p.sum()
    q = np.exp(metrics.log_softmax(b))
    want = float(np.sum(p * (np.log(p) - np.log(q))))
    assert metrics.position(b, logprobs16(a))["kl"] == pytest.approx(want, rel=1e-9)
    assert metrics.routes(a, b)["kl"] == pytest.approx(float(np.sum(np.exp(metrics.log_softmax(a)) * (
        metrics.log_softmax(a) - metrics.log_softmax(b)))), rel=1e-9)


def test_a_disagreement_at_a_near_tie_is_exempt():
    ref = np.zeros(V)
    ref[[3, 7]] = 10.0, 10.0 - 5e-4                     # the reference's top two within NEAR_TIE
    ours = ref.copy()
    ours[7] += 1e-3                                       # the bundle prefers the runner-up
    tie = metrics.position(ours, metrics.log_softmax(ref).astype(np.float32))
    clear = ref.copy()
    clear[7] = 9.0
    miss = metrics.position(ours + np.where(np.arange(V) == 7, 2.0, 0.0), metrics.log_softmax(clear))
    assert tie["top1"] != tie["top1_ref"] and tie["margin"] < metrics.NEAR_TIE
    assert miss["top1"] != miss["top1_ref"] and miss["margin"] > metrics.NEAR_TIE
    s = metrics.summary([tie, miss] + [metrics.position(ref, metrics.log_softmax(clear))] * 2)
    assert s["top1"] == 0.5 and s["near_ties"] == 1 and s["top1_exempt"] == 0.75


def test_a_near_tie_exempts_only_the_runner_up():
    """At a reference near-tie, a bundle that picks a third token is a counted disagreement."""
    ref = np.zeros(V)
    ref[[3, 7, 9]] = 10.0, 10.0 - 5e-4, 9.0
    third = np.zeros(V)
    third[9] = 20.0
    m = metrics.position(third, metrics.log_softmax(ref).astype(np.float32))
    assert m["top1"] == 9 and m["margin"] < metrics.NEAR_TIE and not m["near_tie"]
    assert metrics.summary([m])["top1_exempt"] == 0.0


def test_the_reference_fp32_top_two_decides_a_near_tie():
    """fp16 log-probabilities cannot resolve a margin under about 1e-3: the entry's fp32 top two decide."""
    ref = np.zeros(V)
    ref[[3, 7]] = 10.0, 9.0
    ours = np.zeros(V)
    ours[7] = 5.0
    lp16 = metrics.log_softmax(ref).astype(np.float16)
    assert not metrics.position(ours, lp16)["near_tie"]                       # by fp16: a margin of 1
    tied = metrics.position(ours, lp16, ref_top=(3, 7, 4e-4))                 # by fp32: a near-tie
    assert tied["near_tie"] and tied["margin"] == pytest.approx(4e-4)
    assert not metrics.position(ours, lp16, ref_top=(3, 9, 4e-4))["near_tie"]  # 7 is not the fp32 runner-up


def test_routes_with_non_finite_logits_have_no_kl():
    good = np.random.default_rng(4).normal(0, 1, V)
    bad = good.copy()
    bad[2] = np.inf
    assert metrics.routes(good, bad) == {"kl": None, "agree": False, "margin": None, "finite": False}
    assert metrics.routes(good, good)["finite"] and metrics.routes(good, good)["kl"] == pytest.approx(0, abs=1e-12)


def test_samples_are_made_json_safe():
    value = {"a": [1.0, float("nan"), np.float32(2.5)], "b": float("inf"), "c": (np.int64(3),)}
    assert metrics.json_safe(value) == {"a": [1.0, None, 2.5], "b": None, "c": [3]}


def test_non_finite_logits_count_as_disagreements_and_are_reported():
    good = np.random.default_rng(2).normal(0, 1, V)
    bad = good.copy()
    bad[5] = np.nan
    s = metrics.summary([metrics.position(good, logprobs16(good)), metrics.position(bad, logprobs16(good))])
    assert s["nonfinite"] == 1 and s["top1"] == 0.5 and math.isfinite(s["kl"]["mean"])
    assert gates.gate("logits.nonfinite", "==", 0, s["nonfinite"])["passed"] is False


def test_the_kl_distribution_reports_its_tail():
    values = [0.0] * 999 + [1.0]
    rows = [{"kl": v, "top1": 0, "top1_ref": 0, "margin": 1.0, "near_tie": False, "top5": 1.0, "delta_p": 0.0,
             "finite": True} for v in values]
    s = metrics.summary(rows)
    assert s["kl"]["mean"] == pytest.approx(1e-3) and s["kl"]["p50"] == 0.0 and s["kl_max"] == 1.0
    assert 0 < s["kl"]["p99_9"] <= 1.0


def test_delta_p_is_measured_on_the_following_token():
    ref = np.log(np.array([0.5, 0.3, 0.2]))
    ours = np.log(np.array([0.4, 0.4, 0.2]))
    m = metrics.position(ours, ref, correct=1)
    assert m["delta_p"] == pytest.approx(0.3 - 0.4, abs=1e-6)


def test_tensor_metrics_on_known_vectors():
    b = np.array([[3.0, 4.0, 0.0], [1.0, 0.0, 0.0]])
    a = np.array([[3.0, 4.0, 0.0], [1.0, 0.1, 0.0]])
    m = metrics.tensor(a, b)
    assert m["cosine"][0] == pytest.approx(1.0) and m["cosine"][1] == pytest.approx(1 / math.sqrt(1.01))
    assert m["psnr_db"][0] == metrics.PSNR_CAP
    assert m["psnr_db"][1] == pytest.approx(10 * math.log10(1.0 / (0.01 / 3)))
    assert m["max_abs_error"].tolist() == pytest.approx([0.0, 0.1])
    zero = metrics.tensor(np.ones((1, 3)), np.zeros((1, 3)))
    assert zero["psnr_db"][0] == -metrics.PSNR_CAP                      # finite, and the worst there is
    entry = metrics.boundary("sb00", a, b)
    assert entry["cosine"] == pytest.approx(1 / math.sqrt(1.01)) and entry["max_abs_error"] == pytest.approx(0.1)
    assert not metrics.boundary("sb00", np.full_like(a, np.inf), b)["finite"]


def test_divergence_finds_the_first_differing_token():
    assert metrics.divergence([1, 2, 3], [1, 2, 3]) is None
    assert metrics.divergence([1, 2, 3], [1, 5, 3]) == 1
    assert metrics.divergence([1, 2], [1, 2, 3]) == 2


def summary(kl, top1_exempt, nonfinite=0):
    return {"kl": {"mean": kl}, "top1_exempt": top1_exempt, "nonfinite": nonfinite}


def test_same_weights_bundles_are_gated_on_kl_top1_and_boundaries():
    found = {g["name"]: g for g in gates.logits("exact", summary(4e-4, 0.995))}
    assert set(found) == {"logits.nonfinite", "logits.kl.mean", "logits.top1"}
    assert all(g["passed"] for g in found.values())
    assert not gates.logits("fp16", summary(2e-3, 1.0))[1]["passed"]
    assert not gates.logits("exact", summary(1e-4, 0.98))[2]["passed"]
    entries = [{"finite": True, "cosine": 0.9999, "psnr_db": 50.0}, {"finite": True, "cosine": 0.999, "psnr_db": 35.0}]
    assert [(g["name"], g["passed"]) for g in gates.boundaries("exact", entries)] == [
        ("boundaries.nonfinite", True), ("boundaries.cosine.min", False), ("boundaries.psnr_db.min", False)]
    # no boundary measured: the mode's boundary gates are listed, not evaluated, and none passes
    assert [(g["name"], g["value"], g["passed"], g["evaluated"]) for g in gates.boundaries("exact", [])] == [
        ("boundaries.nonfinite", None, False, False), ("boundaries.cosine.min", None, False, False),
        ("boundaries.psnr_db.min", None, False, False)]
    assert "evaluated" not in gates.boundaries("exact", entries)[0]


def test_native_bundles_are_gated_on_kl_alone():
    found = gates.logits("lut4-g32", summary(0.04, 0.9))
    assert [g["name"] for g in found] == ["logits.nonfinite", "logits.kl.mean"] and all(g["passed"] for g in found)
    assert not gates.logits("lut4-g32", summary(0.06, 0.9))[1]["passed"]
    assert [g["name"] for g in gates.boundaries("lut4-g32", [{"finite": True, "cosine": 0.9}])] == \
        ["boundaries.nonfinite"]
    assert gates.boundaries("lut4-g32", []) == [gates.not_evaluated("boundaries.nonfinite", "==", 0)]
    assert not gates.oracle_gated("lut4-g32", "greedy_pins") and gates.oracle_gated("lut4-g32", "chunk_seam")
    assert gates.oracle_gated("exact", "greedy_pins")


def test_a_gate_without_a_value_fails():
    assert gates.gate("x.y", "<=", 1.0, None)["passed"] is False


FINGERPRINT = {"chip": "Apple M5", "machine_model": "Mac17,4", "cpu_cores": {"performance": 4, "efficiency": 6},
               "memory_bytes": 25769803776, "ne_cores": 16, "gpu_cores": 10, "os_version": "27.2",
               "os_build": "26B123", "xcode": "27.2 (27B52)", "power_source": "ac", "low_power_mode": False,
               "thermal_state": "nominal"}


def entry(tmp_path, name="parity-v1", tf32="0"):
    meta = {"key": {"checkpoint_hash": "sha256:" + "1" * 64, "mlx": "0.32.4", "mode": "fp32",
                    "dataset": f"soliton-documents/{name}@sha256:0123456789abcdef", "protocol": "sha256:" + "2" * 64},
            "checkpoint": {"name": "org/model", "revision": "b" * 40, "snapshot": None},
            "dataset": {"name": name}, "settings": {"device": "Device(gpu, 0)",
                                                    "tf32": {"MLX_ENABLE_TF32": tf32, "matmul_error": 6e-7,
                                                             "limit": 1e-5}},
            "logprobs": {"file": "logprobs.npy", "shape": [8, 256, V]}, "prompts": [{"evaluated": [0, 1]}]}
    return refs.Entry(tmp_path / "refs" / name, meta, False)


class FakeBundle:
    content_hash = "sha256:" + "3" * 64
    mode = "exact"


def parity_section():
    return {"positions": 2048, "boundaries": [{"name": "sb00", "cosine": 0.9999, "psnr_db": 50.0,
                                               "max_abs_error": 0.01}],
            "logits": {"kl": {"mean": 1e-4, "p50": 1e-5, "p90": 1e-4, "p99": 1e-3, "p99_9": 3e-3}, "top1": 0.995,
                       "top5_overlap": 0.98, "delta_p": {"mean": 1e-3, "max": 0.02}, "near_ties": 2}}


def test_a_report_validates_against_the_schema(tmp_path):
    gate_list = gates.logits("exact", summary(1e-4, 0.996))
    found = report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT, gate_list, parity_section(),
                         {"runtime": "swift", "units": "cpu_and_ne"})
    assert found["passed"] and found["reference"]["revision"] == "b" * 40 and found["reference"]["device"] == "gpu"
    assert found["run"] == {"runtime": "swift", "units": "cpu_and_ne"}
    assert found["reference"]["dataset"]["name"] == "parity-v1" and not found["reference"]["tf32"]
    path = report.write(tmp_path, found, {"positions": [{"kl": 1e-4}]})
    assert json.loads(path.read_text()) == found and path.parent == tmp_path / "eval"
    assert json.loads(path.with_name(path.name.replace(".json", ".samples.json")).read_text())["positions"]


def test_a_report_names_two_entries_together(tmp_path):
    both = [entry(tmp_path, "oracles-v1"), entry(tmp_path, "parity-v1")]
    section = [{"name": "determinism", "passed": True, "first_divergence": None, "detail": "identical"}]
    found = report.build("oracles", FakeBundle(), both, FINGERPRINT, [], section,
                         {"runtime": "prototype", "units": "cpu_only"})
    assert found["reference"]["dataset"]["name"] == "oracles-v1+parity-v1"
    assert found["reference"]["protocol_sha256"] == refs.sha256(["sha256:" + "2" * 64] * 2)


def test_a_report_that_breaks_the_schema_is_refused(tmp_path):
    run = {"runtime": "swift", "units": "cpu_and_ne"}
    with pytest.raises(report.ReportError, match="non-finite"):
        report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT,
                     [gates.gate("logits.kl.mean", "<=", 1e-3, float("nan"))], parity_section(), run)
    bad = parity_section()
    bad["logits"]["top1"] = 1.5
    with pytest.raises(report.ReportError, match="schema"):
        report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT, [], bad, run)
    with pytest.raises(report.ReportError, match="TF32"):
        report.build("parity", FakeBundle(), [entry(tmp_path, tf32="1")], FINGERPRINT, [], parity_section(), run)
    with pytest.raises(report.ReportError, match="run"):           # a bundle run names its runtime and units
        report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT, [], parity_section())


def test_a_bundle_that_cannot_be_read_is_an_error_without_a_report(tmp_path, capsys):
    (tmp_path / "x.soliton").mkdir()
    (tmp_path / "x.soliton" / "manifest.json").write_text('{"format": "other"}')
    args = argparse.Namespace(target=str(tmp_path / "x.soliton"), reference=None, revision=None, store=tmp_path,
                              dataset=None, positions=None, max_position=None, boundary_positions=64,
                              runtime="swift", units="cpu_only")
    assert report.run_command(args, "parity", fingerprint=FINGERPRINT) == 2
    assert "error:" in capsys.readouterr().out and not (tmp_path / "eval").exists()
    with pytest.raises(runner.RunError):
        runner.Runner(None, runtime="gpu")


def test_refs_for_a_bundle_build_each_entry_once(monkeypatch):
    """`soliton eval refs <bundle>` asks for parity's and the oracles' entries (and long's with --max-position); the
    parity set they share is built once."""
    from soliton_harness.eval import long, oracles, parity

    data = refs.prompt_dataset("v1")
    monkeypatch.setattr(parity, "reference_job", lambda *a: (data, refs.protocol(32)))
    monkeypatch.setattr(oracles, "reference_jobs",
                        lambda *a: [(data, refs.oracle_protocol()), (data, refs.protocol(32))])
    monkeypatch.setattr(long, "reference_job", lambda *a: (data, refs.band_protocol([(0, 64)], 8)))
    options = argparse.Namespace(dataset=None, positions=None, boundary_positions=64, max_position=None)
    assert len(report.jobs_for("refs", None, options)) == 2
    options.max_position = 64
    assert len(report.jobs_for("refs", None, options)) == 3


def test_each_command_refuses_a_dataset_it_cannot_read(tmp_path, capsys):
    from soliton_harness.eval import long, parity

    with pytest.raises(refs.RefsError, match="no prefill"):
        parity.reference_job(None, "long-v1")
    with pytest.raises(refs.RefsError, match="not all raw text"):
        parity.reference_job(None, "oracles-v1")
    tiny = argparse.Namespace(capacity=8192, component={})
    with pytest.raises(refs.RefsError, match="no document set"):
        long.reference_job(tiny, "v1")


def test_an_unexpected_error_is_status_2_without_a_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner.Bundle, "read", classmethod(lambda cls, path: {}["boom"]))
    args = argparse.Namespace(target=str(tmp_path), reference=None, revision=None, store=tmp_path, dataset=None,
                              positions=None, max_position=None, boundary_positions=64, runtime="swift",
                              units="cpu_only")
    assert report.run_command(args, "parity", fingerprint=FINGERPRINT) == 2
    assert "stopped unexpectedly" in capsys.readouterr().out and not (tmp_path / "eval").exists()


# ------------------------------------------------------------------------- modes without gates, gates not evaluated


@pytest.mark.parametrize("mode", ["int4-pc", "lut4", "EXACT", "", None])
def test_a_mode_without_gates_is_an_error_not_the_native_gates(mode):
    """A fidelity mode that is neither a same-weights nor a native one (int4-pc is in the bundle schema, and no code
    makes it) has no gates: judging it raises, where it used to get the loose native ones."""
    for judge in (lambda: gates.kind(mode), lambda: gates.logits(mode, summary(0.04, 0.5)),
                  lambda: gates.boundaries(mode, []), lambda: gates.oracle_gated(mode, "greedy_pins")):
        with pytest.raises(gates.UnknownMode, match="has no gates"):
            judge()


def test_every_mode_lowering_makes_has_gates():
    assert {m: gates.kind(m) for m in sorted(gates.MODES)} == {
        "exact": "same", "fp16": "same", "int8-pc": "native", "lut4-g16": "native", "lut4-g32": "native",
        "lut4-g8": "native", "mixed": "native"}


def test_a_bundle_names_a_mode_that_has_gates(tmp_path):
    """A manifest without a fidelity mode is not taken for `exact`, and one with a mode gates.py does not know is not
    judged."""
    def mode(manifest):
        return runner.Bundle(tmp_path, manifest, {}).mode

    assert mode({"fidelity": {"mode": "exact"}}) == "exact" and mode({"fidelity": {"mode": "lut4-g32"}}) == "lut4-g32"
    with pytest.raises(runner.RunError, match="names no fidelity mode"):
        mode({})
    with pytest.raises(runner.RunError, match="names no fidelity mode"):
        mode({"fidelity": {}})
    with pytest.raises(runner.RunError, match="'int4-pc' has no gates"):
        mode({"fidelity": {"mode": "int4-pc"}})


def test_a_bundle_whose_mode_has_no_gates_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys):
    from soliton_runtime import bundle as bundles

    class Packaged:
        def __init__(self, path):
            self.manifest = {"content_hash": "sha256:" + "3" * 64, "fidelity": {"mode": "int4-pc"}}

        def component(self, name):
            return {}

    monkeypatch.setattr(bundles, "Bundle", Packaged)
    args = argparse.Namespace(target=str(tmp_path), reference=None, revision=None, store=tmp_path, dataset=None,
                              positions=None, max_position=None, boundary_positions=64, runtime="swift",
                              units="cpu_only")
    assert report.run_command(args, "parity", fingerprint=FINGERPRINT) == 2
    assert "error: the bundle's fidelity mode 'int4-pc' has no gates" in capsys.readouterr().out
    assert not (tmp_path / "eval").exists()


def test_a_report_names_the_fidelity_mode_it_judged(tmp_path):
    run = {"runtime": "swift", "units": "cpu_and_ne"}
    native = FakeBundle()
    native.mode = "lut4-g32"
    for bundle, mode in ((FakeBundle(), "exact"), (native, "lut4-g32")):
        found = report.build("parity", bundle, [entry(tmp_path)], FINGERPRINT,
                             gates.logits(mode, summary(1e-4, 0.996)), parity_section(), run)
        assert found["fidelity_mode"] == mode and found["passed"]
    unknown = FakeBundle()
    unknown.mode = "int4"
    with pytest.raises(report.ReportError, match="fidelity_mode"):
        report.build("parity", unknown, [entry(tmp_path)], FINGERPRINT, [], parity_section(), run)


def test_a_report_with_a_gate_that_was_not_evaluated_has_not_passed(tmp_path):
    run = {"runtime": "swift", "units": "cpu_and_ne"}
    passing = gates.logits("exact", summary(1e-4, 0.996))
    found = report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT,
                         passing + gates.boundaries("exact", []), parity_section(), run)
    assert all(g["passed"] for g in found["gates"][:3]) and found["passed"] is False
    assert [g["name"] for g in found["gates"] if g.get("evaluated") is False] == [
        "boundaries.nonfinite", "boundaries.cosine.min", "boundaries.psnr_db.min"]
    # a command that judges a bundle does not pass on no gates at all; `refs`, which judges nothing, has none
    assert report.build("parity", FakeBundle(), [entry(tmp_path)], FINGERPRINT, [], parity_section(),
                        run)["passed"] is False
    refs_section = {"entries": [{"kind": "logits", "key": "sha256:" + "4" * 64, "path": "refs/x/logprobs.npy"}]}
    assert report.build("refs", FakeBundle(), [entry(tmp_path)], FINGERPRINT, [], refs_section)["passed"] is True


@pytest.mark.parametrize("mode, names", [
    ("exact", ["boundaries.nonfinite", "boundaries.cosine.min", "boundaries.psnr_db.min"]),
    ("lut4-g32", ["boundaries.nonfinite"])])
def test_parity_without_boundary_positions_does_not_pass(tmp_path, monkeypatch, mode, names):
    """`soliton eval parity --boundary-positions 0` measures no boundary: with perfect logits the report still lists
    the boundary gates of the bundle's mode, each not evaluated, and says FAILED, where it used to say passed."""
    from soliton_harness.eval import parity

    row = {"finite": True, "top1": 4, "top1_ref": 4, "near_tie": False, "kl": 1e-6, "delta_p": 0.0, "top5": 1.0}
    monkeypatch.setattr(parity, "logit_rows", lambda entry, run, log, continuations=None: [dict(row)] * 64)
    bundle = FakeBundle()
    bundle.mode = mode
    ran = argparse.Namespace(nonfinite=0, guard=None, close=lambda: None)
    options = argparse.Namespace(boundary_positions=0, units="cpu_only")
    section, gate_list, _ = parity.measure(bundle, [entry(tmp_path)], ran, options, lambda line: None)
    assert [g["name"] for g in gate_list if g.get("evaluated") is False] == names
    assert all(g["passed"] for g in gate_list if g["name"].startswith("logits."))
    found = report.build("parity", bundle, [entry(tmp_path)], FINGERPRINT, gate_list, section,
                         {"runtime": "swift", "units": "cpu_only"})
    assert found["passed"] is False and found["parity"]["boundaries"] == []
