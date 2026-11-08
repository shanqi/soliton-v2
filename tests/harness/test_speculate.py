"""`soliton speculate` (soliton_harness.speculate, plan step 2.10): the runtime's speculative driver records its token
streams as a soliton-token-streams v1 file, and the speculative exactness oracle (eval/speculative.py, protected)
reads and judges them, on the tiny bundle with verify and its MTP drafter on Core ML's CPU. Nothing runs on the Neural
Engine here."""
import json
import pathlib
import sys

import numpy as np
import pytest

from soliton_harness import content_prompts, schemas, speculate
from soliton_harness.eval import runner
from soliton_harness.eval import speculative as oracle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runtime"))

PROMPTS = [("w-01", [5, 17, 23, 9, 41, 3, 77]),
           ("w-02", [int(t) for t in np.random.default_rng(1).integers(2, 1024, 40)]),
           ("w-03", [12])]


@pytest.fixture(scope="module")
def lib():
    from soliton_runtime import binding

    try:
        return binding.library()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"no runtime library here: {exc}")


@pytest.fixture(scope="module")
def speculating(tmp_path_factory):
    from test_prototype import packaged

    return packaged(tmp_path_factory.mktemp("speculate"), verify=True, drafter=True)[0]


@pytest.fixture(scope="module")
def recorded(lib, speculating):
    return speculate.record(speculating, PROMPTS, ["mtp", "plain", "miss"], 16, units="cpu_only", log=lambda _: None)


def test_each_drafters_streams_are_a_file_the_oracle_reads(speculating, recorded, tmp_path):
    """One document per drafter, every stream asked for 16 tokens of its prompt, the format the oracle checks and its
    schema; the oracle's own reading (prepare) takes the file for this bundle and these units."""
    documents, summary = recorded
    bundle = runner.Bundle.read(speculating)
    assert set(documents) == {"mtp", "plain", "miss"}
    for name, document in documents.items():
        assert oracle.check_format(document) is None and schemas.first_error(oracle.FORMAT, document) is None
        assert document["bundle_hash"] == bundle.content_hash and document["prompt_set"] is None
        assert [s["prompt_id"] for s in document["streams"]] == [p for p, _ in PROMPTS]
        assert all(len(s["tokens"]) == 16 for s in document["streams"])
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(document))
        prepared = oracle.prepare(bundle, path, "cpu_only", 0.0, prompts=oracle.GIVEN, tokens=16)
        assert prepared["sha256"].startswith("sha256:")
    assert "mtp" in documents["mtp"]["drafter"]
    rows = {(r["drafter"], r["prompt_id"]): r for r in summary["streams"]}
    assert all(r["accepted"] == 0 for (d, _), r in rows.items() if d == "miss")
    assert all(r["steps"] + r["accepted"] >= 16 for r in rows.values())


def test_the_oracle_judges_the_recorded_streams(speculating, recorded, tmp_path):
    """Plain decode, which the oracle runs itself, against each recorded stream: at a margin of 0 only streams identical
    to plain decode pass, and every divergence is reported with its gap; just above the largest gap every stream passes
    as identical or a tie, and at that gap the stream that has it fails."""
    documents, _ = recorded
    bundle = runner.Bundle.read(speculating)
    with runner.Runner(bundle, "swift", "cpu_only") as run:
        for name, document in documents.items():
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(document))

            def judge(margin, path=path):
                prepared = oracle.prepare(bundle, path, "cpu_only", margin, prompts=oracle.GIVEN, tokens=16)
                return oracle.oracle(run, bundle, prepared, margin, log=lambda _: None)

            found, samples = judge(0.0)
            rows = samples["streams"]
            assert all(r["verdict"] in ("identical", "above_margin") for r in rows), rows
            assert found["passed"] == all(r["verdict"] == "identical" for r in rows)
            gaps = [r["gap"] for r in rows if r["gap"] is not None]
            if not gaps:
                continue
            largest = max(gaps)
            found, samples = judge(float(np.nextafter(largest, np.inf)))
            assert found["passed"], found["detail"]
            assert {r["verdict"] for r in samples["streams"]} <= {"identical", "tie"}
            found, samples = judge(largest)
            assert not found["passed"] and any(r["verdict"] == "above_margin" and r["gap"] == largest
                                               for r in samples["streams"])


class Tokenizer:
    """A stand-in tokenizer: characters to ids, and a chat template that joins the messages."""

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 97 for c in text][:64] + ([96] if add_special_tokens else [])

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        return "|".join(m["content"] for m in messages) + ("<a>" if add_generation_prompt else "") + (
            "<t>" if enable_thinking else "")


class Bundle:
    vocab = 97

    def tokenizer(self):
        return Tokenizer()


def test_the_pinned_sets_prompts_are_its_main_split_rendered_as_the_oracle_checks():
    """content-v1's main split, in order, under its revision, each prompt rendered by the bundle's tokenizer as the
    oracle's own rendering (which it pins) renders it."""
    revision, prompts = speculate.pinned_prompts(Bundle())
    assert revision == content_prompts.revision("content-v1") == oracle.PINNED["revision"]
    assert tuple(p for p, _ in prompts) == oracle.PINNED["main"]
    assert [ids for _, ids in prompts] == [oracle.render(e, Tokenizer(), Bundle.vocab) for e in oracle.pinned_entries()]


def test_what_cannot_be_recorded_is_refused_before_anything_runs(speculating, tmp_path):
    with pytest.raises(speculate.SpeculateError, match="pass the KV capacity of 128"):
        speculate.record(speculating, [("long", [3] * 120)], ["plain"], 16, units="cpu_only")
    with pytest.raises(speculate.SpeculateError, match="outside the bundle's vocabulary"):
        speculate.record(speculating, [("bad", [1024])], ["plain"], 4, units="cpu_only")
    with pytest.raises(speculate.SpeculateError, match="at most once"):
        speculate.record(speculating, PROMPTS, ["plain", "plain"], 4, units="cpu_only")
    with pytest.raises(speculate.SpeculateError, match="the oracle judges 1 to 1024"):
        speculate.record(speculating, PROMPTS, ["plain"], 1025, units="cpu_only")
    (tmp_path / "p.json").write_text(json.dumps({"prompts": [{"id": "a", "tokens": []}]}))
    with pytest.raises(speculate.SpeculateError, match="non-empty"):
        speculate.given_prompts(tmp_path / "p.json")


def test_the_resident_set_is_the_recorders_to_choose(lib, speculating):
    """`resident="verify_decode"`: a prompt's last token goes through decode, and the streams are recorded as well."""
    documents, summary = speculate.record(speculating, PROMPTS[:2], ["plain"], 6, units="cpu_only",
                                          resident="verify_decode", log=lambda _: None)
    assert all(len(s["tokens"]) == 6 for s in documents["plain"]["streams"])
    assert summary["resident"] == "verify_decode"


def test_a_bundle_without_a_drafter_records_the_callers_drafters_only(lib, tmp_path):
    from test_prototype import packaged

    path = packaged(tmp_path, verify=True)[0]
    with pytest.raises(speculate.SpeculateError, match="no speculative pipeline names a drafter"):
        speculate.record(path, PROMPTS[:1], ["mtp"], 4, units="cpu_only")
    documents, _ = speculate.record(path, PROMPTS[:1], ["miss"], 4, units="cpu_only", log=lambda _: None)
    assert len(documents["miss"]["streams"][0]["tokens"]) == 4


def test_the_command_line_writes_a_file_per_drafter(lib, speculating, tmp_path, capsys):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps({"prompts": [{"id": i, "tokens": t} for i, t in PROMPTS[:2]]}))
    out = tmp_path / "streams-{drafter}.json"
    assert speculate.main([str(speculating), "--drafter", "plain", "--drafter", "miss", "--prompt-file",
                           str(prompts), "--tokens", "8", "--units", "cpu_only", "-o", str(out),
                           "--summary", str(tmp_path / "summary.json")]) == 0
    for d in ("plain", "miss"):
        document = json.loads((tmp_path / f"streams-{d}.json").read_text())
        assert oracle.check_format(document) is None and document["generate_tokens"] == 8
    assert len(json.loads((tmp_path / "summary.json").read_text())["streams"]) == 4
    assert speculate.main([str(speculating), "--drafter", "plain", "--drafter", "miss", "-o",
                           str(tmp_path / "x.json")]) == 2
    assert "{drafter}" in capsys.readouterr().err
