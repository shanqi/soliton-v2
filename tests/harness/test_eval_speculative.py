"""The speculative exactness oracle (`soliton eval oracles --speculative`, plan step 2.6) on fixtures: recorded
speculative streams judged against plain decode of a fixed model whose every logit is in
fixtures/speculative/plain-decode.json, each case with its tie margin and the verdict the oracle must give. Divergences
whose gap is under the margin pass as ties and those at or above it fail, and both are logged; so are streams that end
early or run past plain decoding's end of text. A divergence at or above the margin goes on appeal to the exact model
(ADR-051), here a fake, after the bundle is released, and passes when the exact model ranks the stream's token within
the margin. Then: what a streams file must hold (refused before anything runs), the pinned prompt set, the oracle
inside `soliton eval oracles`, the tiny model's bundle through a real runtime, and the exact model on the tiny
checkpoint in MLX.

This module and its fixtures are protected with the oracle (tools/check_trust_policy.py)."""
import argparse
import copy
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

from soliton_harness import content_prompts, workloads
from soliton_harness.eval import add_command, oracles, report, runner, speculative

FIXTURE = json.loads((pathlib.Path(__file__).parent / "fixtures" / "speculative" / "plain-decode.json").read_text())
HASH = "sha256:" + "5e" * 32
PROMPT = FIXTURE["prompt"]
DRAWS = [int(np.argmax(np.asarray(r, np.float32))) for r in FIXTURE["plain_logits"]]


class Replay:
    """A fake runtime session replaying the fixture's plain decode: it must be prefilled with the prompt but its last
    token and then fed that token and its own draws, as plain decode feeds them; step k gives row k and its argmax."""

    def __init__(self, fake):
        self.fake, self.prefilled, self.step = fake, None, 0

    def prefill(self, ids):
        assert self.step == 0 and self.prefilled is None
        self.prefilled = list(ids)

    def decode(self, token):
        assert self.prefilled == PROMPT[:-1] or (self.prefilled is None and len(PROMPT) == 1)
        want = PROMPT[-1] if self.step == 0 else DRAWS[self.step - 1]
        assert token == want, f"plain decode was fed {token} at step {self.step}, not its own {want}"
        logits = np.asarray(FIXTURE["plain_logits"][self.step], np.float32)
        self.step += 1
        self.fake.steps += 1
        return self.fake.fault(self.step - 1, logits)


class Plain:
    """A fake runner: runner.Session over Replay sessions, greedy, the bundle's own prefill route."""
    runtime = "swift"

    def __init__(self, fault=None):
        self.steps, self.sessions, self.nonfinite, self.closed = 0, 0, 0, False
        self.fault = fault or (lambda step, logits: (logits, int(np.argmax(logits))))

    def open_session(self, prefill="program", sampling=None):
        assert prefill == "program" and sampling is None and not self.closed
        self.sessions += 1
        return Replay(self)

    def close(self):
        self.closed = True

    def session(self, prefill="program", sampling=None):
        return runner.Session(self, prefill, sampling)

    def check(self, where, force=False):
        pass


class Bundle:
    """What the oracle reads from a bundle: its hash, vocabulary, KV capacity, stop ids, tokenizer and mode, and the
    checkpoint it was converted from (the appeal's reference)."""
    manifest = {"model": {"source": "the-reference"}}

    def __init__(self, vocab=FIXTURE["vocab"], capacity=64, tokenizer=None, mode="exact"):
        self.content_hash, self.vocab, self.capacity, self.mode = HASH, vocab, capacity, mode
        self._tokenizer = tokenizer

    def stop_ids(self):
        return set(FIXTURE["stop_ids"])

    def tokenizer(self):
        if self._tokenizer is None:
            raise RuntimeError("no tokenizer")
        return self._tokenizer


def document(streams, generate=6, stop=False, prompt_set=None, units="cpu_only", **extra):
    return {"format": "soliton-token-streams", "format_version": 1, "bundle_hash": HASH, "driver": "speculative",
            "sampling": "greedy", "units": units, "generate_tokens": generate, "stop_at_eos": stop,
            "prompt_set": prompt_set, "recorder": "the oracle's fixture tests", "streams": streams, **extra}


def write(tmp_path, doc, name="streams.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc) if isinstance(doc, dict) else doc, encoding="utf-8")
    return path


def stream(tokens, prompt_id="case", prompt=PROMPT):
    return {"prompt_id": prompt_id, "prompt_tokens": list(prompt), "tokens": list(tokens)}


def given(bundle, path, margin, doc, units="cpu_only"):
    """prepare() asked for what `doc` holds: given prompts, its tokens and its stop rule."""
    return speculative.prepare(bundle, path, units, margin, prompts=speculative.GIVEN, tokens=doc["generate_tokens"],
                               stop=doc["stop_at_eos"])


def judged(tmp_path, doc, margin, bundle=None, fake=None):
    bundle = bundle or Bundle()
    prepared = given(bundle, write(tmp_path, doc), margin, doc)
    lines = []
    found, samples = speculative.oracle(fake or Plain(), bundle, prepared, margin, log=lines.append)
    return found, samples, lines


CASES = FIXTURE["cases"]
SAID = {"identical": "identical over", "tie": "a tie, passes", "above_margin": "above the tie margin, fails",
        "ended_early": "where plain decode goes on (equal until then): fails",
        "ran_past_end": "after plain decoding's end of text (equal until then): fails"}


def test_the_fixture_is_the_model_its_cases_describe():
    """Plain decode of the fixture's model draws 4 5 2 1 3 7 2 2, and its logits lie on the fp16 grid, so that every
    margin and gap the cases expect is exact."""
    assert DRAWS == [4, 5, 2, 1, 3, 7, 2, 2]
    rows = np.asarray(FIXTURE["plain_logits"], np.float64)
    assert (rows.astype(np.float16).astype(np.float64) == rows).all()
    assert len({c["name"] for c in CASES}) == len(CASES)
    assert {c["expect"]["verdict"] for c in CASES} == set(SAID)
    assert {c["expect"]["passed"] for c in CASES if c["expect"]["first_divergence"] is not None} == {True, False}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_each_case_gets_its_verdict_logged(tmp_path, case):
    doc = document([stream(case["tokens"])], generate=case["generate_tokens"], stop=case["stop_at_eos"])
    fake = Plain()
    found, samples, lines = judged(tmp_path, doc, case["tie_margin"], fake=fake)
    expect = case["expect"]
    assert found["name"] == "speculative_exactness"
    assert found["passed"] is expect["passed"]
    assert found["first_divergence"] == expect["first_divergence"]
    (row,) = samples["streams"]
    assert row["verdict"] == expect["verdict"] and row["passed"] is expect["passed"]
    assert row["first_divergence"] == expect["first_divergence"]
    for key in ("plain_token", "token", "runner_up", "top_two_margin", "gap"):
        assert row[key] == expect.get(key), key
    # the verdict is logged, passing or failing, with the margins it rests on
    (line,) = lines
    assert line.startswith("  speculative_exactness: case: ") and SAID[expect["verdict"]] in line
    if expect["verdict"] in ("tie", "above_margin"):
        assert f"lies {expect['gap']:.4g} below it" in line and f"tie margin {case['tie_margin']:g}" in line
        assert f"top two {expect['top_two_margin']:.4g} apart" in line
    assert f"tie margin {case['tie_margin']:g} (given)" in found["detail"]
    assert samples["tie_margin"] == case["tie_margin"] and samples["prompts"] == "given prompts (no pinned set)"
    # plain decode runs only until the streams part (one step past a stream that ends early)
    if expect["first_divergence"] is None:
        assert row["plain"] == case["tokens"] and fake.steps == len(case["tokens"])
    elif expect["verdict"] == "ran_past_end":
        assert fake.steps == expect["first_divergence"]
    else:
        assert fake.steps == expect["first_divergence"] + 1
    assert fake.sessions == 1


def test_a_file_of_many_streams_fails_on_one_above_the_margin_and_logs_them_all(tmp_path):
    chosen = [c for c in CASES if c["generate_tokens"] == 6 and not c["stop_at_eos"] and c["tie_margin"] == 0.0625]
    doc = document([stream(c["tokens"], prompt_id=f"case-{i:02d}") for i, c in enumerate(chosen)])
    found, samples, lines = judged(tmp_path, doc, 0.0625)
    verdicts = [r["verdict"] for r in samples["streams"]]
    assert verdicts == [c["expect"]["verdict"] for c in chosen]
    assert not found["passed"]
    assert found["first_divergence"] == min(c["expect"]["first_divergence"] for c in chosen
                                            if c["expect"]["first_divergence"] is not None)
    assert len(lines) == len(chosen)
    ties, failed = verdicts.count("tie"), sum(not c["expect"]["passed"] for c in chosen)
    assert ties >= 2 and failed >= 2
    assert (f"{len(chosen)} streams of given prompts (no pinned set), 6 tokens asked for each, tie margin 0.0625 "
            f"(given): {verdicts.count('identical')} identical, {ties} ties passed, {failed} failed") in found["detail"]
    assert "; failed: case-" in found["detail"] and "; tie: case-" in found["detail"]


def test_a_file_whose_streams_all_pass_passes_with_its_ties_named(tmp_path):
    doc = document([stream([4, 5, 2, 1, 3, 7], "a"), stream([4, 6, 0], "b"), stream([4, 5, 2, 7, 1, 1], "c")])
    found, samples, lines = judged(tmp_path, doc, 0.0625)
    assert found["passed"] and found["first_divergence"] == 1
    assert "1 identical, 2 ties passed, 0 failed; tie: b diverges at token 1" in found["detail"]
    assert [r["verdict"] for r in samples["streams"]] == ["identical", "tie", "tie"]


def test_the_detail_names_a_few_and_the_samples_keep_every_stream(tmp_path):
    doc = document([stream([4, 7, 0], f"far-{i}") for i in range(speculative.SHOWN + 2)])
    found, samples, _ = judged(tmp_path, doc, 0.0625)
    assert found["detail"].count("; failed: far-") == speculative.SHOWN
    assert "; 2 more failed in the samples" in found["detail"]
    assert len(samples["streams"]) == speculative.SHOWN + 2


class Exact:
    """A fake exact model for the appeal (ADR-051): it puts each case's stream token `gaps[len(case ids)]` below its
    first choice, plain decode's token, records the cases, and fails if the bundle was not released before it ran."""
    identity = {"checkpoint": "the-reference", "revision": None, "content_hash": "sha256:" + "ab" * 32}

    def __init__(self, fake, gaps):
        self.fake, self.gaps, self.cases = fake, gaps, []

    def answers(self, cases):
        assert self.fake.closed, "the exact model ran before the bundle was released"
        self.cases += cases
        return [{"top1": c["tokens"][1], "top1_logit": 2.0, "logits": [2.0 - self.gaps[len(c["ids"])], 2.0]}
                for c in cases]


def appealed(tmp_path, doc, margin, gaps):
    fake, made, bundle, lines = Plain(), [], Bundle(), []

    def exact_model():
        made.append(Exact(fake, gaps))
        return made[-1]

    prepared = given(bundle, write(tmp_path, doc), margin, doc)
    found, samples = speculative.oracle(fake, bundle, prepared, margin, log=lines.append, exact_model=exact_model)
    return found, samples, lines, fake, made


def test_a_divergence_above_the_margin_passes_on_appeal_when_the_exact_model_ranks_its_token_within_it(tmp_path):
    """Plain decode puts the stream's token 7 at token 1 far below its top; the exact model, over the prompt and the
    stream's tokens before the divergence, ranks it 0.01 below its first choice: a tie on appeal, both gaps logged,
    and the appeal's model named in the result."""
    found, samples, lines, fake, (model,) = appealed(tmp_path, document([stream([4, 7, 0], "far")]), 0.0625, {4: 0.01})
    (row,) = samples["streams"]
    assert found["passed"] and row["verdict"] == speculative.APPEAL and row["passed"]
    assert row["gap"] >= 0.0625 and row["exact_gap"] == pytest.approx(0.01) and row["exact_top1"] == 5
    assert row["exact_gap_plain"] == 0.0 and model.cases == [{"ids": PROMPT + [4], "tokens": [7, 5]}]
    assert "0 identical, 1 ties passed (1 on appeal), 0 failed" in found["detail"]
    assert "; appeals judged by the exact model, the-reference at float32" in found["detail"]
    assert found["inputs"]["appeal"] == {"checkpoint": "the-reference", "revision": None,
                                         "content_hash": "sha256:" + "ab" * 32}
    assert samples["appeal"] == Exact.identity
    assert SAID["above_margin"] in lines[0]
    assert "on appeal: diverges at token 1, a tie on appeal, passes" in lines[1]
    assert "the exact model puts the stream's token 0.01 below its first choice 5" in lines[1]


def test_a_divergence_the_exact_model_also_puts_at_or_above_the_margin_fails(tmp_path):
    found, samples, _, _, _ = appealed(tmp_path, document([stream([4, 7, 0], "far")]), 0.0625, {4: 0.0625})
    (row,) = samples["streams"]
    assert not found["passed"] and row["verdict"] == "above_margin" and not row["passed"]
    assert row["exact_gap"] == pytest.approx(0.0625)
    assert "0 identical, 0 ties passed, 1 failed" in found["detail"]
    assert "the exact model puts the stream's token 0.0625 below its first choice 5" in found["detail"]


def test_only_divergences_at_or_above_the_margin_go_to_the_exact_model_after_the_bundle_is_released(tmp_path):
    doc = document([stream([4, 5, 2, 1, 3, 7], "same"), stream([4, 6, 0], "tie"), stream([4, 7, 0], "far")])
    found, samples, _, fake, (model,) = appealed(tmp_path, doc, 0.0625, {4: 0.03})
    assert found["passed"] and fake.closed and [c["ids"] for c in model.cases] == [PROMPT + [4]]
    assert [r["verdict"] for r in samples["streams"]] == ["identical", "tie", speculative.APPEAL]
    assert "exact_gap" not in samples["streams"][1]
    doc = document([stream([4, 5, 2, 1, 3, 7], "same"), stream([4, 6, 0], "tie")])
    found, samples, _, fake, made = appealed(tmp_path, doc, 0.0625, {})
    assert found["passed"] and made == [] and not fake.closed
    assert samples["appeal"] is None and "appeal" not in found["inputs"]
    found, _, _ = judged(tmp_path, document([stream([4, 7, 0], "far")]), 0.0625)
    assert not found["passed"] and "on appeal" not in found["detail"]          # no exact model: no appeal


@pytest.mark.parametrize("fault, message", [
    (lambda step, logits: (logits, (int(np.argmax(logits)) + 1) % 8) if step == 2 else (logits, int(np.argmax(logits))),
     "not its logits' argmax 2: it is not greedy"),
    (lambda step, logits: (np.where(np.arange(8) == 0, np.nan, logits).astype(np.float32), int(np.argmax(logits)))
     if step == 1 else (logits, int(np.argmax(logits))), "non-finite logits at token 1"),
    (lambda step, logits: (logits, 8), "drew 8 at token 0, outside its 8 logits"),
    (lambda step, logits: (logits, -1), "drew -1 at token 0, outside its 8 logits"),
], ids=["not greedy", "non-finite", "past the vocabulary", "negative"])
def test_plain_decode_that_cannot_judge_stops_the_oracle(tmp_path, fault, message):
    with pytest.raises(runner.RunError, match=message.replace("(", r"\(").replace(")", r"\)")):
        judged(tmp_path, document([stream([4, 5, 2, 1, 3, 7])]), 0.0625, fake=Plain(fault))


def broken(change):
    doc = document([stream([4, 5, 2, 1, 3, 7], "a"), stream([4, 5], "b")])
    change(doc)
    return doc


ASKED = {"units": "cpu_only", "margin": 0.0625, "prompts": speculative.GIVEN, "tokens": 6, "stop": False}
NEXT = "soliton-prompts/content-v2@sha256:" + "0" * 16


@pytest.mark.parametrize("doc, asked, message", [
    (broken(lambda d: None), {"margin": None}, "--speculative needs the bundle's tie margin"),
    (broken(lambda d: d.update(bundle_hash="sha256:" + "0" * 64)), {}, "the streams ran on bundle"),
    (broken(lambda d: None), {"units": "cpu_and_ne"}, "the streams ran on cpu_only, so plain decode must too"),
    (broken(lambda d: d["streams"][1].update(prompt_id="a")), {}, "prompt ids repeat"),
    (broken(lambda d: d["streams"][0]["tokens"].append(2)), {}, "holds 7 tokens, more than the 6"),
    (broken(lambda d: d["streams"][1].update(tokens=[4, 8])), {}, "token 8, outside the bundle's"),
    (broken(lambda d: d["streams"][1].update(prompt_tokens=[8])), {}, "token 8, outside the bundle's"),
    (broken(lambda d: d["streams"][1].update(prompt_tokens=[1] * 60)), {},
     "60 prompt tokens and 6 generated pass the bundle's KV capacity of 64"),
    (broken(lambda d: d.update(sampling="top_p")), {}, "not a soliton-token-streams v1 file: /sampling: is greedy"),
    (broken(lambda d: d.update(generate_tokens=1025)), {"tokens": 1025}, "/generate_tokens: is a whole number"),
    (broken(lambda d: d.update(prompt_set=NEXT)), {"prompts": "content-v1"},
     "the oracle pins soliton-prompts/content-v1@sha256:f61a5db897b8857a only"),
    # what the invocation asks the file to hold, so that a gate passed on another file cannot stand for it
    (broken(lambda d: None), {"tokens": 1024}, "each generation was asked for 6 tokens, not the 1024 this evaluation "
                                               "judges (--stream-tokens)"),
    (broken(lambda d: None), {"stop": True}, "the streams run to the tokens asked for, which this evaluation does not "
                                             "judge (--stream-stop-at-eos is given)"),
    (broken(lambda d: d.update(stop_at_eos=True)), {}, "the streams stop at end of text, which this evaluation does "
                                                       "not judge (--stream-stop-at-eos is not given)"),
    (broken(lambda d: d.update(prompt_set=speculative.PINNED["revision"])), {},
     "hold the prompt set soliton-prompts/content-v1@sha256:f61a5db897b8857a, not prompts given as ids"),
    (broken(lambda d: None), {"prompts": "content-v1"},
     "the streams give their prompts as ids, but this evaluation judges content-v1's main split (--stream-prompts)"),
], ids=["no margin", "another bundle", "other units", "repeated ids", "more than asked", "token past the vocabulary",
        "prompt past the vocabulary", "past the capacity", "sampled", "past 1,024 tokens", "an unpinned set",
        "other lengths", "not stopping", "stopping", "a set for given prompts", "given prompts for the set"])
def test_a_file_that_does_not_hold_what_it_claims_or_is_asked_for_is_refused_before_anything_runs(tmp_path, doc,
                                                                                                  asked, message):
    asked = {**ASKED, **asked}
    with pytest.raises(runner.RunError, match=message.replace("(", r"\(").replace(")", r"\)")):
        speculative.prepare(Bundle(), write(tmp_path, doc), asked.pop("units"), asked.pop("margin"), **asked)


def test_the_invocation_defaults_to_the_pinned_set_at_1024_tokens_without_stopping(tmp_path):
    """A bare `--speculative S --tie-margin M` judges only content-v1's main split, every generation asked for 1,024
    tokens and running to them, so a file of one short given stream cannot pass its gate."""
    assert speculative.ASKED == {"stream_prompts": "content-v1", "stream_tokens": 1024, "stream_stop_at_eos": False}
    short = write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])]))
    args = parse("b.soliton", "--speculative", short, "--tie-margin", "0.0625", "--units", "cpu_only")
    assert (args.stream_prompts, args.stream_tokens, args.stream_stop_at_eos) == (None, None, None)
    with pytest.raises(runner.RunError, match="asked for 6 tokens, not the 1024"):
        oracles.check_inputs(Bundle(), args)
    # the given prompts, their length and their stop rule are taken only when the invocation names them
    args = parse("b.soliton", "--speculative", short, "--tie-margin", "0.0625", "--units", "cpu_only",
                 "--stream-prompts", "given", "--stream-tokens", "6")
    oracles.check_inputs(Bundle(), args)
    assert args.speculative_streams["asked"] == "given"


@pytest.mark.parametrize("extra", [["--stream-prompts", "given"], ["--stream-tokens", "6"], ["--stream-stop-at-eos"],
                                   ["--tie-margin", "0.1", "--stream-tokens", "6"]])
def test_the_streams_options_are_refused_without_the_streams(extra):
    with pytest.raises(runner.RunError, match="the speculative oracle's: give the streams with --speculative"):
        oracles.check_inputs(Bundle(), parse("b.soliton", *extra))


def test_the_result_says_what_it_judged(tmp_path):
    """The oracle's entry in the report carries what was judged (the streams file's SHA-256, what the invocation asked
    them to hold, how many there were, the tie margin), so that its gate is read with the invocation it came from."""
    doc = document([stream([4, 5, 2, 1, 3, 7], "a"), stream([4, 6, 0], "b")])
    path = write(tmp_path, doc)
    found, samples, _ = judged(tmp_path, doc, 0.0625)
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    assert found["inputs"] == {"streams_sha256": digest, "prompts": "given", "generate_tokens": 6,
                               "stop_at_eos": False, "streams": 2, "tie_margin": 0.0625}
    assert samples["sha256"] == digest


def test_a_prompt_and_generation_that_fill_the_capacity_exactly_are_taken(tmp_path):
    doc = document([stream([4, 5, 2, 1, 3, 7], prompt=[1] * 59)])     # 59 + 6 - 1 = 64 positions
    assert given(Bundle(), write(tmp_path, doc), 0.0, doc)["document"] == doc


def lax(document):
    """A schema check that accepts anything, as a redirected $SOLITON_SCHEMAS or an edited schemas.py would."""
    return None


@pytest.mark.parametrize("change, message", [
    (lambda d: d["streams"][0].update(tokens=[-4, 0, 0, 0, 0, 0]), "/streams/0/tokens: holds token ids"),
    (lambda d: d["streams"][1].update(prompt_tokens=[-1]), "/streams/1/prompt_tokens: holds token ids"),
    (lambda d: d.update(streams=[]), "/streams: is a non-empty list"),
    (lambda d: d["streams"][1].update(tokens=[]), "/streams/1/tokens: is a non-empty list"),
    (lambda d: d["streams"][0].update(tokens=[4] * 1025), "/streams/0/tokens: is a non-empty list of at most 1024"),
    (lambda d: d.update(generate_tokens=0), "/generate_tokens: is a whole number from 1 to 1024"),
    (lambda d: d.update(generate_tokens=True), "/generate_tokens: is a whole number"),
    (lambda d: d.update(stop_at_eos=0), "/stop_at_eos: is true or false"),
    (lambda d: d.update(driver="autoregressive"), "/driver: is speculative"),
    (lambda d: d.update(units="cpu_and_gpu"), "/units: is one of cpu_and_ne, cpu_only"),
    (lambda d: d.update(format_version=2), "/format_version: is 1"),
    (lambda d: d.update(bundle_hash="sha256:" + "5E" * 32), "/bundle_hash: is sha256: and 64 hex digits"),
    (lambda d: d.update(prompt_set="content-v1"), "/prompt_set: is null or a prompt set's revision"),
    (lambda d: d.update(recorder=""), "/recorder: is a non-empty string"),
    (lambda d: d.update(drafter=3), "/drafter: is a non-empty string"),
    (lambda d: d.update(tie_margin=1), "/: holds unknown keys tie_margin"),
    (lambda d: d.pop("units"), "/: lacks units"),
    (lambda d: d["streams"][0].update(cycles=[]), "/streams/0: holds exactly prompt_id, prompt_tokens, tokens"),
    (lambda d: d["streams"][0].update(prompt_id="no spaces"), "/streams/0/prompt_id: is an id"),
], ids=["a negative token", "a negative prompt id", "no streams", "an empty stream", "past 1,024 tokens",
        "nothing asked for", "a boolean length", "a number for a boolean", "the plain driver", "unknown units",
        "another version", "a capital hash", "an unrevisioned set", "an empty recorder", "a numeric drafter",
        "an unknown key", "a missing key", "an unknown stream key", "a bad prompt id"])
def test_the_format_is_checked_in_the_oracle_even_where_the_schema_lets_it_by(tmp_path, monkeypatch, change, message):
    monkeypatch.setattr(speculative.schemas, "first_error", lambda name, document: lax(document))
    doc = broken(change)
    with pytest.raises(runner.RunError, match=message):
        speculative.load(write(tmp_path, doc))


@pytest.mark.parametrize("kind", ["valid", "invalid"])
def test_the_oracles_format_check_and_the_schema_agree_on_every_fixture(kind):
    """check_format accepts the schema's valid token-stream fixtures and refuses every invalid one."""
    folder = pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures" / kind / "soliton-token-streams"
    files = sorted(p for p in folder.glob("*.json") if p.name != "expected.json")
    assert files
    for path in files:
        found = speculative.check_format(json.loads(path.read_text()))
        assert (found is None) == (kind == "valid"), (path.name, found)


def test_a_stream_token_past_plain_decodes_logits_stops_the_oracle(tmp_path):
    """A token inside the bundle's vocabulary but outside the logits plain decode gives cannot be judged."""
    doc = document([stream([4, 12])])
    with pytest.raises(runner.RunError, match="the stream's token 12 at token 1 lies outside plain decode's 8 logits"):
        judged(tmp_path, doc, 0.0625, bundle=Bundle(vocab=16))


@pytest.mark.parametrize("text, message", [
    ('{"format": "soliton-token-streams", "format_version": 1.0}', "is not an integer"),
    ('{"format": "soliton-token-streams", "format_version": NaN}', "is not an integer"),
    ('{"format": "soliton-token-streams", "format": "x"}', "the key 'format' repeats"),
    ("[1, 2]", "not an object"),
    ("{", "Expecting"),
], ids=["fraction", "non-finite", "repeated key", "not an object", "not JSON"])
def test_a_file_is_read_strictly(tmp_path, text, message):
    with pytest.raises(runner.RunError, match=message):
        speculative.load(write(tmp_path, text))


# ------------------------------------------------------------------------------------------------ the pinned set


class Chars:
    """A tokenizer whose ids are character codes and whose chat template renders messages verbatim."""

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text] + ([0] if add_special_tokens else [])

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        assert add_generation_prompt and not tokenize
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + f"<assistant think={enable_thinking}>"


VOCAB = 248320       # the 27B's, at which content_prompts' test pins the set's random ids


def test_the_pin_is_content_v1_as_content_prompts_gives_it():
    assert speculative.PINNED["revision"] == content_prompts.revision("content-v1")
    digest = "sha256:" + hashlib.sha256(speculative.SET_FILE.read_bytes()).hexdigest()
    assert digest == speculative.PINNED["sha256"]
    assert speculative.SET_FILE == content_prompts.DATA / "content-v1.json"
    assert speculative.PINNED["main"] == tuple(p["id"] for p in content_prompts.prompts("content-v1", split="main"))
    assert len(speculative.PINNED["main"]) == 48


def test_the_pinned_rendering_is_content_prompts_rendering():
    tokenizer = Chars()
    for entry in content_prompts.prompts("content-v1"):
        want = content_prompts.tokens(entry, tokenizer, VOCAB)
        assert speculative.render(entry, tokenizer, VOCAB) == want, entry["id"]
    entry = content_prompts.prompts("content-v1", kind="random")[0]
    assert speculative.render(entry, None, VOCAB) == workloads.prompt_tokens(entry["seed"], entry["length"], VOCAB)


def pinned_document():
    tokenizer = Chars()
    streams = [stream([4], prompt_id=e["id"], prompt=speculative.render(e, tokenizer, VOCAB))
               for e in content_prompts.prompts("content-v1", split="main")]
    return document(streams, generate=1, prompt_set=speculative.PINNED["revision"])


def big():
    return Bundle(vocab=VOCAB, capacity=None, tokenizer=Chars())


def test_a_file_of_the_pinned_set_rendered_by_the_bundles_tokenizer_is_taken(tmp_path):
    prepared = speculative.prepare(big(), write(tmp_path, pinned_document()), "cpu_only", 0.0625, tokens=1)
    assert prepared["prompts"] == "the main split of soliton-prompts/content-v1@sha256:f61a5db897b8857a"


def edited(change):
    doc = pinned_document()
    change(doc)
    return doc


def _drop(doc):
    del doc["streams"][5]


def _swap(doc):
    doc["streams"][0], doc["streams"][1] = doc["streams"][1], doc["streams"][0]


def _rerender(doc):
    doc["streams"][13]["prompt_tokens"][7] += 1


def _held_out(doc):
    held = content_prompts.prompts("content-v1", split="held_out")[0]
    doc["streams"][0] = stream([4], prompt_id=held["id"], prompt=speculative.render(held, Chars(), VOCAB))


@pytest.mark.parametrize("change, message", [
    (_drop, "all 48 prompts in its order; they hold 47, missing prose-07"),
    (_swap, "all 48 prompts in its order; they hold 48, in another order or with others"),
    (_held_out, "all 48 prompts in its order; they hold 48, missing prose-01"),
    (_rerender, "code-copy-02: the stream's prompt ids are not the bundle tokenizer's rendering of the prompt "
                "(they part at index 7"),
], ids=["a prompt missing", "reordered", "a held-out prompt", "rendered otherwise"])
def test_a_file_of_the_pinned_set_must_hold_its_main_split_as_rendered(tmp_path, change, message):
    with pytest.raises(runner.RunError, match=message.replace("(", r"\(")):
        speculative.prepare(big(), write(tmp_path, edited(change)), "cpu_only", 0.0625, tokens=1)


def test_the_pinned_set_must_be_rendered_by_a_working_tokenizer(tmp_path):
    with pytest.raises(runner.RunError, match="the bundle's tokenizer cannot render the pinned set"):
        speculative.prepare(Bundle(vocab=VOCAB, capacity=None), write(tmp_path, pinned_document()), "cpu_only", 0.1,
                            tokens=1)


def test_a_changed_set_file_is_refused(tmp_path, monkeypatch):
    copied = tmp_path / "content-v1.json"
    copied.write_bytes(speculative.SET_FILE.read_bytes().replace(b"night train", b"night ferry"))
    monkeypatch.setattr(speculative, "SET_FILE", copied)
    with pytest.raises(runner.RunError, match="not the pinned sha256:e7f3cefba05a"):
        speculative.prepare(big(), write(tmp_path, pinned_document()), "cpu_only", 0.0625, tokens=1)


# ------------------------------------------------------------------------------------- inside soliton eval oracles


def options(**kw):
    kw.setdefault("units", "cpu_only")
    return argparse.Namespace(**kw)


def given_options(path, **kw):
    """Options asking for the fixture documents' given prompts of 6 tokens, running to them."""
    return options(speculative=path, stream_prompts=speculative.GIVEN, stream_tokens=6, stream_stop_at_eos=False,
                   **kw)


def test_check_inputs_keeps_the_prepared_streams_and_refuses_a_margin_alone(tmp_path):
    none = options(speculative=None, tie_margin=None)
    oracles.check_inputs(Bundle(), none)
    assert none.speculative_streams is None
    with pytest.raises(runner.RunError, match="--tie-margin is the speculative oracle's"):
        oracles.check_inputs(Bundle(), options(speculative=None, tie_margin=0.1))
    path = write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])]))
    with pytest.raises(runner.RunError, match="needs the bundle's tie margin"):
        oracles.check_inputs(Bundle(), given_options(path, tie_margin=None))
    taken = given_options(path, tie_margin=0.0625)
    oracles.check_inputs(Bundle(), taken)
    assert taken.speculative_streams["path"] == str(path)


class Agreeing:
    """An exact model that agrees with plain decode: it puts every appealed token a full logit below its first choice,
    plain decode's token, so that an appeal changes no verdict (the measure tests' exact model unless one says)."""
    identity = {"checkpoint": "the-reference", "revision": None, "content_hash": "sha256:" + "ef" * 32}

    def __init__(self, checkpoint, revision=None):
        pass

    def answers(self, cases):
        return [{"top1": c["tokens"][1], "top1_logit": 1.0, "logits": [0.0, 1.0]} for c in cases]


@pytest.fixture
def only_speculative(monkeypatch):
    """`oracles.measure` with the eight bundle-run oracles left out, so that the speculative one runs alone, and an
    exact model that agrees with plain decode."""
    monkeypatch.setattr(oracles, "NAMES", ())
    monkeypatch.setattr(oracles, "tokenizer_mismatches", lambda bundle, entry: [])
    monkeypatch.setattr(speculative, "ExactModel", Agreeing)


def test_measure_runs_the_oracle_after_the_eight(tmp_path, monkeypatch):
    """The speculative oracle follows the bundle-run ones (two of them stand in for the eight here)."""
    def stub(name):
        return lambda run, bundle, entry, log: (oracles.result(name, True, None, "stub"), None)

    monkeypatch.setattr(oracles, "NAMES", ("determinism", "known_answers"))
    monkeypatch.setitem(oracles.ORACLES, "determinism", stub("determinism"))
    monkeypatch.setitem(oracles.ORACLES, "known_answers", stub("known_answers"))
    monkeypatch.setattr(oracles, "tokenizer_mismatches", lambda bundle, entry: [])
    opts = given_options(write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])])), tie_margin=0.0625)
    oracles.check_inputs(Bundle(), opts)
    results, gate_list, _ = oracles.measure(Bundle(), (None, None), Plain(), opts, log=lambda line: None)
    assert [r["name"] for r in results] == ["determinism", "known_answers", "speculative_exactness"]
    assert [g["name"] for g in gate_list] == ["oracles.determinism", "oracles.known_answers",
                                              "oracles.speculative_exactness", "oracles.tokenizer_mismatches"]


@pytest.mark.parametrize("mode", ["exact", "lut4-g32"])
@pytest.mark.parametrize("tokens, passed", [([4, 6, 0, 0, 0, 0], True), ([4, 5, 3, 3, 3, 3], False)])
def test_measure_gates_the_oracle_in_every_mode(tmp_path, only_speculative, mode, tokens, passed):
    bundle = Bundle(mode=mode)
    opts = given_options(write(tmp_path, document([stream(tokens)])), tie_margin=0.0625)
    oracles.check_inputs(bundle, opts)
    lines = []
    results, gate_list, samples = oracles.measure(bundle, (None, None), Plain(), opts, log=lines.append)
    assert [r["name"] for r in results] == ["speculative_exactness"] and results[0]["passed"] is passed
    assert {"name": "oracles.speculative_exactness", "op": "==", "threshold": 1, "value": int(passed),
            "passed": passed} in gate_list
    assert samples["speculative_exactness"]["streams"][0]["verdict"] == ("tie" if passed else "above_margin")
    assert lines[0].startswith("  speculative_exactness: case: diverges at token")
    assert lines[-1].startswith(f"  speculative_exactness: {'pass' if passed else 'FAIL'}: 1 streams")
    assert "reported, not gated" not in results[0]["detail"]


def test_measure_appeals_to_the_evaluations_own_reference(tmp_path, only_speculative, monkeypatch):
    """`oracles.measure` gives the oracle the evaluation's reference as its exact model (refs.bundle_source):
    --reference and --revision when given, else the checkpoint the bundle was converted from, at its revision."""
    seen = []

    class Reference:
        identity = {"checkpoint": "src", "revision": None, "content_hash": "sha256:" + "cd" * 32}

        def __init__(self, checkpoint, revision=None):
            seen.append((checkpoint, revision))

        def answers(self, cases):
            return [{"top1": c["tokens"][1], "top1_logit": 1.0, "logits": [0.99, 1.0]} for c in cases]

    monkeypatch.setattr(speculative, "ExactModel", Reference)
    bundle = Bundle()
    bundle.manifest = {"model": {"source": "src", "revision": "a" * 40}}       # this bundle's own source
    for reference, revision, want in ((None, None, ("src", "a" * 40)), ("other", "b" * 40, ("other", "b" * 40))):
        opts = given_options(write(tmp_path, document([stream([4, 7, 0], "far")])), tie_margin=0.0625,
                             reference=reference, revision=revision)
        oracles.check_inputs(bundle, opts)
        results, _, samples = oracles.measure(bundle, (None, None), Plain(), opts, log=lambda line: None)
        assert results[0]["passed"] and seen[-1] == want
        assert samples["speculative_exactness"]["streams"][0]["verdict"] == speculative.APPEAL


def test_measure_leaves_the_oracle_out_without_streams(only_speculative):
    results, gate_list, samples = oracles.measure(Bundle(), (None, None), Plain(),
                                                  options(speculative=None, tie_margin=None, speculative_streams=None),
                                                  log=lambda line: None)
    assert results == [] and "speculative_exactness" not in samples
    assert [g["name"] for g in gate_list] == ["oracles.tokenizer_mismatches"]


def test_the_oracle_fails_alone_when_plain_decode_cannot_judge(tmp_path, only_speculative, capsys):
    opts = given_options(write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])])), tie_margin=0.0625)
    oracles.check_inputs(Bundle(), opts)
    fake = Plain(lambda step, logits: (np.full(8, np.inf, np.float32), 0) if step == 3 else
                 (logits, int(np.argmax(logits))))
    results, gate_list, _ = oracles.measure(Bundle(), (None, None), fake, opts, log=lambda line: None)
    (found,) = results
    assert not found["passed"] and found["detail"].startswith("could not run: RunError(")
    assert "non-finite logits at token 3" in found["detail"]
    assert "1 decode steps gave non-finite logits" in found["detail"]
    assert {"name": "oracles.speculative_exactness", "op": "==", "threshold": 1, "value": 0,
            "passed": False} in gate_list


def parse(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    add_command(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(["eval", "oracles", *map(str, argv)])


def test_the_command_line_takes_the_streams_the_margin_and_what_they_must_hold(tmp_path):
    args = parse("b.soliton", "--speculative", tmp_path / "s.json", "--tie-margin", "0.0625", "--stream-prompts",
                 "given", "--stream-tokens", "12", "--stream-stop-at-eos")
    assert args.speculative == tmp_path / "s.json" and args.tie_margin == 0.0625
    assert (args.stream_prompts, args.stream_tokens, args.stream_stop_at_eos) == ("given", 12, True)
    plain = parse("b.soliton")
    assert plain.speculative is None and plain.tie_margin is None


@pytest.mark.parametrize("option, value", [("--tie-margin", "-0.01"), ("--tie-margin", "nan"), ("--tie-margin", "inf"),
                                           ("--tie-margin", "wide"), ("--stream-tokens", "0"),
                                           ("--stream-tokens", "1025"), ("--stream-tokens", "8.5"),
                                           ("--stream-prompts", "content-v2")])
def test_the_command_line_refuses_values_the_oracle_cannot_take(option, value, capsys):
    with pytest.raises(SystemExit):
        parse("b.soliton", "--speculative", "s.json", "--tie-margin", "0.1", option, value)
    assert option in capsys.readouterr().err


def test_soliton_eval_refuses_a_bad_file_before_any_reference_is_built(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner.Bundle, "read", classmethod(lambda cls, path: Bundle()))

    def never(*args, **kwargs):
        raise AssertionError("the references were reached")

    monkeypatch.setattr(report.refs, "bundle_source", never)
    bad = document([stream([4, 5, 2, 1, 3, 7])], units="cpu_and_ne")
    args = parse("b.soliton", "--speculative", write(tmp_path, bad), "--tie-margin", "0.0625", "--units", "cpu_only",
                 "--store", tmp_path / "store")
    assert report.run_command(args, "oracles", log=lambda line: None) == 2
    assert "error:" in capsys.readouterr().out and not (tmp_path / "store").exists()


# ---------------------------------------------------------------------------------- the tiny bundle, a real runtime


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runtime"))


TINY_PROMPT = [5, 17, 23, 9, 41, 3, 77]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from test_prototype import packaged

    return runner.Bundle.read(packaged(tmp_path_factory.mktemp("speculative"))[0])


@pytest.fixture(scope="module")
def stopping(tiny, tmp_path_factory):
    """The tiny model packaged again with an end-of-text id its greedy continuation of TINY_PROMPT emits at step k (its
    first time, k >= 2), named by the checkpoint's generation_config.json, as a real checkpoint names it; the model's
    weights are seeded, so both bundles continue the prompt alike: (the bundle, the id, k)."""
    import test_prototype

    with runner.Runner(tiny, "prototype", "cpu_only") as run:
        session = run.session()
        try:
            plain, _ = runner.generate(session, TINY_PROMPT, 24)
        finally:
            session.close()
    k = next(i for i in range(2, 24) if plain[i] not in plain[:i] and plain[i] not in tiny.stop_ids())
    original = test_prototype.write_tiny

    def with_end_of_text(directory, *args, **kwargs):
        path = original(directory, *args, **kwargs)
        (path / "generation_config.json").write_text(json.dumps({"eos_token_id": [plain[k]]}))
        return path

    patch = pytest.MonkeyPatch()
    patch.setattr(test_prototype, "write_tiny", with_end_of_text)
    try:
        path = test_prototype.packaged(tmp_path_factory.mktemp("stopping"))[0]
    finally:
        patch.undo()
    return runner.Bundle.read(path), plain[k], k


@pytest.mark.parametrize("runtime", ["prototype", "swift"])
def test_the_oracle_on_the_tiny_bundle_through_a_runtime(tiny, tmp_path, runtime):
    """Plain decode of the tiny model's bundle on Core ML's CPU, recorded with its logits, is the stream a drafter that
    offers plain decode's own continuation gives: identical. Its runner-up at step 5 is a tie under a margin above the
    step's top-two margin and fails at that margin exactly. Nothing runs on the Neural Engine."""
    if runtime == "swift":
        from soliton_runtime import binding

        try:
            binding.library()
        except (FileNotFoundError, OSError) as exc:
            pytest.skip(f"no runtime library here: {exc}")
    prompt = [5, 17, 23, 9, 41, 3, 77]
    with runner.Runner(tiny, runtime, "cpu_only") as run:
        session = run.session()
        try:
            plain, rows = runner.generate(session, prompt, 12, keep_logits=True)
        finally:
            session.close()
        logits = np.asarray(rows[5], np.float64)
        second = speculative.runner_up(logits, plain[5])
        gap = float(logits[plain[5]] - logits[second])
        diverged = plain[:5] + [second] + plain[6:]
        doc = document([stream(plain, "same", prompt), stream(diverged, "runner-up", prompt)], generate=12)
        doc["bundle_hash"] = tiny.content_hash
        bigger = np.nextafter(gap, np.inf)
        found, samples = speculative.oracle(run, tiny, given(tiny, write(tmp_path, doc), bigger, doc), bigger,
                                            log=lambda line: None)
        assert found["passed"], found["detail"]
        assert [r["verdict"] for r in samples["streams"]] == ["identical", "tie"]
        assert samples["streams"][1]["gap"] == gap == samples["streams"][1]["top_two_margin"]
        found, samples = speculative.oracle(run, tiny, given(tiny, write(tmp_path, doc), gap, doc), gap,
                                            log=lambda line: None)
        assert not found["passed"] and found["first_divergence"] == 5
        assert samples["streams"][1]["verdict"] == "above_margin"


def test_streams_from_another_bundle_or_units_are_refused_on_the_tiny_bundle(tiny, tmp_path):
    doc = document([stream([4, 5, 2], prompt=[5, 17])], generate=3)
    with pytest.raises(runner.RunError, match="the streams ran on bundle"):
        given(tiny, write(tmp_path, doc), 0.1, doc)
    doc = copy.deepcopy(doc) | {"bundle_hash": tiny.content_hash}
    with pytest.raises(runner.RunError, match="so plain decode must too"):
        given(tiny, write(tmp_path, doc), 0.1, doc, units="cpu_and_ne")


def test_the_oracle_stops_at_the_bundles_own_end_of_text_ids(stopping, tmp_path):
    """With the streams stopping at end of text, plain decode stops at runner.Bundle.stop_ids() (the manifest's
    end-of-text ids and the tokenizer's, the ids `soliton run` stops at): a stream that stops there with it is
    identical, one that goes on past it fails; run to their length instead, the same stream ends early."""
    bundle, end, k = stopping
    stop = bundle.stop_ids()
    assert end in stop and bundle.manifest["eos_token_ids"] == [end]
    with runner.Runner(bundle, "prototype", "cpu_only") as run:
        session = run.session()
        try:
            plain, _ = runner.generate(session, TINY_PROMPT, 24, stop=stop)
        finally:
            session.close()
        assert len(plain) == k + 1 and plain[-1] == end          # it stops, at its own end of text
        doc = document([stream(plain, "stops", TINY_PROMPT), stream(plain + [plain[0]], "goes-on", TINY_PROMPT)],
                       generate=24, stop=True)
        doc["bundle_hash"] = bundle.content_hash
        found, samples = speculative.oracle(run, bundle, given(bundle, write(tmp_path, doc), 0.0, doc), 0.0,
                                            log=lambda line: None)
        assert [r["verdict"] for r in samples["streams"]] == ["identical", "ran_past_end"] and not found["passed"]
        assert samples["streams"][1]["first_divergence"] == k + 1
        assert samples["stop_ids"] == sorted(stop) and samples["stop_at_eos"] is True
        running = document([stream(plain, "stops", TINY_PROMPT)], generate=24)
        running["bundle_hash"] = bundle.content_hash
        _, samples = speculative.oracle(run, bundle, given(bundle, write(tmp_path, running, "running.json"), 0.0,
                                                           running), 0.0, log=lambda line: None)
        assert samples["streams"][0]["verdict"] == "ended_early" and samples["streams"][0]["first_divergence"] == k + 1


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    import mlx.core as mx

    from soliton.models.qwen3_5.tests.configs import write_tiny

    return write_tiny(tmp_path_factory.mktemp("exact"), mx.bfloat16)


def test_the_exact_model_reads_a_cases_end_through_its_chunks_as_one_pass_does(tiny_checkpoint):
    """exact.answers runs a case in chunks of CHUNK through a prompt cache and keeps its last position: for a case
    longer than a chunk, the first choice and the asked tokens' logits one pass over the whole case gives."""
    import mlx.core as mx
    from mlx_lm.utils import load_model

    from soliton_harness.eval import exact

    model, _ = load_model(tiny_checkpoint)
    model.set_dtype(mx.float32)
    ids = [int(t) for t in np.random.default_rng(0).integers(2, 1024, exact.CHUNK + 37)]
    (answer,) = exact.answers(model, [{"ids": ids, "tokens": [5, 9]}])
    whole = np.asarray(model(mx.array([ids]))[0, -1].astype(mx.float32), np.float64)
    assert answer["top1"] == int(np.argmax(whole))
    assert answer["top1_logit"] == pytest.approx(float(whole.max()), abs=5e-3)
    assert answer["logits"] == pytest.approx([float(whole[5]), float(whole[9])], abs=5e-3)


def test_the_exact_model_runs_in_a_process_of_its_own_with_tf32_off(tiny_checkpoint, monkeypatch):
    from soliton_harness.eval import exact

    result = exact.run(tiny_checkpoint, [{"ids": [5, 17, 23, 9], "tokens": [1, 2]}])
    (answer,) = result["answers"]
    assert 0 <= answer["top1"] < 1024 and np.isfinite([answer["top1_logit"], *answer["logits"]]).all()
    assert answer["top1_logit"] >= max(answer["logits"]) and set(result["versions"]) == {"mlx", "mlx_lm"}
    monkeypatch.setenv("MLX_ENABLE_TF32", "1")
    with pytest.raises(exact.ExactError, match="MLX_ENABLE_TF32=0"):
        exact.main([str(tiny_checkpoint), "cases.json", "answers.json"])
