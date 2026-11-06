"""The speculative exactness oracle (`soliton eval oracles --speculative`, plan step 2.6) on fixtures: recorded
speculative streams judged against plain decode of a fixed model whose every logit is in
fixtures/speculative/plain-decode.json, each case with its tie margin and the verdict the oracle must give. Divergences
whose gap is under the margin pass as ties and those at or above it fail, and both are logged; so are streams that end
early or run past plain decoding's end of text. Then: what a streams file must hold (refused before anything runs),
the pinned prompt set, the oracle inside `soliton eval oracles`, and the tiny model's bundle through a real runtime.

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
        self.steps, self.sessions, self.nonfinite = 0, 0, 0
        self.fault = fault or (lambda step, logits: (logits, int(np.argmax(logits))))

    def open_session(self, prefill="program", sampling=None):
        assert prefill == "program" and sampling is None
        self.sessions += 1
        return Replay(self)

    def session(self, prefill="program", sampling=None):
        return runner.Session(self, prefill, sampling)

    def check(self, where, force=False):
        pass


class Bundle:
    """What the oracle reads from a bundle: its hash, vocabulary, KV capacity, stop ids, tokenizer and mode."""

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


def judged(tmp_path, doc, margin, bundle=None, fake=None):
    bundle = bundle or Bundle()
    prepared = speculative.prepare(bundle, write(tmp_path, doc), "cpu_only", margin)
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


@pytest.mark.parametrize("doc, units, margin, message", [
    (broken(lambda d: None), "cpu_only", None, "--speculative needs the bundle's tie margin"),
    (broken(lambda d: d.update(bundle_hash="sha256:" + "0" * 64)), "cpu_only", 0.0625, "the streams ran on bundle"),
    (broken(lambda d: None), "cpu_and_ne", 0.0625, "the streams ran on cpu_only, so plain decode must too"),
    (broken(lambda d: d["streams"][1].update(prompt_id="a")), "cpu_only", 0.0625, "prompt ids repeat"),
    (broken(lambda d: d["streams"][0]["tokens"].append(2)), "cpu_only", 0.0625, "holds 7 tokens, more than the 6"),
    (broken(lambda d: d["streams"][1].update(tokens=[4, 8])), "cpu_only", 0.0625, "token 8, outside the bundle's"),
    (broken(lambda d: d["streams"][1].update(prompt_tokens=[8])), "cpu_only", 0.0625, "token 8, outside the bundle's"),
    (broken(lambda d: d["streams"][1].update(prompt_tokens=[1] * 60)), "cpu_only", 0.0625,
     "60 prompt tokens and 6 generated pass the bundle's KV capacity of 64"),
    (broken(lambda d: d.update(sampling="top_p")), "cpu_only", 0.0625, "not a soliton-token-streams v1 file"),
    (broken(lambda d: d.update(generate_tokens=1025)), "cpu_only", 0.0625, "not a soliton-token-streams v1 file"),
    (broken(lambda d: d.update(prompt_set="soliton-prompts/content-v2@sha256:" + "0" * 16)), "cpu_only", 0.0625,
     "the oracle pins soliton-prompts/content-v1@sha256:f61a5db897b8857a only"),
], ids=["no margin", "another bundle", "other units", "repeated ids", "more than asked", "token past the vocabulary",
        "prompt past the vocabulary", "past the capacity", "sampled", "past 1,024 tokens", "an unpinned set"])
def test_a_file_that_does_not_hold_what_it_claims_is_refused_before_anything_runs(tmp_path, doc, units, margin,
                                                                                    message):
    with pytest.raises(runner.RunError, match=message.replace("(", r"\(").replace(")", r"\)")):
        speculative.prepare(Bundle(), write(tmp_path, doc), units, margin)


def test_a_prompt_and_generation_that_fill_the_capacity_exactly_are_taken(tmp_path):
    doc = document([stream([4, 5, 2, 1, 3, 7], prompt=[1] * 59)])     # 59 + 6 - 1 = 64 positions
    assert speculative.prepare(Bundle(), write(tmp_path, doc), "cpu_only", 0.0)["document"] == doc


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
    prepared = speculative.prepare(big(), write(tmp_path, pinned_document()), "cpu_only", 0.0625)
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
        speculative.prepare(big(), write(tmp_path, edited(change)), "cpu_only", 0.0625)


def test_the_pinned_set_must_be_rendered_by_a_working_tokenizer(tmp_path):
    with pytest.raises(runner.RunError, match="the bundle's tokenizer cannot render the pinned set"):
        speculative.prepare(Bundle(vocab=VOCAB, capacity=None), write(tmp_path, pinned_document()), "cpu_only", 0.1)


def test_a_changed_set_file_is_refused(tmp_path, monkeypatch):
    copied = tmp_path / "content-v1.json"
    copied.write_bytes(speculative.SET_FILE.read_bytes().replace(b"night train", b"night ferry"))
    monkeypatch.setattr(speculative, "SET_FILE", copied)
    with pytest.raises(runner.RunError, match="not the pinned sha256:e7f3cefba05a"):
        speculative.prepare(big(), write(tmp_path, pinned_document()), "cpu_only", 0.0625)


# ------------------------------------------------------------------------------------- inside soliton eval oracles


def options(**kw):
    kw.setdefault("units", "cpu_only")
    return argparse.Namespace(**kw)


def test_check_inputs_keeps_the_prepared_streams_and_refuses_a_margin_alone(tmp_path):
    none = options(speculative=None, tie_margin=None)
    oracles.check_inputs(Bundle(), none)
    assert none.speculative_streams is None
    with pytest.raises(runner.RunError, match="--tie-margin is the speculative oracle's"):
        oracles.check_inputs(Bundle(), options(speculative=None, tie_margin=0.1))
    path = write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])]))
    with pytest.raises(runner.RunError, match="needs the bundle's tie margin"):
        oracles.check_inputs(Bundle(), options(speculative=path, tie_margin=None))
    given = options(speculative=path, tie_margin=0.0625)
    oracles.check_inputs(Bundle(), given)
    assert given.speculative_streams["path"] == str(path)


@pytest.fixture
def only_speculative(monkeypatch):
    """`oracles.measure` with the eight bundle-run oracles left out, so that the speculative one runs alone."""
    monkeypatch.setattr(oracles, "NAMES", ())
    monkeypatch.setattr(oracles, "tokenizer_mismatches", lambda bundle, entry: [])


@pytest.mark.parametrize("mode", ["exact", "lut4-g32"])
@pytest.mark.parametrize("tokens, passed", [([4, 6, 0, 0, 0, 0], True), ([4, 5, 3, 3, 3, 3], False)])
def test_measure_runs_the_oracle_last_and_gates_it_in_every_mode(tmp_path, only_speculative, mode, tokens, passed):
    bundle = Bundle(mode=mode)
    opts = options(speculative=write(tmp_path, document([stream(tokens)])), tie_margin=0.0625)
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


def test_measure_leaves_the_oracle_out_without_streams(only_speculative):
    results, gate_list, samples = oracles.measure(Bundle(), (None, None), Plain(),
                                                  options(speculative=None, tie_margin=None, speculative_streams=None),
                                                  log=lambda line: None)
    assert results == [] and "speculative_exactness" not in samples
    assert [g["name"] for g in gate_list] == ["oracles.tokenizer_mismatches"]


def test_the_oracle_fails_alone_when_plain_decode_cannot_judge(tmp_path, only_speculative, capsys):
    opts = options(speculative=write(tmp_path, document([stream([4, 5, 2, 1, 3, 7])])), tie_margin=0.0625)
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


def test_the_command_line_takes_the_streams_and_the_margin(tmp_path):
    args = parse("b.soliton", "--speculative", tmp_path / "s.json", "--tie-margin", "0.0625")
    assert args.speculative == tmp_path / "s.json" and args.tie_margin == 0.0625
    plain = parse("b.soliton")
    assert plain.speculative is None and plain.tie_margin is None


@pytest.mark.parametrize("margin", ["-0.01", "nan", "inf", "wide"])
def test_the_command_line_refuses_a_margin_that_is_not_a_finite_number_of_at_least_0(margin, capsys):
    with pytest.raises(SystemExit):
        parse("b.soliton", "--speculative", "s.json", "--tie-margin", margin)
    assert "--tie-margin" in capsys.readouterr().err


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


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from test_prototype import packaged

    return runner.Bundle.read(packaged(tmp_path_factory.mktemp("speculative"))[0])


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
        found, samples = speculative.oracle(run, tiny, speculative.prepare(tiny, write(tmp_path, doc), "cpu_only",
                                                                            bigger), bigger, log=lambda line: None)
        assert found["passed"], found["detail"]
        assert [r["verdict"] for r in samples["streams"]] == ["identical", "tie"]
        assert samples["streams"][1]["gap"] == gap == samples["streams"][1]["top_two_margin"]
        found, samples = speculative.oracle(run, tiny, speculative.prepare(tiny, write(tmp_path, doc), "cpu_only", gap),
                                            gap, log=lambda line: None)
        assert not found["passed"] and found["first_divergence"] == 5
        assert samples["streams"][1]["verdict"] == "above_margin"


def test_streams_from_another_bundle_or_units_are_refused_on_the_tiny_bundle(tiny, tmp_path):
    doc = document([stream([4, 5, 2], prompt=[5, 17])], generate=3)
    with pytest.raises(runner.RunError, match="the streams ran on bundle"):
        speculative.prepare(tiny, write(tmp_path, doc), "cpu_only", 0.1)
    doc = copy.deepcopy(doc) | {"bundle_hash": tiny.content_hash}
    with pytest.raises(runner.RunError, match="so plain decode must too"):
        speculative.prepare(tiny, write(tmp_path, doc), "cpu_and_ne", 0.1)
