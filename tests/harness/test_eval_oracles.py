"""`soliton eval oracles` judged like product code: a fake runtime (a deterministic language model of the token
history behind runner.Session) passes every oracle, and each fault an oracle exists to catch makes that oracle fail:
a reset that keeps state (fresh context), a run that differs from the next (determinism), a prefill call that loses a
token (chunk seams), a prefill that drops the decode steps' state (turn seams), a perturbed decode (greedy pins,
teacher-forced top-1), a model that does not echo or answer (sentinel echo, known answers)."""
import json
import types

import numpy as np
import pytest

from soliton_harness.eval import documents, metrics, oracles, prompts, runner

V = 128


class LM:
    """Logits of a token history: they depend on its last token, its length and the sum of its tokens, so a state
    carried wrongly changes them."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.a, self.b, self.c = rng.normal(0, 4, (V, V)), rng.normal(0, 1, (11, V)), rng.normal(0, 1, (13, V))

    def logits(self, history):
        return (self.a[history[-1] % V] + self.b[len(history) % 11] + self.c[sum(history) % 13]).astype(np.float32)

    def greedy(self, prompt, count):
        history, out, margins = list(prompt), [], []
        for _ in range(count):
            lp = metrics.log_softmax(self.logits(history))
            token = int(np.argmax(lp))
            margins.append(float(lp[token] - np.partition(lp, -2)[-2]))
            out.append(token)
            history.append(token)
        return out, margins


class Native:
    """A fake runtime session; `faults` names the bugs it has."""

    def __init__(self, fake, sampling, index, route="program"):
        self.fake, self.sampling, self.index, self.history, self.decoded = fake, sampling, index, [], 0
        self.rng = np.random.default_rng(sampling[3] if sampling else 0)
        self.route, self.by_decode = route, 0

    def stats(self):
        if "uncounted" in self.fake.faults:                       # a library older than its prefill routes
            return {"position": len(self.history)}
        return {"prefill_decode_tokens": 0 if "ignored-route" in self.fake.faults else self.by_decode}

    def prefill(self, ids):
        ids = list(ids)
        if self.route == "decode" or "no-program" in self.fake.faults:
            self.by_decode += len(ids)
        if "short-call" in self.fake.faults and self.history and len(ids) < 64:
            ids = ids[:-1]                                          # a right-padded chunk from a non-zero state
        if "turn" in self.fake.faults and self.decoded:
            self.history = self.history[:len(self.history) - self.decoded]   # the decode steps' state is lost
        self.history += ids

    def decode(self, token):
        self.history.append(int(token))
        self.decoded += 1
        logits = self.fake.lm.logits(self.history)
        if "nondeterministic" in self.fake.faults and self.index % 2:
            logits = logits + np.random.default_rng(self.index).normal(0, 2, V).astype(np.float32)
        if "perturbed" in self.fake.faults and len(self.history) > 6:
            logits = logits + np.random.default_rng(len(self.history)).normal(0, 3, V).astype(np.float32)
        if "nan" in self.fake.faults:
            logits = logits.copy()
            logits[5] = np.nan                                     # an fp16 overflow, say
        if self.sampling:
            p = np.exp(metrics.log_softmax(logits / self.sampling[0]))
            return logits, int(self.rng.choice(V, p=p / p.sum())) if np.isfinite(p).all() else 0
        return logits, int(np.argmax(logits))

    def reset(self):
        if "leaky-reset" not in self.fake.faults:
            self.history, self.decoded = [], 0
        self.rng = np.random.default_rng(self.sampling[3] if self.sampling else 0)

    def close(self):
        pass


class Fake:
    """A fake runner: runner.Session over Native sessions, no memory guard."""
    runtime = "swift"

    def __init__(self, lm, faults=()):
        self.lm, self.faults, self.count = lm, set(faults), 0

    def open_session(self, prefill="program", sampling=None):
        self.count += 1
        return Native(self, sampling, self.count, prefill)

    def session(self, prefill="program", sampling=None):
        return runner.Session(self, prefill, sampling)

    def check(self, where, force=False):
        pass


class Chars:
    """A character tokenizer whose chat template renders messages verbatim."""
    chat_template = "messages"

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % V for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages) + ("<assistant>" if add_generation_prompt
                                                                              else "")
        return self.encode(text) if tokenize else text


class Bundle:
    mode, capacity = "exact", 8192
    component = {"step_programs": {"decode_t8192": [], "prefill_t8192": []}}

    def tokenizer(self):
        return Chars()

    def stop_ids(self):
        return {0}


def suite_entry(lm):
    texts = []
    for item in prompts.PROMPT_SETS[oracles.SUITE]:
        tokens = prompts.render(Chars(), item)
        continuation, margins = lm.greedy(tokens, oracles.PIN_TOKENS)
        texts.append({"tokens": tokens, "continuation": continuation, "continuation_margins": margins})
    return types.SimpleNamespace(meta={"prompts": texts})


class ParityEntry:
    """The parity set's reference: the fake model's log-probabilities at 32 positions of four texts."""

    def __init__(self, lm):
        rng = np.random.default_rng(3)
        self.texts = [[int(t) for t in rng.integers(1, V, 60)] for _ in range(4)]
        self.meta = {"prompts": [{"tokens": t, "evaluated": [20, 52]} for t in self.texts]}
        self.lp = np.stack([np.stack([metrics.log_softmax(lm.logits(t[:p + 1])) for p in range(20, 52)])
                            for t in self.texts]).astype(np.float16)

    def logprobs(self):
        return self.lp

    def ranges(self, index):
        return [self.meta["prompts"][index]["evaluated"]]

    def top2(self):
        return None


def run_oracle(name, faults=(), lm=None):
    lm = lm or LM()
    entry = ParityEntry(lm) if name == "teacher_forced_top1" else suite_entry(lm)
    found, samples = oracles.ORACLES[name](Fake(lm, faults), Bundle(), entry, lambda line: None)
    return found, samples


@pytest.mark.parametrize("name", ["greedy_pins", "teacher_forced_top1", "determinism", "fresh_context", "chunk_seam",
                                  "turn_seam"])
def test_a_correct_runtime_passes(name):
    found, _ = run_oracle(name)
    assert found["passed"] and found["first_divergence"] is None, found


@pytest.mark.parametrize("name, fault", [("greedy_pins", "perturbed"), ("teacher_forced_top1", "perturbed"),
                                         ("determinism", "nondeterministic"), ("fresh_context", "leaky-reset"),
                                         ("chunk_seam", "short-call"), ("turn_seam", "turn")])
def test_each_oracle_catches_its_fault(name, fault):
    found, _ = run_oracle(name, faults=[fault])
    assert not found["passed"], found


def test_a_fault_is_caught_by_its_own_oracle_alone():
    """A prefill that drops the decode steps' state breaks the turn seam, which prefills after decoding, but not the
    chunk seam, whose prefills come first."""
    assert run_oracle("chunk_seam", faults=["turn"])[0]["passed"]
    assert not run_oracle("turn_seam", faults=["turn"])[0]["passed"]


def test_pins_report_where_they_diverge():
    found, samples = run_oracle("greedy_pins", faults=["perturbed"])
    first = min(r["first_divergence"] for r in samples["pins"] if r["first_divergence"] is not None)
    assert found["first_divergence"] == first and "diverges at token" in found["detail"]


def test_pins_fail_when_the_bundles_tokenizer_renders_a_prompt_otherwise():
    lm = LM()
    entry = suite_entry(lm)
    entry.meta["prompts"][9]["tokens"] = entry.meta["prompts"][9]["tokens"] + [7]   # another chat template, say
    found, samples = oracles.greedy_pins(Fake(lm), Bundle(), entry, lambda line: None)
    assert not found["passed"] and samples["tokenizer_mismatches"] == [prompts.PROMPT_SETS[oracles.SUITE][9]["id"]]
    assert "renders 1 suite prompts otherwise" in found["detail"]


def test_a_decode_route_the_runtime_ignores_is_caught():
    lm = LM()
    with pytest.raises(runner.RunError, match="by decode steps"):
        oracles.chunk_seam(Fake(lm, ["ignored-route"]), Bundle(), suite_entry(lm), lambda line: None)


class Echo(Fake):
    """A fake whose sessions answer as the model is asked: the sentinel repeated, or the known answer."""

    def __init__(self, lm, wrong=0):
        super().__init__(lm)
        self.wrong, self.asked = wrong, 0


def answering(monkeypatch, fake, answer):
    """Make oracles' generation return `answer(prompt text)` encoded, for the first call after each session."""
    real = runner.generate

    def generate(session, prompt, count, stop=(), keep_logits=False):
        if isinstance(session.runner, Echo):
            fake.asked += 1
            text = answer(Chars().decode(prompt), fake.asked <= fake.wrong)
            return Chars().encode(text)[:count] + [0], None
        return real(session, prompt, count, stop, keep_logits)

    monkeypatch.setattr(runner, "generate", generate)


def test_sentinels_echoed_pass_and_missed_fail(monkeypatch):
    def echo(text, wrong):
        sentinel = text.split(": ", 1)[1].split("<", 1)[0]
        return "Sure: " + ("XXXX" if wrong else sentinel)

    for wrong, passed in ((0, True), (1, True), (2, False)):
        fake = Echo(LM(), wrong)
        answering(monkeypatch, fake, echo)
        found, rows = oracles.sentinel_echo(fake, Bundle(), None, print)
        assert found["passed"] is passed and len({r["sentinel"] for r in rows}) == oracles.SENTINELS
        assert sum(r["echoed"] for r in rows) == oracles.SENTINELS - wrong


def test_sentinels_are_drawn_afresh_each_run(monkeypatch):
    fake = Echo(LM())
    answering(monkeypatch, fake, lambda text, wrong: "nothing")
    first = [r["sentinel"] for r in oracles.sentinel_echo(fake, Bundle(), None, print)[1]]
    second = [r["sentinel"] for r in oracles.sentinel_echo(fake, Bundle(), None, print)[1]]
    assert first != second


def test_known_answers_are_judged_by_their_words(monkeypatch):
    known = [item for item in prompts.PROMPT_SETS[oracles.SUITE] if item["role"] == "known"]

    def answer(text, wrong):
        item = next(i for i in known if i["messages"][0]["content"] in text)
        return "I am not sure" if wrong else f"The answer is {item['answers'][0]}."

    lm = LM()
    for wrong, passed in ((0, True), (3, True), (4, False)):
        fake = Echo(lm, wrong)
        answering(monkeypatch, fake, answer)
        found, rows = oracles.known_answers(fake, Bundle(), suite_entry(lm), print)
        assert found["passed"] is passed and sum(r["correct"] for r in rows) == len(known) - wrong


def test_an_answer_must_be_a_whole_word():
    assert oracles.answered("It is 56.", ["56"]) and not oracles.answered("It is 156.", ["56"])
    assert oracles.answered("paris", ["Paris"]) and not oracles.answered("Parisian", ["Paris"])


def test_native_bundles_report_pins_and_top1_without_gating_them(monkeypatch):
    lm = LM()
    monkeypatch.setattr(oracles, "ORACLES", {name: (lambda run, bundle, entry, log, name=name: (
        oracles.result(name, name != "greedy_pins", None, "x"), {})) for name in oracles.NAMES})
    native = Bundle()
    native.mode = "lut4-g32"
    results, gate_list, _ = oracles.measure(native, [suite_entry(lm), ParityEntry(lm)], Fake(lm), None, print)
    assert {g["name"] for g in gate_list} == {f"oracles.{n}" for n in oracles.NAMES} - {
        "oracles.greedy_pins", "oracles.teacher_forced_top1"} | {"oracles.tokenizer_mismatches"}
    assert "not gated" in results[0]["detail"] and all(g["passed"] for g in gate_list)
    _, exact_gates, _ = oracles.measure(Bundle(), [suite_entry(lm), ParityEntry(lm)], Fake(lm), None, print)
    assert {g["name"]: g["passed"] for g in exact_gates}["oracles.greedy_pins"] is False


def test_the_documents_the_oracles_read_are_pinned():
    assert documents.texts("long-v1") and documents.texts("parity-v1")


class Readings:
    """Memory readings for the guard: pressure levels in turn, no swap growth, 10 GB wired."""

    def __init__(self, levels):
        self.levels = list(levels)

    def memory_pressure(self, timeout_s=None):
        return self.levels.pop(0) if self.levels else 1

    def swap_used_bytes(self, timeout_s=None):
        return 0

    def wired_bytes(self, timeout_s=None):
        return 10 * 2**30


def test_the_guard_reads_at_most_once_an_interval_and_stops_at_critical_pressure():
    now = [0.0]
    guard = runner.Guard(Readings([4, 4, 4]), interval_s=1.0, clock=lambda: now[0])
    guard.check("a")                                   # the first critical reading
    guard.check("b")                                   # within the interval: not read
    now[0] = 1.5
    guard.check("c")                                   # the second
    with pytest.raises(runner.GuardStop, match="critical at 3 readings"):
        guard.check("d", force=True)                   # forced (after a prefill): the third
    assert guard.peak_wired == 10 * 2**30


def test_a_runtime_refusal_is_a_run_error():
    from soliton_runtime import binding

    fake = Fake(LM())
    session = fake.session()
    session.native.decode = lambda token: (_ for _ in ()).throw(binding.SolitonError(7, "the KV cache is full"))
    with pytest.raises(runner.RunError, match="the swift runtime: SOLITON_E_CAPACITY"):
        session.decode(3)
    with pytest.raises(runner.RunError, match="only the prototype"):
        session.capture = True



@pytest.mark.parametrize("name", ["determinism", "fresh_context", "chunk_seam", "turn_seam"])
def test_non_finite_logits_never_pass(name):
    found, samples = run_oracle(name, faults=["nan"])
    assert not found["passed"], found
    json.dumps(metrics.json_safe(samples), allow_nan=False)        # the samples still serialize


def test_measure_fails_an_oracle_that_saw_non_finite_logits_and_goes_on(monkeypatch):
    lm = LM()

    def fine(run, bundle, entry, log):
        return oracles.result("determinism", True, None, "identical"), {}

    def nan_steps(run, bundle, entry, log):
        session = run.session()
        runner.generate(session, [1, 2, 3, 4], 6)              # the "nan" fault: every step non-finite
        return oracles.result("chunk_seam", True, None, "x"), {}

    def broken(run, bundle, entry, log):
        raise runner.RunError("the KV cache holds 128 positions")

    monkeypatch.setattr(oracles, "NAMES", ("determinism", "chunk_seam", "turn_seam"))
    monkeypatch.setattr(oracles, "ORACLES", {"determinism": fine, "chunk_seam": nan_steps, "turn_seam": broken})
    results, gate_list, _ = oracles.measure(Bundle(), [suite_entry(lm), ParityEntry(lm)], Fake(lm, ["nan"]), None,
                                            lambda line: None)
    passed = {r["name"]: r["passed"] for r in results}
    assert passed == {"determinism": True, "chunk_seam": False, "turn_seam": False}
    assert "non-finite logits" in results[1]["detail"] and "could not run" in results[2]["detail"]
    assert [g["passed"] for g in gate_list] == [True, False, False, True]          # the last: the tokenizer


def test_the_memory_guard_stops_every_oracle(monkeypatch):
    def stop(run, bundle, entry, log):
        raise runner.GuardStop("memory pressure critical")

    monkeypatch.setattr(oracles, "NAMES", ("determinism",))
    monkeypatch.setattr(oracles, "ORACLES", {"determinism": stop})
    with pytest.raises(runner.GuardStop):
        oracles.measure(Bundle(), [None, None], Fake(LM()), None, lambda line: None)



@pytest.mark.parametrize("name", ["chunk_seam", "turn_seam"])
def test_a_program_route_prefilled_by_decode_steps_is_caught(name):
    """A runtime that prefills the 64- and 16-token routes by decode steps although the bundle has a prefill program
    would compare decode with decode."""
    lm = LM()
    with pytest.raises(runner.RunError, match="the 64 route prefilled"):
        oracles.ORACLES[name](Fake(lm, ["no-program"]), Bundle(), suite_entry(lm), lambda line: None)


def test_a_bundle_without_a_prefill_program_seams_by_decode_steps():
    """Without a prefill program at its bucket the Swift runtime prefills every route by decode steps and counts each
    token, as the "no-program" fake does: chunk_seam has no seam to test, and turn_seam's conversation at once is
    prefilled by decode steps, which the count must show."""
    lm = LM()
    decode_only = Bundle()
    decode_only.component = {"step_programs": {"decode_t8192": []}}
    found, rows = oracles.chunk_seam(Fake(lm, ["no-program"]), decode_only, suite_entry(lm), lambda line: None)
    assert found["passed"] and "not applicable" in found["detail"] and rows == []
    found, rows = oracles.turn_seam(Fake(lm, ["no-program"]), decode_only, suite_entry(lm), lambda line: None)
    assert found["passed"] and len(rows) == len(prompts.TURNS) and "by decode steps" in found["detail"], found
    with pytest.raises(runner.RunError, match="the 64 route prefilled 0 of"):
        oracles.turn_seam(Fake(lm), decode_only, suite_entry(lm), lambda line: None)


@pytest.mark.parametrize("name", ["chunk_seam", "turn_seam"])
def test_a_swift_library_that_keeps_no_count_cannot_prove_a_route(name):
    """A Swift library older than its prefill routes (the same C ABI) ignores the route it is asked for and writes no
    count, so every route would run the prefill program and a seam would be compared with itself."""
    lm = LM()
    with pytest.raises(runner.RunError, match="keeps no count"):
        oracles.ORACLES[name](Fake(lm, ["uncounted"]), Bundle(), suite_entry(lm), lambda line: None)


@pytest.mark.parametrize("name", ["chunk_seam", "turn_seam"])
def test_the_prototype_runs_the_seams_without_a_count(name):
    """The prototype counts nothing (its decode route has no prefill program at all), so no route is proven there."""
    lm = LM()
    prototype = Fake(lm, ["uncounted"])
    prototype.runtime = "prototype"
    found, _ = oracles.ORACLES[name](prototype, Bundle(), suite_entry(lm), lambda line: None)
    assert found["passed"], found


def test_every_mode_gates_the_bundles_tokenizer(monkeypatch):
    lm = LM()
    entry = suite_entry(lm)
    entry.meta["prompts"][3]["tokens"] = entry.meta["prompts"][3]["tokens"] + [9]
    monkeypatch.setattr(oracles, "NAMES", ("determinism",))
    native = Bundle()
    native.mode = "int8-pc"
    _, gate_list, _ = oracles.measure(native, [entry, ParityEntry(lm)], Fake(lm), None, lambda line: None)
    assert {g["name"]: (g["value"], g["passed"]) for g in gate_list} == {
        "oracles.determinism": (1, True), "oracles.tokenizer_mismatches": (1, False)}


def test_a_guard_stop_at_the_open_lets_go_of_the_bundle(monkeypatch):
    from soliton_runtime import binding

    closed = []

    class Handle:
        def close(self):
            closed.append(True)

    class Stopping:
        def check(self, where, force=False):
            raise runner.GuardStop("memory pressure critical")

    monkeypatch.setattr(binding, "open", lambda *a, **k: Handle())
    with pytest.raises(runner.GuardStop):
        runner.Runner(types.SimpleNamespace(path="b.soliton"), "swift", "cpu_only", Stopping())
    assert closed == [True]
