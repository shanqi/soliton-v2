"""The thresholds of soliton_harness.eval.gates, each pinned at its boundary: the value that just passes and the one
that just fails, as literals, through the code that applies it (the gate functions, and for the oracle thresholds the
oracles themselves over a stub runtime). A threshold that is loosened or tightened, in the source or in memory,
changes a result here."""
import math
import types

import pytest

from soliton_harness.eval import gates, oracles, parity, prompts, runner


def above(value):
    return math.nextafter(value, math.inf)


def below(value):
    return math.nextafter(value, -math.inf)


def summary(kl=0.0, top1=1.0, nonfinite=0):
    return {"kl": {"mean": kl}, "top1_exempt": top1, "nonfinite": nonfinite}


def passed(gate_list, name):
    (found,) = [g for g in gate_list if g["name"] == name]
    return found["passed"]


def test_the_thresholds_are_the_recorded_values():
    assert gates.KL_MEAN == {"same": 1e-3, "native": 0.05}
    assert (gates.TOP1, gates.BOUNDARY_COSINE, gates.BOUNDARY_PSNR_DB) == (0.99, 0.9995, 40.0)
    assert (gates.PINS_EXACT, gates.PINS_EARLIEST, gates.SENTINEL_ECHO, gates.KNOWN_ANSWERS, gates.SEAM_KL) == (
        0.9, 8, 0.9, 0.75, 1e-2)
    assert gates.SAME_WEIGHTS == {"exact", "fp16"}
    assert gates.NATIVE == {"lut4-g8", "lut4-g16", "lut4-g32", "int8-pc", "mixed"}


@pytest.mark.parametrize("mode, limit", [("exact", 1e-3), ("fp16", 1e-3), ("lut4-g32", 0.05), ("int8-pc", 0.05),
                                         ("mixed", 0.05)])
def test_mean_kl_at_its_limit(mode, limit):
    assert passed(gates.logits(mode, summary(kl=limit)), "logits.kl.mean")
    assert not passed(gates.logits(mode, summary(kl=above(limit))), "logits.kl.mean")
    (found,) = [g for g in gates.logits(mode, summary(kl=limit)) if g["name"] == "logits.kl.mean"]
    assert (found["op"], found["threshold"]) == ("<=", limit)


@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_top1_at_its_limit(mode):
    assert passed(gates.logits(mode, summary(top1=0.99)), "logits.top1")
    assert not passed(gates.logits(mode, summary(top1=below(0.99))), "logits.top1")


@pytest.mark.parametrize("mode", ["exact", "fp16", "lut4-g8", "lut4-g16", "lut4-g32", "int8-pc", "mixed"])
def test_one_non_finite_position_fails_every_mode(mode):
    assert passed(gates.logits(mode, summary(nonfinite=0)), "logits.nonfinite")
    assert not passed(gates.logits(mode, summary(nonfinite=1)), "logits.nonfinite")
    assert passed(gates.boundaries(mode, [boundary()]), "boundaries.nonfinite")
    assert not passed(gates.boundaries(mode, [boundary(), boundary(finite=False)]), "boundaries.nonfinite")


def boundary(cosine=1.0, psnr_db=100.0, finite=True):
    return {"finite": finite, "cosine": cosine, "psnr_db": psnr_db}


@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_boundary_cosine_and_psnr_at_their_limits(mode):
    """The worst boundary decides: one at the limit passes, one a hair under it fails, whatever the others are."""
    at = gates.boundaries(mode, [boundary(), boundary(cosine=0.9995, psnr_db=40.0)])
    assert passed(at, "boundaries.cosine.min") and passed(at, "boundaries.psnr_db.min")
    under = gates.boundaries(mode, [boundary(), boundary(cosine=below(0.9995))])
    assert not passed(under, "boundaries.cosine.min") and passed(under, "boundaries.psnr_db.min")
    quiet = gates.boundaries(mode, [boundary(psnr_db=below(40.0)), boundary()])
    assert passed(quiet, "boundaries.cosine.min") and not passed(quiet, "boundaries.psnr_db.min")


def seam_row(kl):
    return {"kl": kl, "finite": True, "agree": True, "near_tie": False, "margin": 1.0, "first_divergence": None}


def test_seam_kl_at_its_limit():
    """Both seam oracles judge by seam_verdict: every route within 1e-2 of its base route."""
    assert oracles.seam_verdict("chunk_seam", [seam_row(1e-4), seam_row(1e-2)], "two routes")["passed"]
    assert not oracles.seam_verdict("chunk_seam", [seam_row(1e-4), seam_row(above(1e-2))], "two routes")["passed"]
    assert not oracles.seam_verdict("turn_seam", [seam_row(above(1e-2))], "one route")["passed"]


def top1_rows(positions, misses):
    row = {"finite": True, "top1": 4, "top1_ref": 4, "near_tie": False, "kl": 0.0, "delta_p": 0.0, "top5": 1.0}
    return [{**row, "top1": 5} if k < misses else dict(row) for k in range(positions)]


def test_the_top1_oracle_at_its_limit(monkeypatch):
    """teacher_forced_top1 passes at 99% agreement (990 of 1,000 positions) and fails at 989."""
    for misses, verdict in ((10, True), (11, False)):
        monkeypatch.setattr(parity, "logit_rows", lambda entry, run, log, label=None, m=misses: top1_rows(1000, m))
        found, _ = oracles.teacher_forced_top1(None, None, None, lambda line: None)
        assert found["passed"] is verdict, (misses, found)


# The oracles that generate: a stub runtime whose `generate` answers from a script, and a character tokenizer.


class Chars:
    chat_template = "messages"

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
        return self.encode("".join(f"<{m['role']}>{m['content']}</>" for m in messages) + "<assistant>")


class Bundle:
    mode, capacity = "exact", 8192

    def tokenizer(self):
        return Chars()

    def stop_ids(self):
        return {0}


RUN = types.SimpleNamespace(session=lambda: types.SimpleNamespace(close=lambda: None))
SUITE = prompts.PROMPT_SETS[oracles.SUITE]


def suite_entry():
    """A reference whose continuation of every suite prompt is 100, 101, ... (pins), and whose prompts render as the
    stub tokenizer renders them."""
    texts = [{"tokens": prompts.render(Chars(), item), "continuation": list(range(100, 100 + oracles.PIN_TOKENS)),
              "continuation_margins": [1.0] * oracles.PIN_TOKENS} for item in SUITE]
    return types.SimpleNamespace(meta={"prompts": texts})


def scripted(monkeypatch, answer):
    """Make runner.generate return `answer(call number, prompt ids, count)`, the calls counted from 0."""
    calls = {"n": 0}

    def generate(session, prompt, count, stop=(), keep_logits=False):
        calls["n"] += 1
        return answer(calls["n"] - 1, prompt, count), None

    monkeypatch.setattr(runner, "generate", generate)


def pins_diverging(monkeypatch, at):
    """The greedy pins oracle when pin k's tokens part from the reference at token at[k] (pins not in `at` agree)."""
    def answer(call, prompt, count):
        tokens = list(range(100, 100 + count))
        if call in at:
            tokens[at[call]] = 7
        return tokens

    scripted(monkeypatch, answer)
    return oracles.greedy_pins(RUN, Bundle(), suite_entry(), lambda line: None)[0]


def test_the_pins_at_their_limits(monkeypatch):
    """13 pins: 12 identical (92%) pass the 90% share and 11 (85%) do not; a pin that parts at token 8 passes and one
    that parts at token 7 fails."""
    assert sum(item["role"] == "pin" for item in SUITE) == 13 and oracles.PIN_TOKENS == 32
    assert pins_diverging(monkeypatch, {})["passed"]
    assert pins_diverging(monkeypatch, {3: 31})["passed"]
    assert not pins_diverging(monkeypatch, {3: 31, 9: 31})["passed"]         # 11 of 13 identical
    at_eight = pins_diverging(monkeypatch, {5: 8})
    assert at_eight["passed"] and at_eight["first_divergence"] == 8
    at_seven = pins_diverging(monkeypatch, {5: 7})
    assert not at_seven["passed"] and at_seven["first_divergence"] == 7


def test_the_sentinel_echo_at_its_limit(monkeypatch):
    """10 fresh sentinels: 9 repeated pass (90%), 8 do not."""
    assert oracles.SENTINELS == 10
    for missed, verdict in ((0, True), (1, True), (2, False)):
        def answer(call, prompt, count, missed=missed):
            sentinel = Chars().decode(prompt).split(": ", 1)[1].split("<", 1)[0]
            return Chars().encode("no" if call < missed else sentinel) + [0]

        scripted(monkeypatch, answer)
        found, rows = oracles.sentinel_echo(RUN, Bundle(), None, lambda line: None)
        assert sum(r["echoed"] for r in rows) == 10 - missed and found["passed"] is verdict, (missed, found)


def test_the_known_answers_at_their_limit(monkeypatch):
    """12 known answers: 9 given pass (75%), 8 do not."""
    known = [item for item in SUITE if item["role"] == "known"]
    assert len(known) == 12
    for wrong, verdict in ((0, True), (3, True), (4, False)):
        def answer(call, prompt, count, wrong=wrong):
            return Chars().encode("I am not sure" if call < wrong else f"It is {known[call]['answers'][0]}.") + [0]

        scripted(monkeypatch, answer)
        found, rows = oracles.known_answers(RUN, Bundle(), suite_entry(), lambda line: None)
        assert sum(r["correct"] for r in rows) == 12 - wrong and found["passed"] is verdict, (wrong, found)


def test_loosening_a_threshold_in_memory_changes_these_results(monkeypatch):
    """The check that this file does pin: with each threshold loosened in memory, the value that just failed passes."""
    monkeypatch.setattr(gates, "KL_MEAN", {"same": 2e-3, "native": 0.1})
    monkeypatch.setattr(gates, "TOP1", 0.98)
    monkeypatch.setattr(gates, "BOUNDARY_COSINE", 0.999)
    monkeypatch.setattr(gates, "BOUNDARY_PSNR_DB", 39.0)
    monkeypatch.setattr(gates, "SEAM_KL", 2e-2)
    monkeypatch.setattr(gates, "PINS_EXACT", 0.8)
    monkeypatch.setattr(gates, "PINS_EARLIEST", 7)
    assert passed(gates.logits("exact", summary(kl=above(1e-3))), "logits.kl.mean")
    assert passed(gates.logits("lut4-g32", summary(kl=above(0.05))), "logits.kl.mean")
    assert passed(gates.logits("exact", summary(top1=below(0.99))), "logits.top1")
    loose = gates.boundaries("exact", [boundary(cosine=below(0.9995), psnr_db=below(40.0))])
    assert passed(loose, "boundaries.cosine.min") and passed(loose, "boundaries.psnr_db.min")
    assert oracles.seam_verdict("chunk_seam", [seam_row(above(1e-2))], "one route")["passed"]
    assert pins_diverging(monkeypatch, {3: 31, 9: 31})["passed"] and pins_diverging(monkeypatch, {5: 7})["passed"]
