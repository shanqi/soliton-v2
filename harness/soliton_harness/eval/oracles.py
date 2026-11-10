"""`soliton eval oracles`: the generation oracles of kb/evaluation/generation-oracles.md on a bundle, comparing token
ids, not strings, each run in fresh sessions of the runtime.

- greedy_pins: the suite's pins (prompts.py, oracles-v1), PIN_TOKENS greedy tokens each against the reference's:
  at least gates.PINS_EXACT of them identical, every other one diverging at token gates.PINS_EARLIEST or later; and the
  bundle's own tokenizer and chat template render every suite prompt as the reference's did.
- teacher_forced_top1: the parity set's teacher-forced positions (2,048 by default): top-1 agreement of at least
  gates.TOP1, near-tie disagreements exempt.
- determinism: one prompt twice, each in a new session, greedy and with a seeded draw: identical tokens.
- fresh_context: a prompt after FRESH_CONTEXT tokens of unrelated text (fewer if the KV bucket is smaller) and a
  reset, and in a session made after that one, gives the tokens it gives in a new session.
- chunk_seam: a prompt prefilled in one call (64-row chunks, the last right-padded), in calls of 16 tokens (each a
  right-padded chunk from a non-zero state) and by decode steps (the Swift runtime's count of tokens prefilled by
  decode steps checked on every route; a library that keeps no count cannot prove a route, and the oracle fails):
  the next-token distribution within gates.SEAM_KL (the fp16 budget) of the decode route's; top-1 agreement
  reported. A bundle without a prefill program at its session's bucket has no seam to test: the oracle says so and
  passes.
- turn_seam: a second user turn prefilled after decoding the first, against the whole conversation prefilled at once
  (by decode steps where the bundle has no prefill program at its bucket, as the runtime then prefills every route,
  the count checked as for chunk_seam): within gates.SEAM_KL; top-1 agreement reported.
- sentinel_echo: SENTINELS strings drawn afresh by each run, each asked to be repeated: at least gates.SENTINEL_ECHO
  of them repeated exactly.
- known_answers: simple facts and arithmetic: at least gates.KNOWN_ANSWERS answered (the reference's own answers are
  reported beside them).

Beside the oracles, every fidelity mode gates the bundle's own tokenizer and chat template: each suite prompt must
render as the reference rendered it (`oracles.tokenizer_mismatches` = 0).

With `--speculative STREAMS --tie-margin M`, a ninth oracle follows the eight: speculative_exactness (speculative.py,
plan step 2.6), recorded speculative token streams judged against the bundle's own plain decode, a first divergence
under the bundle's tie margin passing as a tie, logged, and one at or above it judged again on appeal by the exact
model, the evaluation's reference checkpoint in MLX at float32 (ADR-051). It is gated in every fidelity mode, since it
compares the bundle with itself. Its file is checked against the bundle before anything runs (check_inputs), so a file
that does not hold what it claims stops the evaluation, which then cannot run.

`first_divergence` is the earliest token index at which two token streams part (pins, determinism, fresh context,
speculative exactness; for the seams the greedy tokens after the seam, reported, not gated), or for teacher-forced
top-1 the index of the first counted disagreement among the evaluated positions.

An oracle fails whenever the bundle gave logits with a NaN or Inf while it ran, and an oracle that cannot run (a
prompt the KV bucket cannot hold, a chat template it cannot use) fails alone, the others still reported; only the
memory guard stops them all. More oracles join through ORACLES and NAMES (or, taking inputs of their own, as
speculative exactness does), each with its name in the eval report's schema.
"""
import re
import secrets
import sys
import traceback

import numpy as np

from . import documents, gates, metrics, parity, prompts, refs, runner, speculative

SUITE = "oracles-v1"
PIN_TOKENS = 32
KNOWN_TOKENS = 24
SENTINELS = 10
AFTER_SEAM = 16
TURN_TOKENS = 24
FRESH_CONTEXT = 1000
SEAMS = ((0, 150), (3, 231), (5, 97))   # (parity-v1 document, prompt length): 2 chunks + 22, 3 + 39, 1 + 33
SEAM_CALL = 16
DETERMINISM, FRESH = "chat-sky", "chat-colors"
DRAW = (1.0, 0.95, 20, 1234)            # the determinism oracle's seeded draw: temperature, top_p, top_k, seed
NAMES = ("greedy_pins", "teacher_forced_top1", "determinism", "fresh_context", "chunk_seam", "turn_seam",
         "sentinel_echo", "known_answers")


def reference_jobs(bundle, positions=None, boundary_positions=parity.BOUNDARY_POSITIONS):
    """The oracle suite's reference and the parity set's, the entry `soliton eval parity` reads with the same
    options (boundaries only where the bundle's segments can be placed)."""
    boundary = boundary_positions if refs.boundary_layers(bundle.component) else 0
    return [(refs.prompt_dataset(SUITE), refs.oracle_protocol()),
            parity.reference_job(bundle, parity.DATASET, positions, boundary)]


def result(name, passed, first, detail):
    return {"name": name, "passed": bool(passed), "first_divergence": first, "detail": detail}


def suite_index(item_id):
    return next(i for i, item in enumerate(prompts.PROMPT_SETS[SUITE]) if item["id"] == item_id)


def until_stop(tokens, stop):
    return next((tokens[:i] for i, t in enumerate(tokens) if t in stop), tokens)


def answered(text, answers):
    return any(re.search(rf"(?<![0-9A-Za-z]){re.escape(a)}(?![0-9A-Za-z])", text, re.IGNORECASE) for a in answers)


def finite(*runs):
    """Whether every logits row of the runs (lists of rows) is free of NaN and Inf."""
    return all(np.isfinite(row).all() for rows in runs for row in rows)


def largest_difference(a, b):
    """The largest logit difference between two runs' common steps; None when either has a NaN or Inf."""
    n = min(len(a), len(b))
    if not finite(a[:n], b[:n]):
        return None
    return float(np.abs(np.stack(a[:n]) - np.stack(b[:n])).max()) if n else 0.0


def difference(value):
    return "non-finite logits" if value is None else f"largest logit difference {value:.3g}"


def tokenizer_mismatches(bundle, entry):
    """The suite's prompts that the bundle's own tokenizer and chat template render otherwise than the reference's."""
    tokenizer = bundle.tokenizer()
    return [item["id"] for item, text in zip(prompts.PROMPT_SETS[SUITE], entry.meta["prompts"], strict=True)
            if prompts.render(tokenizer, item) != text["tokens"]]


def greedy_pins(run, bundle, entry, log):
    rows, mismatched = [], tokenizer_mismatches(bundle, entry)
    for i, item in enumerate(prompts.PROMPT_SETS[SUITE]):
        if item["role"] != "pin":
            continue
        text = entry.meta["prompts"][i]
        reference = text["continuation"][:PIN_TOKENS]
        session = run.session()
        try:
            ours, _ = runner.generate(session, text["tokens"], PIN_TOKENS)
        finally:
            session.close()
        first = metrics.divergence(ours, reference)
        rows.append({"id": item["id"], "first_divergence": first, "tokens": ours, "reference": reference,
                     "reference_margin": text["continuation_margins"][first] if first is not None else None})
    identical = sum(r["first_divergence"] is None for r in rows)
    diverged = [r for r in rows if r["first_divergence"] is not None]
    earliest = min((r["first_divergence"] for r in diverged), default=None)
    passed = (not mismatched and identical / len(rows) >= gates.PINS_EXACT
              and (earliest is None or earliest >= gates.PINS_EARLIEST))
    detail = f"{identical} of {len(rows)} pins identical over {PIN_TOKENS} tokens" + "".join(
        f"; {r['id']} diverges at token {r['first_divergence']} (reference margin {r['reference_margin']:.3g})"
        for r in diverged)
    if mismatched:
        detail = (f"the bundle's tokenizer renders {len(mismatched)} suite prompts otherwise than the reference's "
                  f"({', '.join(mismatched[:4])}); " + detail)
    return result("greedy_pins", passed, earliest, detail), {"pins": rows, "tokenizer_mismatches": mismatched}


def teacher_forced_top1(run, bundle, entry, log):
    rows = parity.logit_rows(entry, run, log, label="top-1")
    s = metrics.summary(rows)
    counted = [k for k, r in enumerate(rows) if r["top1"] != r["top1_ref"] and not r["near_tie"]]
    agree = sum(r["top1"] == r["top1_ref"] for r in rows)
    detail = (f"{agree} of {len(rows)} positions agree ({s['top1']:.4f}); {s['near_ties']} near-tie disagreements "
              f"exempt, {len(counted)} counted ({s['top1_exempt']:.4f})")
    return result("teacher_forced_top1", s["top1_exempt"] >= gates.TOP1, counted[0] if counted else None,
                  detail), {"summary": s, "positions": rows}


def determinism(run, bundle, entry, log):
    tokens = entry.meta["prompts"][suite_index(DETERMINISM)]["tokens"]
    rows = {}
    for label, sampling in (("greedy", None), ("seeded draw", DRAW)):
        runs = []
        for _ in range(2):
            session = run.session(sampling=sampling)
            try:
                runs.append(runner.generate(session, tokens, PIN_TOKENS, keep_logits=True))
            finally:
                session.close()
        rows[label] = {"tokens": [r[0] for r in runs], "first_divergence": metrics.divergence(runs[0][0], runs[1][0]),
                       "largest_logit_difference": largest_difference(runs[0][1], runs[1][1])}
    firsts = [r["first_divergence"] for r in rows.values() if r["first_divergence"] is not None]
    clean = all(r["largest_logit_difference"] is not None for r in rows.values())
    detail = "; ".join(f"{label}: " + ("identical" if r["first_divergence"] is None else
                                       f"diverges at token {r['first_divergence']}")
                       + f", {difference(r['largest_logit_difference'])}" for label, r in rows.items())
    return result("determinism", clean and not firsts, min(firsts, default=None), detail), rows


def fresh_context(run, bundle, entry, log):
    prompt = entry.meta["prompts"][suite_index(FRESH)]["tokens"]
    try:
        room = min(FRESH_CONTEXT, (bundle.capacity or FRESH_CONTEXT + AFTER_SEAM) - AFTER_SEAM)
        context = prompts.render(bundle.tokenizer(), documents.texts("long-v1")[0])[:room]
    except documents.DatasetError as exc:
        raise refs.RefsError(str(exc)) from None
    cold = run.session()
    try:
        base = runner.generate(cold, prompt, PIN_TOKENS, keep_logits=True)
    finally:
        cold.close()
    warm = run.session()
    try:
        runner.generate(warm, context, AFTER_SEAM)
        warm.reset()
        after_reset = runner.generate(warm, prompt, PIN_TOKENS, keep_logits=True)
    finally:
        warm.close()
    later = run.session()
    try:
        new_session = runner.generate(later, prompt, PIN_TOKENS, keep_logits=True)
    finally:
        later.close()
    rows = {label: {"first_divergence": metrics.divergence(base[0], got[0]),
                    "largest_logit_difference": largest_difference(base[1], got[1])}
            for label, got in (("after a reset", after_reset), ("in a later session", new_session))}
    firsts = [r["first_divergence"] for r in rows.values() if r["first_divergence"] is not None]
    clean = finite(base[1]) and all(r["largest_logit_difference"] is not None for r in rows.values())
    detail = f"{len(context)} tokens of other text, then: " + "; ".join(
        f"{label}: " + ("identical" if r["first_divergence"] is None else f"diverges at token {r['first_divergence']}")
        + f", {difference(r['largest_logit_difference'])}" for label, r in rows.items())
    return result("fresh_context", clean and not firsts, min(firsts, default=None), detail), rows


def prefill_program(bundle):
    """Whether the bundle has a prefill program at its session's bucket; without one the runtime prefills every route
    by decode steps."""
    return f"prefill_t{bundle.capacity}" in bundle.component.get("step_programs", {})


def seam_route(run, prompt, route, *, program):
    """The prompt's next-token logits and the greedy tokens after it, prefilled by `route`: "64" (one call), "16"
    (calls of SEAM_CALL tokens) or "decode" (decode steps). The Swift runtime's count of the tokens it prefilled by
    decode steps proves the route: all of them on the decode route or where the bundle has no prefill `program`, none
    otherwise. A Swift library that keeps no count (one older than its prefill routes) cannot prove it."""
    session = run.session(prefill="decode" if route == "decode" else "program")
    try:
        body = prompt[:-1]
        if route == "16":
            for start in range(0, len(body), SEAM_CALL):
                session.prefill(body[start:start + SEAM_CALL])
        else:
            session.prefill(body)
        by_decode = session.prefilled_by_decode()
        want = len(body) if route == "decode" or not program else 0
        if by_decode is None and run.runtime == "swift":
            raise runner.RunError(f"the Swift runtime keeps no count of tokens prefilled by decode steps, so the "
                                  f"{route} route cannot be proven: its library is older than its prefill routes")
        if by_decode is not None and by_decode != want:
            raise runner.RunError(f"the {route} route prefilled {by_decode} of {len(body)} tokens by decode steps, "
                                  f"not {want}")
        logits, token = session.decode(prompt[-1])
        after = [token]
        for _ in range(AFTER_SEAM - 1):
            _, token = session.decode(token)
            after.append(token)
    finally:
        session.close()
    return logits, after


def compare_routes(base, other):
    """`other`'s route against `base`'s: KL, top-1 (near-ties exempt) and the first divergence after the seam; a
    route with a NaN or Inf is not `finite` and has no KL."""
    m = metrics.routes(base[0], other[0])
    near = m["finite"] and not m["agree"] and m["margin"] < metrics.NEAR_TIE
    return {"kl": m["kl"], "finite": m["finite"], "agree": m["agree"], "near_tie": near, "margin": m["margin"],
            "first_divergence": metrics.divergence(base[1], other[1])}


def seam_verdict(name, rows, what):
    """A seam oracle passes when every route's next-token distribution is finite and within the fp16 budget of its
    base route's; top-1 agreement and the greedy tokens after the seam are reported."""
    kls = [r["kl"] for r in rows if r["finite"]]
    failed = [r for r in rows if not (r["finite"] and r["kl"] <= gates.SEAM_KL)]
    firsts = [r["first_divergence"] for r in rows if r["first_divergence"] is not None]
    broken = len(rows) - len(kls)
    detail = (f"{what}: largest KL {max(kls, default=0.0):.3g} (budget {gates.SEAM_KL:g})"
              + (f", {broken} routes with non-finite logits" if broken else "") + "; top-1 "
              f"{sum(r['agree'] for r in rows)} of {len(rows)} agree, {sum(r['near_tie'] for r in rows)} near-ties; "
              + (f"greedy tokens after the seam part first at token {min(firsts)}" if firsts else
                 f"greedy tokens after the seam identical over {AFTER_SEAM}"))
    return result(name, not failed, min(firsts, default=None), detail)


def chunk_seam(run, bundle, entry, log):
    if not prefill_program(bundle):
        return result("chunk_seam", True, None, f"not applicable: the bundle has no prefill program at its bucket "
                                                f"{bundle.capacity}, so prompts prefill by decode steps"), []
    try:
        texts = documents.texts(parity.DATASET)
    except documents.DatasetError as exc:
        raise refs.RefsError(str(exc)) from None
    tokenizer, rows, lengths = bundle.tokenizer(), [], []
    room = (bundle.capacity or 1 << 30) - AFTER_SEAM          # a smaller KV bucket takes shorter prompts
    for doc, length in SEAMS:
        prompt = prompts.render(tokenizer, texts[doc])[:min(length, room)]
        lengths.append(len(prompt))
        got = {route: seam_route(run, prompt, route, program=True) for route in ("decode", "64", "16")}
        for route in ("64", "16"):
            rows.append({"document": doc, "length": len(prompt), "route": route,
                         **compare_routes(got["decode"], got[route])})
    what = (f"{len(SEAMS)} prompts of {', '.join(str(n) for n in lengths)} tokens, prefilled in one call (64-row "
            f"chunks) and in calls of {SEAM_CALL}, against decode steps")
    return seam_verdict("chunk_seam", rows, what), rows


def turn_seam(run, bundle, entry, log):
    tokenizer, stop, rows, program = bundle.tokenizer(), bundle.stop_ids(), [], prefill_program(bundle)
    for first, second in prompts.TURNS:
        opening = prompts.render(tokenizer, {"mode": "chat", "messages": [{"role": "user", "content": first}]})
        try:
            suffix = prompts.turn_suffix(tokenizer, first, second)
        except ValueError as exc:
            raise runner.RunError(f"the turn seam: {exc}") from None
        session = run.session()
        try:
            answer, _ = runner.generate(session, opening, TURN_TOKENS, stop=stop)
            stopped = bool(answer) and answer[-1] in stop
            body = answer[:-1] if stopped else answer
            rest = suffix if stopped else answer[-1:] + suffix   # the decode steps fed all but the last token
            session.prefill(rest[:-1])
            logits, token = session.decode(rest[-1])
            after = [token]
            for _ in range(AFTER_SEAM - 1):
                _, token = session.decode(token)
                after.append(token)
            turns = (logits, after)
        finally:
            session.close()
        whole = opening + body + suffix
        at_once = seam_route(run, whole, "64", program=program)
        rows.append({"first_turn": first, "answer_tokens": len(body), "conversation_tokens": len(whole),
                     **compare_routes(at_once, turns)})
    what = (f"{len(rows)} conversations, the second turn prefilled after decoding the first against the conversation "
            "prefilled at once" + ("" if program else f" (by decode steps: the bundle has no prefill program at its "
                                                      f"bucket {bundle.capacity})"))
    return seam_verdict("turn_seam", rows, what), rows


def sentinel_echo(run, bundle, entry, log, draw=None):
    draw = draw or secrets.SystemRandom()
    tokenizer, stop, spec, rows = bundle.tokenizer(), bundle.stop_ids(), prompts.SENTINEL, []
    for _ in range(SENTINELS):
        sentinel = "-".join("".join(draw.choice(spec["alphabet"]) for _ in range(spec["group_length"]))
                            for _ in range(spec["groups"]))
        ids = prompts.render(tokenizer, {"mode": spec["mode"], "messages": [
            {"role": "user", "content": spec["text"].format(sentinel=sentinel)}]})
        session = run.session()
        try:
            out, _ = runner.generate(session, ids, len(tokenizer.encode(sentinel)) + AFTER_SEAM, stop=stop)
        finally:
            session.close()
        answer = tokenizer.decode(until_stop(out, stop))
        rows.append({"sentinel": sentinel, "echoed": sentinel in answer, "answer": answer})
    echoed = sum(r["echoed"] for r in rows)
    missed = [r for r in rows if not r["echoed"]]
    detail = f"{echoed} of {len(rows)} fresh sentinels repeated exactly" + "".join(
        f"; {r['sentinel']!r} answered {r['answer'][:60]!r}" for r in missed[:3])
    return result("sentinel_echo", echoed / len(rows) >= gates.SENTINEL_ECHO, None, detail), rows


def known_answers(run, bundle, entry, log):
    tokenizer, stop, rows = bundle.tokenizer(), bundle.stop_ids(), []
    for i, item in enumerate(prompts.PROMPT_SETS[SUITE]):
        if item["role"] != "known":
            continue
        text = entry.meta["prompts"][i]
        session = run.session()
        try:
            out, _ = runner.generate(session, text["tokens"], KNOWN_TOKENS, stop=stop)
        finally:
            session.close()
        answer = tokenizer.decode(until_stop(out, stop))
        reference = tokenizer.decode(until_stop(text["continuation"], stop))
        rows.append({"id": item["id"], "answer": answer, "correct": answered(answer, item["answers"]),
                     "reference_answer": reference, "reference_correct": answered(reference, item["answers"])})
    correct = sum(r["correct"] for r in rows)
    wrong = [r for r in rows if not r["correct"]]
    detail = (f"{correct} of {len(rows)} answered; the reference answers {sum(r['reference_correct'] for r in rows)}"
              + "".join(f"; {r['id']}: {r['answer'][:40]!r}" for r in wrong[:3]))
    return result("known_answers", correct / len(rows) >= gates.KNOWN_ANSWERS, None, detail), rows


ORACLES = {"greedy_pins": greedy_pins, "teacher_forced_top1": teacher_forced_top1, "determinism": determinism,
           "fresh_context": fresh_context, "chunk_seam": chunk_seam, "turn_seam": turn_seam,
           "sentinel_echo": sentinel_echo, "known_answers": known_answers}


def check_inputs(bundle, options):
    """Before the references and the run: the speculative oracle's streams (`--speculative`, with `--tie-margin`),
    checked against the bundle and against what the invocation asks them to hold (`--stream-prompts`,
    `--stream-tokens`, `--stream-stop-at-eos`), and kept on `options` as `speculative_streams`; raises
    runner.RunError."""
    path, margin = getattr(options, "speculative", None), getattr(options, "tie_margin", None)
    asked = {k: getattr(options, k, None) for k in speculative.ASKED}
    if path is None:
        given = [f"--{k.replace('_', '-')}" for k, v in [("tie_margin", margin), *asked.items()] if v is not None]
        if given:
            raise runner.RunError(f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} the speculative oracle's: "
                                  "give the streams with --speculative")
        options.speculative_streams = None
        return
    asked = {k: speculative.ASKED[k] if v is None else v for k, v in asked.items()}
    options.speculative_streams = speculative.prepare(
        bundle, path, options.units, margin, prompts=asked["stream_prompts"], tokens=asked["stream_tokens"],
        stop=asked["stream_stop_at_eos"])


def measure(bundle, entries, run, options, log=print):
    """Every oracle in turn, the speculative one last when its streams were given (check_inputs): the oracles section,
    a gate per oracle that counts in the bundle's fidelity mode, and every oracle's samples. An oracle that cannot run,
    or during which the bundle gave non-finite logits, fails; the memory guard's stop ends them all."""
    suite, parity_entry = entries
    streams = getattr(options, "speculative_streams", None)
    table = dict(ORACLES)
    if streams is not None:
        def exact_model():          # the appeal's (ADR-051): the reference the evaluation's entries came from
            return speculative.ExactModel(*refs.bundle_source(bundle.manifest, getattr(options, "reference", None),
                                                               getattr(options, "revision", None)))

        table[speculative.NAME] = lambda run, bundle, entry, log: speculative.oracle(
            run, bundle, streams, options.tie_margin, log, exact_model=exact_model)
    results, samples = [], {}
    for name in NAMES + ((speculative.NAME,) if streams is not None else ()):
        before = getattr(run, "nonfinite", 0)
        try:
            found, samples[name] = table[name](run, bundle, parity_entry if name == "teacher_forced_top1" else suite,
                                               log)
        except runner.GuardStop:
            raise
        except Exception as exc:  # an oracle that cannot run fails, alone; its traceback goes to stderr
            traceback.print_exc(file=sys.stderr)
            found, samples[name] = result(name, False, None, f"could not run: {exc!r}"), None
        if getattr(run, "nonfinite", 0) > before:
            found = {**found, "passed": False,
                     "detail": found["detail"] + f"; {run.nonfinite - before} decode steps gave non-finite logits"}
        if not gates.oracle_gated(bundle.mode, name):
            found["detail"] += f" (reported, not gated: fidelity mode {bundle.mode} is not the reference's weights)"
        results.append(found)
        log(f"  {name}: {'pass' if found['passed'] else 'FAIL'}: {found['detail']}")
    gate_list = [gates.gate(f"oracles.{r['name']}", "==", 1, int(r["passed"])) for r in results
                 if gates.oracle_gated(bundle.mode, r["name"])]
    try:                                 # in every mode: the bundle's tokenizer renders the suite as the reference's
        mismatched = len(tokenizer_mismatches(bundle, suite))
    except Exception as exc:  # a tokenizer that cannot load or render: the gate has no value, so it fails
        log(f"  the bundle's tokenizer could not render the suite: {exc!r}")
        mismatched = None
    gate_list.append(gates.gate("oracles.tokenizer_mismatches", "==", 0, mismatched))
    return results, gate_list, samples
