"""The speculative exactness oracle (ADR-042, plan step 2.6): recorded speculative token streams judged against the
bundle's own plain decode, in `soliton eval oracles <bundle> --speculative STREAMS --tie-margin M`.

Greedy speculative output must equal plain greedy output of the same bundle token for token, except that a first
divergence within the bundle's tie margin passes, logged (ADR-042). Whatever ran the speculative driver (an experiment
driver, later the runtime) records its streams as a soliton-token-streams v1 file: the bundle, the compute units, the
tokens each generation was asked for (at most MAX_TOKENS), whether generation stopped at end of text, and per prompt its
token ids and the generated ids. Plain decode is run here, through the runtime (runner.py), greedy, on each stream's own
prompt ids and the file's units, so that the stream the speculative one is judged against comes from this protected
code and never from a recorder.

The invocation, not the file, says what is judged: the streams must hold the prompts `--stream-prompts` names (the
pinned set's main split, by default, or prompts given as ids), each generation asked for `--stream-tokens` tokens (by
default MAX_TOKENS), stopping at end of text only with `--stream-stop-at-eos`; a file that holds anything else is
refused, so that a gate passed on a file of one short stream cannot stand for the pinned set. The file's format is
checked here, rule by rule (check_format), as well as by its schema: the schema reaches this process through modules
outside the trust lock (and $SOLITON_SCHEMAS), so no rule that decides the verdict rests on it alone. For each stream:

- plain decode runs from the prompt step by step, for the tokens asked for or, when the streams stop at end of text,
  until one of the bundle's end-of-text ids (its manifest's `eos_token_ids` and its tokenizer's, runner.Bundle.stop_ids,
  the ids `soliton run` stops at); every draw must be its logits' argmax (plain decode that is not greedy, or that gives
  a NaN or Inf, cannot judge anything, and the oracle fails);
- the first divergence is the first token index at which the two streams part. Its margin is plain decoding's top-two
  margin there (its top-1 logit minus its runner-up's), and its gap is plain decoding's top-1 logit minus its logit for
  the token the stream emitted: the top-two margin when the stream emitted plain decoding's runner-up, more otherwise;
- a stream without a divergence passes; one whose first divergence has a gap under the tie margin passes as a tie, and
  one whose gap is at or above it fails, both logged with the position, the two tokens, the margin and the gap; the
  tokens after a first divergence are not compared, since the two streams then continue different texts;
- a first divergence at or above the margin is judged again on appeal (ADR-051): plain decode is itself an fp16
  program that drifts from the exact model along a run (EXP-0062), so its gap holds its own error as well as the
  stream's. The exact model is the reference checkpoint in MLX at float32 activations, TF32 off (exact.py), run over
  the prompt and the stream's tokens before the divergence, in a process of its own, after the oracle has released
  the bundle (the two may not fit in memory together). The stream passes as a tie on appeal when the exact model ranks
  its token within the same margin of its first choice, and fails otherwise; both gaps are logged, and the result's
  `inputs` names the checkpoint that judged the appeals;
- a stream that ends where plain decode goes on, or goes on past plain decoding's end of text, the tokens equal until
  there, fails.

The tie margin is a gate threshold (ADR-023): the M2 contract's rule, the maintainer's, derives each bundle's margin
from its verify-against-decode logit differences on content-v1's held-out split, and the oracle takes it as an input
and never chooses it. Margins and gaps are in the bundle's logit units, as the runtime returns its logits.

The pinned set is content-v1: content_prompts sits outside the trust lock, so the set's file (by SHA-256), the ids of
its main split in order (every prompt outside the held-out split) and the rendering of a prompt into ids are pinned and
repeated here, and each stream's prompt ids must be the bundle tokenizer's rendering of its prompt. Given prompts (an
experiment's, a tiny bundle's) are judged as given, and the detail says so. A file that does not hold what it claims
or what the invocation asks for (another bundle, other units, a token outside the vocabulary, more tokens than asked
for, a prompt and generation the KV capacity cannot hold, the pinned set incomplete, reordered or rendered otherwise) is
refused before anything runs: the evaluation cannot run.
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import re

import numpy as np

from .. import checkpoints, schemas
from . import exact, runner

NAME = "speculative_exactness"
FORMAT = "soliton-token-streams"
MAX_TOKENS = 1024
SHOWN = 3                       # ties and failures named in the oracle's detail; the samples keep every stream
GIVEN = "given"                 # --stream-prompts for prompts given as ids, judged as given
APPEAL = "tie_on_appeal"        # a first divergence at or above the margin that the exact model ranks within it
UNITS = ("cpu_and_ne", "cpu_only")
KEYS = frozenset({"format", "format_version", "bundle_hash", "driver", "sampling", "units", "generate_tokens",
                  "stop_at_eos", "prompt_set", "recorder", "streams"})
OPTIONAL_KEYS = frozenset({"drafter"})
STREAM_KEYS = frozenset({"prompt_id", "prompt_tokens", "tokens"})
SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
REVISION = re.compile(r"soliton-prompts/[a-z0-9][a-z0-9.-]*@sha256:[0-9a-f]{16}")
PROMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# content-v1 (plan step 2.5, EXP-0051) as this oracle judges it: the definition file's SHA-256, its revision as
# content_prompts names it, and the ids of its main split in the file's order.
SET_FILE = pathlib.Path(__file__).resolve().parents[1] / "prompt_data" / "content-v1.json"
PINNED = {
    "revision": "soliton-prompts/content-v1@sha256:f61a5db897b8857a",
    "sha256": "sha256:e7f3cefba05adf21fc30eee086966ff5a4e10aff981c3cc5991a1e8bb84b0c82",
    "main": tuple([f"prose-{i:02d}" for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)]
                  + [f"code-copy-{i:02d}" for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)]
                  + [f"chat-{i:02d}" for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)]
                  + [f"random-{i:02d}" for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)]),
}


def tie_margin(text):
    """An argparse type: a finite margin of at least 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"{text} is not a finite margin of at least 0")
    return value


def stream_tokens(text):
    """An argparse type: the tokens each generation was asked for, 1 to MAX_TOKENS."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not 1 <= value <= MAX_TOKENS:
        raise argparse.ArgumentTypeError(f"{value} is not between 1 and {MAX_TOKENS}")
    return value


def add_arguments(sub):
    """`soliton eval oracles`'s options for this oracle."""
    sub.add_argument("--speculative", type=pathlib.Path, metavar="STREAMS",
                     help="recorded speculative token streams (soliton-token-streams v1) to judge against the bundle's "
                          "plain decode: the speculative exactness oracle")
    sub.add_argument("--tie-margin", type=tie_margin, metavar="LOGITS",
                     help="the bundle's tie margin in logit units, by the maintainer's rule in the M2 contract: a "
                          "first divergence whose gap is under it passes, logged (with --speculative)")
    # None when not given, so that they are refused without --speculative; ASKED holds their values with it
    sub.add_argument("--stream-prompts", choices=("content-v1", GIVEN),
                     help="what the streams must hold: the pinned set's main split, each prompt as the bundle's "
                          "tokenizer renders it, or prompts given as ids (default: content-v1; with --speculative)")
    sub.add_argument("--stream-tokens", type=stream_tokens, metavar="N",
                     help=f"the tokens each generation must have been asked for (default: {MAX_TOKENS}; with "
                          "--speculative)")
    sub.add_argument("--stream-stop-at-eos", action="store_true", default=None,
                     help="the streams stop at the bundle's end-of-text ids (default: they run to --stream-tokens; "
                          "with --speculative)")


# What a bare --speculative judges: the pinned set's main split, every generation asked for MAX_TOKENS, none stopping.
ASKED = {"stream_prompts": "content-v1", "stream_tokens": MAX_TOKENS, "stream_stop_at_eos": False}


def refuse(token):
    raise ValueError(f"the number {token} is not an integer: the format holds integers only")


def unique(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} repeats")
        found[key] = value
    return found


def is_count(value):
    return type(value) is int and value >= 0


def check_format(document):
    """The first rule of the soliton-token-streams v1 format that `document` breaks ("<pointer>: <rule>"), or None.

    Every rule of the schema is checked here too: the schema reaches this process through schemas.py and
    $SOLITON_SCHEMAS, outside the trust lock, and each of its rules decides what the oracle judges."""
    if not isinstance(document, dict):
        return "/: not an object"
    if missing := sorted(KEYS - set(document)):
        return f"/: lacks {', '.join(missing)}"
    if extra := sorted(set(document) - KEYS - OPTIONAL_KEYS):
        return f"/: holds unknown keys {', '.join(extra)}"
    rules = (
        ("/format", document["format"] == FORMAT, f"is {FORMAT}"),
        ("/format_version", type(document["format_version"]) is int and document["format_version"] == 1, "is 1"),
        ("/bundle_hash", isinstance(document["bundle_hash"], str) and SHA256.fullmatch(document["bundle_hash"]),
         "is sha256: and 64 hex digits"),
        ("/driver", document["driver"] == "speculative", "is speculative"),
        ("/sampling", document["sampling"] == "greedy", "is greedy"),
        ("/units", document["units"] in UNITS, f"is one of {', '.join(UNITS)}"),
        ("/generate_tokens", is_count(document["generate_tokens"]) and 1 <= document["generate_tokens"] <= MAX_TOKENS,
         f"is a whole number from 1 to {MAX_TOKENS}"),
        ("/stop_at_eos", type(document["stop_at_eos"]) is bool, "is true or false"),
        ("/prompt_set", document["prompt_set"] is None or (isinstance(document["prompt_set"], str)
                                                         and REVISION.fullmatch(document["prompt_set"])),
         "is null or a prompt set's revision"),
        ("/recorder", isinstance(document["recorder"], str) and document["recorder"], "is a non-empty string"),
        ("/drafter", "drafter" not in document or (isinstance(document["drafter"], str) and document["drafter"]),
         "is a non-empty string"),
        ("/streams", isinstance(document["streams"], list) and document["streams"], "is a non-empty list"),
    )
    for pointer, held, rule in rules:
        if not held:
            return f"{pointer}: {rule}"
    for i, stream in enumerate(document["streams"]):
        where = f"/streams/{i}"
        if not isinstance(stream, dict) or set(stream) != STREAM_KEYS:
            return f"{where}: holds exactly {', '.join(sorted(STREAM_KEYS))}"
        if not (isinstance(stream["prompt_id"], str) and PROMPT_ID.fullmatch(stream["prompt_id"])):
            return f"{where}/prompt_id: is an id of letters, digits, dots, dashes and underscores"
        for key, most in (("prompt_tokens", None), ("tokens", MAX_TOKENS)):
            ids = stream[key]
            if not (isinstance(ids, list) and ids and (most is None or len(ids) <= most)):
                return f"{where}/{key}: is a non-empty list" + (f" of at most {most} ids" if most else "")
            if not all(is_count(t) for t in ids):
                return f"{where}/{key}: holds token ids, whole numbers of at least 0"
    return None


def read(path):
    """A token-streams file, read strictly (integers only, no repeated keys) and checked against its format, here
    (check_format) and by its schema: (the document, the SHA-256 of the bytes it was read from)."""
    try:
        data = pathlib.Path(path).read_bytes()
        document = json.loads(data.decode("utf-8"), parse_float=refuse, parse_constant=refuse,
                              object_pairs_hook=unique)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise runner.RunError(f"{path}: {exc}") from None
    error = check_format(document)
    if error is None:
        error = schemas.first_error(FORMAT, document)
    if error is not None:
        raise runner.RunError(f"{path}: not a {FORMAT} v1 file: {error}")
    return document, "sha256:" + hashlib.sha256(data).hexdigest()


def load(path):
    """A token-streams file's document, as read() checks it."""
    return read(path)[0]


def pinned_entries():
    """The pinned set's main split, in order, from its definition file once that file's SHA-256 is the pinned one."""
    try:
        data = SET_FILE.read_bytes()
    except OSError as exc:
        raise runner.RunError(f"the pinned prompt set cannot be read: {exc}") from None
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if digest != PINNED["sha256"]:
        raise runner.RunError(f"{SET_FILE} has SHA-256 {digest}, not the pinned {PINNED['sha256']}: the set changed, "
                              "and the oracle judges only the set it pins")
    main = [p for p in json.loads(data)["prompts"] if p["split"] == "main"]
    if tuple(p["id"] for p in main) != PINNED["main"]:
        raise runner.RunError(f"{SET_FILE}: its main split is not the pinned one")
    return main


def render(entry, tokenizer, vocab):
    """A content-set prompt's token ids, as content_prompts.tokens renders them (pinned here): raw text through
    `tokenizer.encode`; chat messages through the chat template (generation prompt added, the entry's thinking mode),
    then `encode` without special tokens; random ids drawn from [0, vocab) by Python's generator seeded with the
    entry's seed (workloads.prompt_tokens' rule)."""
    if entry["mode"] == "text":
        return [int(t) for t in tokenizer.encode(entry["text"])]
    if entry["mode"] == "chat":
        text = tokenizer.apply_chat_template(entry["messages"], add_generation_prompt=True, tokenize=False,
                                             enable_thinking=entry["thinking"])
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    if entry["mode"] == "random":
        rng = random.Random(entry["seed"])
        return [rng.randrange(vocab) for _ in range(entry["length"])]
    raise runner.RunError(f"{entry['id']}: a prompt mode the oracle does not know: {entry['mode']!r}")


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def check_pinned(document, bundle):
    """The streams of a file that names a prompt set: the pinned set's main split, in order, each prompt as the
    bundle's tokenizer renders it."""
    if document["prompt_set"] != PINNED["revision"]:
        raise runner.RunError(f"the streams name the prompt set {document['prompt_set']}; the oracle pins "
                              f"{PINNED['revision']} only (judging another set needs a new pin, the maintainer's)")
    entries = pinned_entries()
    got = [s["prompt_id"] for s in document["streams"]]
    if got != [e["id"] for e in entries]:
        missing = [e["id"] for e in entries if e["id"] not in got]
        raise runner.RunError(f"the streams must hold the pinned set's main split, all {len(entries)} prompts in its "
                              f"order; they hold {len(got)}" + (f", missing {', '.join(missing[:4])}" if missing else
                                                                ", in another order or with others"))
    try:
        tokenizer = bundle.tokenizer()
        rendered = [render(e, tokenizer, bundle.vocab) for e in entries]
    except runner.RunError:
        raise
    except Exception as exc:  # a tokenizer that cannot load or render the set: nothing can be judged
        raise runner.RunError(f"the bundle's tokenizer cannot render the pinned set: {exc!r}") from None
    for stream, entry, want in zip(document["streams"], entries, rendered, strict=True):
        if stream["prompt_tokens"] != want:
            raise runner.RunError(f"{entry['id']}: the stream's prompt ids are not the bundle tokenizer's rendering of "
                                  f"the prompt (they part at index {first_difference(stream['prompt_tokens'], want)}; "
                                  f"{len(stream['prompt_tokens'])} ids against {len(want)})")


def prepare(bundle, path, units, margin, prompts="content-v1", tokens=MAX_TOKENS, stop=False):
    """The streams of `path`, checked against what they claim and against what the invocation asks for (`prompts`:
    the pinned set's name or GIVEN; `tokens` asked for each; `stop` at end of text) before anything runs; raises
    runner.RunError."""
    if margin is None:
        raise runner.RunError("--speculative needs the bundle's tie margin, --tie-margin (the maintainer's rule in the "
                              "M2 contract gives it)")
    document, digest = read(path)
    if document["bundle_hash"] != bundle.content_hash:
        raise runner.RunError(f"{path}: the streams ran on bundle {document['bundle_hash']}, not "
                              f"{bundle.content_hash}")
    if document["units"] != units:
        raise runner.RunError(f"{path}: the streams ran on {document['units']}, so plain decode must too (--units "
                              f"{document['units']}), not on {units}")
    if document["generate_tokens"] != tokens:
        raise runner.RunError(f"{path}: each generation was asked for {document['generate_tokens']} tokens, not the "
                              f"{tokens} this evaluation judges (--stream-tokens)")
    if document["stop_at_eos"] != stop:
        said = "stop at end of text" if document["stop_at_eos"] else "run to the tokens asked for"
        raise runner.RunError(f"{path}: the streams {said}, which this evaluation does not judge "
                              f"(--stream-stop-at-eos {'is not' if document['stop_at_eos'] else 'is'} given)")
    if prompts == GIVEN and document["prompt_set"] is not None:
        raise runner.RunError(f"{path}: the streams hold the prompt set {document['prompt_set']}, not prompts given as "
                              f"ids (--stream-prompts {GIVEN})")
    if prompts != GIVEN and document["prompt_set"] is None:
        raise runner.RunError(f"{path}: the streams give their prompts as ids, but this evaluation judges {prompts}'s "
                              f"main split (--stream-prompts)")
    if prompts not in (GIVEN, "content-v1"):
        raise runner.RunError(f"the oracle pins content-v1 only, not {prompts}")
    generate, streams = document["generate_tokens"], document["streams"]
    ids = [s["prompt_id"] for s in streams]
    if len(set(ids)) != len(ids):
        raise runner.RunError(f"{path}: prompt ids repeat")
    for s in streams:
        if len(s["tokens"]) > generate:
            raise runner.RunError(f"{path}: {s['prompt_id']} holds {len(s['tokens'])} tokens, more than the "
                                  f"{generate} asked for")
        outside = [t for t in s["prompt_tokens"] + s["tokens"] if t >= bundle.vocab]
        if outside:
            raise runner.RunError(f"{path}: {s['prompt_id']} has token {outside[0]}, outside the bundle's vocabulary "
                                  f"of {bundle.vocab}")
        if bundle.capacity is not None and len(s["prompt_tokens"]) + generate - 1 > bundle.capacity:
            raise runner.RunError(f"{path}: {s['prompt_id']}'s {len(s['prompt_tokens'])} prompt tokens and {generate} "
                                  f"generated pass the bundle's KV capacity of {bundle.capacity}")
    if document["prompt_set"] is not None:
        check_pinned(document, bundle)
        what = f"the main split of {document['prompt_set']}"
    else:
        what = "given prompts (no pinned set)"
    return {"path": str(path), "sha256": digest, "document": document, "prompts": what, "asked": prompts}


def runner_up(logits, first):
    rest = logits.copy()
    rest[first] = -np.inf
    return int(np.argmax(rest))


def judge(run, stream, generate, stop, margin):
    """One stream against plain decode of its prompt ids, which runs only until the streams part: its samples row."""
    prompt, ours = stream["prompt_tokens"], stream["tokens"]
    row = {"prompt_id": stream["prompt_id"], "prompt_tokens": len(prompt), "tokens": len(ours),
           "first_divergence": None, "verdict": "identical", "passed": True, "plain_token": None, "token": None,
           "runner_up": None, "top_two_margin": None, "gap": None}
    plain = []
    session = run.session()
    try:
        session.prefill(prompt[:-1])
        token = prompt[-1]
        for i in range(generate):
            logits, token = session.decode(token)
            values = np.asarray(logits, np.float64).reshape(-1)
            if not 0 <= token < values.size:
                raise runner.RunError(f"{stream['prompt_id']}: plain decode drew {token} at token {i}, outside its "
                                      f"{values.size} logits")
            if not np.isfinite(values).all():
                raise runner.RunError(f"{stream['prompt_id']}: plain decode gave non-finite logits at token {i}")
            if values[token] < values.max():
                raise runner.RunError(f"{stream['prompt_id']}: plain decode drew {token} at token {i}, not its "
                                      f"logits' argmax {int(np.argmax(values))}: it is not greedy")
            plain.append(token)
            if i >= len(ours):
                row.update(first_divergence=i, verdict="ended_early", passed=False, plain_token=token)
                break
            if ours[i] != token:
                if not 0 <= ours[i] < values.size:
                    raise runner.RunError(f"{stream['prompt_id']}: the stream's token {ours[i]} at token {i} lies "
                                          f"outside plain decode's {values.size} logits")
                second = runner_up(values, token)
                gap = float(values[token] - values[ours[i]])
                row.update(first_divergence=i, verdict="tie" if gap < margin else "above_margin", passed=gap < margin,
                           plain_token=token, token=ours[i], runner_up=second,
                           top_two_margin=float(values[token] - values[second]), gap=gap)
                break
            if token in stop:
                if len(ours) > i + 1:
                    row.update(first_divergence=i + 1, verdict="ran_past_end", passed=False, token=ours[i + 1])
                break
    finally:
        session.close()
    row["plain"] = plain
    return row


def describe(row, margin):
    i = row["first_divergence"]
    if row["verdict"] == "identical":
        return f"identical over {row['tokens']} tokens"
    if row["verdict"] == "ended_early":
        return f"ends after {i} tokens where plain decode goes on (equal until then): fails"
    if row["verdict"] == "ran_past_end":
        return f"goes on at token {i}, after plain decoding's end of text (equal until then): fails"
    what = {"tie": "a tie, passes", APPEAL: "a tie on appeal, passes"}.get(row["verdict"],
                                                                           "above the tie margin, fails")
    said = (f"diverges at token {i}, {what}: plain decode's {row['plain_token']} against the stream's {row['token']}, "
            f"which lies {row['gap']:.4g} below it (its top two {row['top_two_margin']:.4g} apart; tie margin "
            f"{margin:g})")
    if row.get("exact_gap") is not None:
        said += (f"; the exact model puts the stream's token {row['exact_gap']:.4g} below its first choice "
                 f"{row['exact_top1']}")
    return said


class ExactModel:
    """The appeal's exact model (ADR-051): the reference checkpoint, resolved, run by exact.run in a process of its
    own; `identity` is what the result's `inputs` records."""

    def __init__(self, checkpoint, revision=None, run=None):
        self.path = checkpoints.resolve(checkpoint, revision)
        self.identity = {"checkpoint": str(checkpoint), "revision": revision,
                         "content_hash": checkpoints.content_hash(self.path)}
        self.run = run or exact.run

    def answers(self, cases):
        result = self.run(self.path, cases)
        self.identity = {**self.identity, "versions": result["versions"]}
        return result["answers"]


def appeal(rows, streams, margin, model, log=print):
    """ADR-051: each row whose first divergence lies at or above the margin in plain decode's logits, judged again by
    the exact model (`model`: ExactModel or alike) over the prompt and the stream's tokens before it; a row the exact
    model ranks within the margin becomes a tie on appeal and passes. Every appealed row keeps both gaps."""
    pending = [r for r in rows if r["verdict"] == "above_margin"]
    if not pending:
        return
    by_id = {s["prompt_id"]: s for s in streams}
    cases = [{"ids": by_id[r["prompt_id"]]["prompt_tokens"] + by_id[r["prompt_id"]]["tokens"][:r["first_divergence"]],
              "tokens": [r["token"], r["plain_token"]]} for r in pending]
    found = model.answers(cases)
    if len(found) != len(pending):
        raise runner.RunError(f"the exact model answered {len(found)} of {len(pending)} appeals")
    for row, answer in zip(pending, found, strict=True):
        top, (token, plain) = answer["top1_logit"], answer["logits"]
        if not all(math.isfinite(v) for v in (top, token, plain)):
            raise runner.RunError(f"{row['prompt_id']}: the exact model gave non-finite logits on appeal")
        row.update(exact_top1=int(answer["top1"]), exact_gap=float(top - token), exact_gap_plain=float(top - plain))
        if row["exact_gap"] < margin:
            row.update(verdict=APPEAL, passed=True)
        log(f"  {NAME}: {row['prompt_id']}: on appeal: {describe(row, margin)}")


def oracle(run, bundle, prepared, margin, log=print, exact_model=None):
    """The oracle over every stream of a prepared file (prepare): its result and its samples. `exact_model`, a
    callable that gives the appeal's exact model (ExactModel), is called only when a first divergence lies at or above
    the margin; the bundle is released first (`run.close()`), since nothing runs on it after this oracle, the last,
    and the exact model may not fit beside it. Without it, such a divergence fails without appeal."""
    document = prepared["document"]
    stop = set(bundle.stop_ids()) if document["stop_at_eos"] else set()
    rows = []
    for stream in document["streams"]:
        row = judge(run, stream, document["generate_tokens"], stop, margin)
        rows.append(row)
        log(f"  {NAME}: {row['prompt_id']}: {describe(row, margin)}")
    appealed = None
    if exact_model is not None and any(r["verdict"] == "above_margin" for r in rows):
        close = getattr(run, "close", None)
        if close is not None:
            close()
        model = exact_model()
        appeal(rows, document["streams"], margin, model, log)
        appealed = model.identity
    ties = [r for r in rows if r["verdict"] in ("tie", APPEAL)]
    on_appeal = sum(r["verdict"] == APPEAL for r in rows)
    failed = [r for r in rows if not r["passed"]]
    firsts = [r["first_divergence"] for r in rows if r["first_divergence"] is not None]
    detail = (f"{len(rows)} streams of {prepared['prompts']}, {document['generate_tokens']} tokens asked for each"
              + (" (stopping at end of text)" if document["stop_at_eos"] else "")
              + f", tie margin {margin:g} (given): {sum(r['verdict'] == 'identical' for r in rows)} identical, "
              f"{len(ties)} ties passed" + (f" ({on_appeal} on appeal)" if on_appeal else "")
              + f", {len(failed)} failed")
    for label, chosen in (("failed", failed), ("tie", ties)):
        detail += "".join(f"; {label}: {r['prompt_id']} {describe(r, margin)}" for r in chosen[:SHOWN])
        if len(chosen) > SHOWN:
            detail += f"; {len(chosen) - SHOWN} more {label} in the samples"
    if appealed is not None:
        detail += (f"; appeals judged by the exact model, {appealed['checkpoint']} at float32"
                   + (f" ({appealed['revision']})" if appealed["revision"] else ""))
    samples = {"file": prepared["path"], "sha256": prepared["sha256"], "prompts": prepared["prompts"],
               "tie_margin": margin, "appeal": appealed,
               "generate_tokens": document["generate_tokens"], "stop_at_eos": document["stop_at_eos"],
               "stop_ids": sorted(stop), "units": document["units"], "recorder": document["recorder"],
               "drafter": document.get("drafter"), "streams": rows}
    # what was judged, in the report beside the verdict, so that a gate is read with the invocation it came from
    inputs = {"streams_sha256": prepared["sha256"], "prompts": prepared["asked"],
              "generate_tokens": document["generate_tokens"], "stop_at_eos": document["stop_at_eos"],
              "streams": len(rows), "tie_margin": margin}
    if appealed is not None:
        inputs["appeal"] = {k: appealed[k] for k in ("checkpoint", "revision", "content_hash")}
    found = {"name": NAME, "passed": not failed, "first_divergence": min(firsts, default=None), "detail": detail,
             "inputs": inputs}
    return found, samples
