"""Content-type prompt sets: prose, code copy, chat and random tokens (ADR-042, plan step 2.5).

Speculative decoding's gains depend on the text, so its experiments (S-1 onward), its workload (W8) and its exactness
oracle draw prompts of four content types, not only random ids:

- `prose`: English prose to continue, as raw text (no chat template);
- `code_copy`: a chat request to return a file of this repository with a small edit, so that most of the answer
  copies the prompt (each entry names its file and commit). The entry holds the file's text at that commit, a
  snapshot that is prompt text and is never refreshed from the tree (`prompt_data/README.md`);
- `chat`: chat requests that ask for long answers;
- `random`: token ids drawn uniformly from the vocabulary by `workloads.prompt_tokens` (ADR-040's rule), the floor.

Chat entries go through the checkpoint's chat template with the generation prompt added and the entry's thinking mode
(off throughout content-v1). Each set splits into a held-out part, every fourth prompt of each type, kept for the
exactness oracle's tie margin (step 2.9), and the main part, for S-1, W8 and the oracle.

A set never changes once records cite it; a new one gets a new name. Its revision is its name and a hash of its
definition, and every record that uses a set cites it. The revision hashes the whole definition (ids, types,
splits, modes, texts, messages, thinking modes, sources, seeds and lengths), not the code that turns an entry into
ids: a test pins content-v1's random ids, and a record cites the checkpoint whose tokenizer and chat template give
the others. The definitions live in `prompt_data/<name>.json`, follow the soliton-prompt-set schema and sit outside
`eval/`, the trust lock's tree, so that an implementer can add a set; an oracle that judges with one must pin, inside
`eval/`, the file's hash and the ids it scores, since this module is outside the lock.
"""
import hashlib
import json
import pathlib
import re

from . import schemas, workloads

TYPES = ("prose", "code_copy", "chat", "random")
SPLITS = ("main", "held_out")
SCHEMA = "soliton-prompt-set"
NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")
DATA = pathlib.Path(__file__).with_name("prompt_data")


class PromptSetError(ValueError):
    """A set that does not exist or does not follow the format."""


def _no_fraction(token):
    raise ValueError(f"the number {token} has a fraction, an exponent or no finite value; the format holds integers")


def names():
    """The names of the sets there are definitions for."""
    return sorted(p.stem for p in DATA.glob("*.json"))


def load(name):
    """A set's definition (its name, format and prompts), checked against the soliton-prompt-set schema, its name
    against the file's and its ids for repeats."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise PromptSetError(f"{name!r} is not a prompt set name")
    path = DATA / f"{name}.json"
    if not path.is_file():
        raise PromptSetError(f"no content prompt set {name!r} (known: {', '.join(names()) or 'none'})")
    try:
        # JSON Schema's "integer" admits 512.0 and 1e20, which would draw other ids or fail later: refuse them here
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=_no_fraction, parse_constant=_no_fraction)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PromptSetError(f"{path.name}: {exc}") from None
    error = schemas.first_error(SCHEMA, data) if isinstance(data, dict) else "/: not an object"
    if error is not None:
        raise PromptSetError(f"{path.name}: {error}")
    if data["name"] != name:
        raise PromptSetError(f"{path.name}: names the set {data['name']!r}")
    ids = [p["id"] for p in data["prompts"]]
    if len(set(ids)) != len(ids):
        raise PromptSetError(f"{path.name}: prompt ids repeat")
    return data


def revision(name):
    """The dataset revision of a set: its name and the hash of its definition, independent of the file's layout."""
    canonical = json.dumps(load(name), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return f"soliton-prompts/{name}@sha256:{hashlib.sha256(canonical).hexdigest()[:16]}"


def prompts(name, *, split=None, kind=None):
    """A set's prompts in their order, optionally only those of one split (`main`, `held_out`) or one type."""
    if split is not None and split not in SPLITS:
        raise PromptSetError(f"unknown split {split!r} (known: {', '.join(SPLITS)})")
    if kind is not None and kind not in TYPES:
        raise PromptSetError(f"unknown content type {kind!r} (known: {', '.join(TYPES)})")
    return [p for p in load(name)["prompts"]
            if (split is None or p["split"] == split) and (kind is None or p["type"] == kind)]


def tokens(entry, tokenizer, vocab):
    """A prompt's token ids. Raw text goes through `tokenizer.encode`, as reference mode encodes its prompts; chat
    messages through the tokenizer's chat template (generation prompt added, the entry's thinking mode) and then
    `encode` without special tokens; a random entry draws `length` ids from [0, vocab) with its seed, `vocab` being
    the checkpoint's vocabulary size (`checkpoints.vocab_size`), as the bench gives it."""
    mode = entry["mode"]
    if mode == "text":
        return [int(t) for t in tokenizer.encode(entry["text"])]
    if mode == "chat":
        text = tokenizer.apply_chat_template(entry["messages"], add_generation_prompt=True, tokenize=False,
                                             enable_thinking=entry["thinking"])
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    if mode == "random":
        return workloads.prompt_tokens(entry["seed"], entry["length"], vocab)
    raise PromptSetError(f"{entry['id']}: unknown prompt mode {mode!r}")
