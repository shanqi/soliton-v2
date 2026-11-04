"""Pinned document sets for teacher-forced parity and long-context bands (15-evaluation.md's datasets).

Held-out documents, chosen without a download from public text that ships with Python: chapters of the Python
language reference that `pydoc` carries (`pydoc_data.topics`), modules of the standard library and its license
text. None of them is in the calibration text of EXP-0019 and EXP-0040 (the knowledge base's prose and the standard
library's `json`, `pathlib`, `argparse` and `email` packages).

A set is pinned by the hash of its texts. They are read from the Python that runs the harness, so `texts` refuses a
Python whose texts differ from the pinned ones rather than evaluate other text under the same name; a new pin is a
new set.

- parity-v1: eight documents, prose, code and a license. Document d is evaluated at the positions after a prefill of
  PREFILL[d] tokens, from under one 64-row chunk to nearly eight, so the evaluated positions follow full chunks,
  right-padded chunks and decode steps.
- long-v1: two documents of more than 8,192 tokens, the type hierarchy chapter (prose) and `difflib` (code),
  evaluated at the end of each position band.
"""
import hashlib
import json
import pathlib
import sysconfig

DOCUMENT_SETS = {
    "parity-v1": {
        "sources": (("topic", "execmodel"), ("module", "heapq.py"), ("topic", "compound"), ("module", "fractions.py"),
                    ("topic", "formatstrings"), ("module", "LICENSE.txt"), ("topic", "string-methods"),
                    ("topic", "naming")),
        "prefill": (37, 64, 100, 150, 192, 250, 333, 500),
        "sha256": "sha256:53d8db2db614ba98ac3c59b9d4a3f6401e450ebc642f972778c29874a2428623",
        "pinned_from": "Python 3.13.7",
    },
    "long-v1": {
        "sources": (("topic", "types"), ("module", "difflib.py")),
        "sha256": "sha256:e4f8c236fa0ff111324f8aa459e48bd290b493e7c24becc4403bdad5a0dda22c",
        "pinned_from": "Python 3.13.7",
    },
}


class DatasetError(ValueError):
    """A document set that cannot be read as pinned."""


def _read(kind, name):
    if kind == "topic":
        from pydoc_data.topics import topics

        return topics[name]
    return (pathlib.Path(sysconfig.get_paths()["stdlib"]) / name).read_text(encoding="utf-8")


def digest(texts):
    return "sha256:" + hashlib.sha256(json.dumps(list(texts), ensure_ascii=False).encode()).hexdigest()


def texts(name):
    """The texts of document set `name`, refused unless they are the pinned ones."""
    spec = DOCUMENT_SETS[name]
    try:
        found = [_read(kind, source) for kind, source in spec["sources"]]
    except (OSError, KeyError, ImportError) as exc:
        raise DatasetError(f"document set {name}: a source cannot be read ({exc})") from None
    if digest(found) != spec["sha256"]:
        raise DatasetError(f"document set {name}: this Python's texts ({digest(found)[:23]}…) are not the pinned ones "
                           f"({spec['sha256'][:23]}…, from {spec['pinned_from']})")
    return found


def revision(name):
    """The dataset revision of a document set: its name and the pinned hash of its texts."""
    return f"soliton-documents/{name}@{DOCUMENT_SETS[name]['sha256'][:23]}"
