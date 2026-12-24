# Document sets

Each `<name>.json` here holds the texts of one document set of `soliton eval`: the documents of teacher-forced
parity and of the long-context bands (`../eval/documents.py`, which names each set's sources and pins the hash
of its texts).

## The texts are copies from Python 3.13.7

The sets were chosen from text that ships with Python, and were first read from the interpreter that ran the
harness. That tied a pinned set to one patch release: the pins are those of Python 3.13.7, and any other
3.13 was refused. The texts are now kept here, so every Python the package accepts evaluates the same text.

| Document | In CPython's `v3.13.7` tag | SHA-256 of that file |
|---|---|---|
| `topic` documents | the entry of that name in `topics`, `Lib/pydoc_data/topics.py` | `dc14fe5b0d2141084f73cbb3d2317a23c0293debdc544bada0e6058503c6a25c` |
| `module` `heapq.py` | `Lib/heapq.py` | `6d43277e5c76fc0f073cd388fcff852d14d068f6bb6d4886c340f8b75a1229a9` |
| `module` `fractions.py` | `Lib/fractions.py` | `0669c58fc593177e76f879e92598886747dc69747223bf7f54a9c405aa91286d` |
| `module` `difflib.py` | `Lib/difflib.py` | `0fc85357cdf45c242079be40245466b7b014b6f5f35064eec3d1b951e00d31ca` |
| `module` `LICENSE.txt` | `LICENSE` (an install carries it as `LICENSE.txt` in its standard library) | `78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb` |

Source: <https://github.com/python/cpython/tree/v3.13.7>. Each text is the whole file, or the whole `topics`
entry, unchanged. On a Python 3.13.7, `tests/harness/test_eval_refs.py` also compares every text with what
that interpreter carries.

## A set is frozen

`documents.texts` refuses a file whose texts do not hash to the set's pin, so an edit here fails every
evaluation that reads the set instead of changing what is evaluated. Other text is a new set under a new name,
with a new pin and new references.

## License

The texts are copyright (c) 2001-2024 Python Software Foundation, all rights reserved, and are used under the Python Software Foundation License
Version 2; code examples in the documentation chapters are also under the Zero-Clause BSD license.
`LICENSE-PYTHON.txt` is the license file of that release, unchanged (it is also the text of the
`LICENSE.txt` document). `THIRD_PARTY_NOTICES.md` at the repository root carries the notice.
