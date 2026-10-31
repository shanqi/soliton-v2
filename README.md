# Soliton

Soliton runs MLX model definitions on the Apple Neural Engine, with placement proof, measurement and
evaluation built in. The first target is Qwen3.8-27B at 4-bit on a 24 GB M5 Mac.

> Status: design phase. The code trees below are created from milestone M0 on; the protected task
> contract for the first build is in `tasks/m1-qwen38-27b-4bit-exact/`.

## Repository layout

| Path | Contents |
|---|---|
| `compiler/` | Python package `soliton`: author → trace → lower → package (planned) |
| `runtime/` | Swift runtime with a C ABI and a Python binding (planned) |
| `harness/` | benchmark, placement and evaluation harness, with its native driver (planned) |
| `schemas/`, `tests/` | shared schemas with conformance fixtures; cross-tree tests (planned) |
| `tasks/` | protected task contracts: objective, workload, oracle commands, gates |
| `tools/` | repository checks (`check_names.py` now; interface, model, import-graph and trust-policy checks planned) |
| `.githooks/` | the pre-commit guard |
| `AGENTS.md` | rules for contributors and coding agents (`CLAUDE.md` links to it) |

## What is not in this repository

Design documents and the knowledge base live in `knowledge/`, a folder kept in the same working tree
but excluded by `.gitignore` and refused by the pre-commit hook. Start at `knowledge/README.md` when
you have it.

## Setup

```sh
git config core.hooksPath .githooks                       # enable the pre-commit guard (once per clone)
git config soliton.denylist /path/outside/the/working/copy/denylist.txt   # optional: denylist check on commit
python3 tools/check_names.py --denylist /path/outside/the/working/copy/denylist.txt
```

## License

To be chosen before the first public commit.
