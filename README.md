# Soliton

Soliton runs MLX model definitions on the Apple Neural Engine, with placement proof, measurement and
evaluation built in. The first target is Qwen3.8-27B at 4-bit on a 24 GB M5 Mac.

> Status: milestone M0. The repository skeleton, the repository checks, the shared schemas, the harness
> core (records, verdict statistics, results store), the first device probes, placement verification, the
> stock MLX baseline (`soliton bench`) and its fp32 reference mode (`soliton eval refs`) are in place; the
> compiler and runtime hold no functionality yet. The protected task contract for the first build is in
> `tasks/m1-qwen38-27b-4bit-exact/`.

## Repository layout

| Path | Contents |
|---|---|
| `compiler/` | Python package `soliton`: author → trace → lower → package (skeleton) |
| `runtime/` | Swift package with `SolitonRuntime` and its C ABI `CSoliton`; the Python binding `soliton_runtime` in `runtime/python/` (skeletons) |
| `harness/` | Python package `soliton_harness`, the judge: strict records, verdict statistics, the results store, device probes (`soliton probe`), placement verification (`soliton placement`), benchmarks of the stock MLX baseline (`soliton bench`), its fp32 reference mode (`soliton eval refs`) and the `soliton` command so far; the Swift bench driver in `harness/driver/` (the machine state and signposted diagnostic runs) |
| `schemas/` | JSON schemas (v1) for the model spec, IR, bundle manifest, device profile, harness records, evaluation reports and benchmark matrices, with valid and invalid fixtures |
| `tests/` | cross-tree tests: repository checks and schema conformance |
| `tasks/` | protected task contracts: objective, workload, oracle commands, gates |
| `tools/` | repository checks: `check_imports.py` (dependency rules), `check_interfaces.py` (interface rules, on sources and binaries), `check_trust_policy.py` (protected files), `check_names.py` (denylisted terms) |
| `.githooks/` | the pre-commit guard |
| `Makefile`, `requirements.lock` | developer entry points; the pinned Python environment |
| `AGENTS.md` | rules for contributors and coding agents (`CLAUDE.md` links to it) |

## What is not in this repository

Design documents and the knowledge base live in `knowledge/`, a folder kept in the same working tree
but excluded by `.gitignore` and refused by the pre-commit hook. Start at `knowledge/README.md` when
you have it.

## Setup

Needs Python 3.13 and Xcode (Swift 6).

```sh
make                                      # venv from requirements.lock, Swift builds, checks, tests
git config core.hooksPath .githooks       # enable the pre-commit guard (once per clone)
git config soliton.denylist /path/outside/the/working/copy/denylist.txt   # optional: denylist check on commit and in make check
```

`make check` runs the repository checks, `make test` the fast test tier, and `make lock` re-resolves
the Python dependencies into `requirements.lock`.

## License

To be chosen before the first public commit.
