# Soliton

Soliton runs MLX model definitions on the Apple Neural Engine, with placement proof, measurement and
evaluation built in. The first target is Qwen3.8-27B at 4-bit on a 24 GB M5 Mac.

> Status: milestone M1, with M2 beside it. `soliton author`, `trace`, `lower` and `package` turn the MLX
> 4-bit checkpoint of Qwen3.8-27B into a Core ML bundle; the prototype runtime (`soliton run`) and the Swift
> runtime behind its C ABI run it; `soliton probe`, `placement`, `bench` and `eval` judge it. Every function
> of the 27B bundle is planned on the Neural Engine (`ne_planned`). Traced placement and the run against
> the M1 contract in `tasks/m1-qwen38-27b-4bit-exact/` come next, after the Qwen3.5-9B rung. M2 adds
> native 4-bit encodings (`lut4-gN`, `int8-pc`) and speculative decoding with the model's MTP head, which
> the Swift runtime's C ABI 2 runs (`soliton speculate` records its streams for the exactness oracle).

## Repository layout

| Path | Contents |
|---|---|
| `compiler/` | Python package `soliton`: the stages author → trace → lower → package; Soliton's IR and reference interpreter (`ir/`, `interp/`), the lowering passes (`lower/`), the Core ML back end (`backends/coreml/`), weight encodings (`quant/`), the bundle writer (`bundle/`) and the model packages (`models/qwen3_5/`) |
| `runtime/` | Swift package `SolitonRuntime`, which runs a bundle's step programs, and its C ABI `CSoliton`; in `runtime/python/`, `soliton_runtime`: the bundle reader, the prototype runtime and the binding to the C ABI |
| `harness/` | Python package `soliton_harness`, the judge: strict records, verdict statistics and the results store; device probes (`soliton probe`), placement verification (`soliton placement`), benchmarks against `mlx/gpu` (`soliton bench`), evaluation against MLX references (`soliton eval`) and the speculative driver's recorded streams (`soliton speculate`); the Swift bench driver in `harness/driver/` (bundle runs through the C ABI, compute-plan reports, signposted diagnostic runs, weight residency) |
| `schemas/` | JSON schemas (v1) for the model spec, IR, bundle manifest, device profile, harness records, evaluation reports, benchmark matrices and prompt sets, with valid and invalid fixtures |
| `tests/` | tests for the compiler, the passes, the runtime and the harness; repository checks and schema conformance |
| `tasks/` | protected task contracts: objective, workload, oracle commands, gates |
| `tools/` | repository checks: `check_imports.py` (dependency rules), `check_interfaces.py` (interface rules, on sources and binaries), `check_models.py` (model packages' parity and conformance tests), `check_trust_policy.py` (protected files), `check_names.py` (denylisted terms) |
| `.githooks/` | the pre-commit guard |
| `Makefile`, `requirements.lock` | developer entry points; the pinned Python environment |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | the license (Apache-2.0) and the notices of third-party material |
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

Soliton is licensed under the Apache License, Version 2.0: see `LICENSE` and `NOTICE`.
`THIRD_PARTY_NOTICES.md` lists the third-party material in this repository (the MTP head that follows
mlx-vlm's, and four Qwen model configurations) with its licenses.

## Acknowledgments

Soliton builds on [MLX](https://github.com/ml-explore/mlx) and
[mlx-lm](https://github.com/ml-explore/mlx-lm), whose model definitions it traces and whose results it is
judged against; on [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), whose MTP drafter its speculative decoding
follows; on [coremltools](https://github.com/apple/coremltools), its back end's emitter; and on the
[Qwen](https://huggingface.co/Qwen) models and their mlx-community conversions.
[oMLX](https://github.com/jundot/omlx), an MLX inference server for Apple silicon, is related work on
serving these models on a Mac.
