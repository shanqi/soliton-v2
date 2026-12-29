# Soliton

Soliton runs MLX model definitions on the Apple Neural Engine, with placement proof, measurement and
evaluation built in. The first target is Qwen3.8-27B at 4-bit on a 24 GB M5 Mac.

> Status: milestone M1, with M2 beside it. `soliton author`, `trace`, `lower` and `package` turn the MLX
> 4-bit checkpoint of Qwen3.8-27B into a Core ML bundle; the prototype runtime (`soliton run`) and the Swift
> runtime behind its C ABI run it; `soliton probe`, `placement`, `bench` and `eval` judge it. Every function
> of the 27B bundle is planned on the Neural Engine (`ne_planned`). Traced placement and the run against
> the M1 contract in `tasks/m1-qwen38-27b-4bit-exact/` come next, after the Qwen3.5-9B rung. M2 adds
> native 4-bit encodings (`lut4-gN`, `int8-pc`) and speculative decoding with the model's MTP head, which
> the Swift runtime's C ABI runs (`soliton speculate` records its streams for the exactness oracle).

## Repository layout

| Path | Contents |
|---|---|
| `compiler/` | Python package `soliton`: the stages author → trace → lower → package; Soliton's IR and reference interpreter (`ir/`, `interp/`), the lowering passes (`lower/`), the Core ML back end (`backends/coreml/`), weight encodings (`quant/`), the bundle writer (`bundle/`) and the model packages (`models/qwen3_5/`, `models/gemma4/`) |
| `runtime/` | Swift package `SolitonRuntime`, which runs a bundle's step programs, and its C ABI `CSoliton`; in `runtime/python/`, `soliton_runtime`: the bundle reader, the prototype runtime and the binding to the C ABI |
| `harness/` | Python package `soliton_harness`, the judge: strict records, verdict statistics and the results store; device probes (`soliton probe`), placement verification (`soliton placement`), benchmarks against `mlx/gpu` (`soliton bench`), evaluation against MLX references (`soliton eval`) and the speculative driver's recorded streams (`soliton speculate`); the Swift bench driver in `harness/driver/` (bundle runs through the C ABI, compute-plan reports, signposted diagnostic runs, weight residency) |
| `schemas/` | JSON schemas (v1) for the model spec, IR, bundle manifest, device profile, harness records, evaluation reports, benchmark matrices and prompt sets, with valid and invalid fixtures |
| `tests/` | tests for the compiler, the passes, the runtime and the harness; a real small checkpoint through the compiler (`tests/checkpoints`); repository checks and schema conformance |
| `tasks/` | protected task contracts: objective, workload, oracle commands, gates |
| `tools/` | repository checks: `check_imports.py` (dependency rules), `check_interfaces.py` (interface rules, on sources and binaries), `check_models.py` (model packages' parity and conformance tests), `check_trust_policy.py` (protected files), `check_names.py` (denylisted terms), `check_skips.py` (a test run's skipped tests, against the expected ones), `check_commit_emails.py` (every commit's author and committer address, a GitHub noreply address); and `build_release.py`, which builds and checks the runtime library's release files |
| `.githooks/` | the pre-commit guard |
| `.github/` | the CI workflow (the checks, the Swift build and tests, and every Python test; bundles run in it on the CPU only), the skips expected of its test runs, the release workflow, and the code owners of the protected files |
| `conftest.py` | the rules that skip, on a macOS older than a bundle needs, the tests that need a bundle to run; on a machine with no Neural Engine or on a virtual machine, the tests that need that hardware; and, where Core ML crashes in it, one test of the back end's packages |
| `Makefile`, `requirements.lock` | developer entry points; the pinned Python environment |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | the license (Apache-2.0) and the notices of third-party material |
| `AGENTS.md` | rules for contributors and coding agents (`CLAUDE.md` links to it) |

## Where the M1 contract stands

The contract in `tasks/m1-qwen38-27b-4bit-exact/` is a draft: its thresholds freeze after the 0.8B and 9B
rungs. The rungs' state, as `compiler/soliton/models/qwen3_5/__init__.py` records it:

| Rung | State |
|---|---|
| tiny random config | the fixture of the authoring, lowering and conversion tests |
| Qwen3.5-0.8B 4-bit | converted in `exact`; parity, the oracles and long context pass on the Neural Engine |
| Qwen3.5-9B 4-bit | converted and placed on the Neural Engine; **three eval gates fail** (one boundary position, two greedy pins and the last long-context band), where an fp16 MLX run of the same weights passes |
| Qwen3.8-27B 4-bit | converts, every function `ne_planned`; not yet run against the contract, since the 9B rung must pass first |

Beside the contract's family, `compiler/soliton/models/gemma4/` holds Gemma 4's text decoder (E2B's shape:
per-layer embeddings, sliding-window and full attention, KV caches that blocks share). Its tiny random config
converts, and both runtimes run its bundle on Core ML's CPU within fp16's error of MLX. The 4-bit E2B checkpoint
converts with every function `ne_planned`, and so does the text model of the checkpoint Google trained for mobile, once
written as an MLX checkpoint with the limits its projections were trained with, which
[one command does](#gemma-4-e2b-from-googles-files). Time profiles of both on an M5 Max with macOS 27.3.1 show Neural
Engine requests, and no GPU work, while they read a prompt and while they write. `soliton placement`'s own trace and the
eval gates have not been run on them there.

Its picture encoder is a component of its own, which the GPU runs, as attention over thousands of patches at once is an
order of magnitude faster there: `--component vision=<checkpoint>` adds it, with 8 bits a weight or, with
`--encoder-bits 4`, 4, given a checkpoint that stores the encoder quantized. E2B's converts with its function planned
wholly on the GPU, where the same profiles show it run; it has no eval gate yet. Both runtimes make a prompt's rows
of a picture; in the C interface, `soliton_encode_picture` gives them and `soliton_prefill_rows` takes them. `soliton
run` takes text alone, and audio is not supported.

Its drafter is a component too: `--component assistant=<checkpoint>` adds it, from an MLX checkpoint of the drafter
Google publishes beside the model. It has no KV caches: its programs read the text's, at the text's last row, and give
the scores of its clusters of tokens, from which the host picks the draft. A speculative session of the Swift runtime
runs it by default, four drafts a step, each step's drafts verified in one call; the tokens are the ones plain decoding
gives, rounding ties aside. E2B's converts with every function `ne_planned`; it has no eval gate yet either.

Three gates differ from the contract's first draft. Each change was the maintainer's, and the trust lock
(`tools/trust-policy.lock`) records its approval:

- **Boundary parity.** The first draft asked for cosine ≥ 0.9999 at every superblock boundary. `soliton eval`
  has judged the worst position of every boundary at cosine ≥ 0.9995 and PSNR ≥ 40 dB since it was written
  (`harness/soliton_harness/eval/gates.py`), the budget for a Neural Engine function in fp16 against MLX, and
  the contract now states the same values. Every recorded evaluation was judged by them.
- **Decode speed.** The first draft had a decode floor, to be set from the first experiments. It was removed
  before a value was set: `exact` is the correctness milestone, decode speed is reported against `mlx/gpu`
  with its interval and verdict, and performance gates start with the native 4-bit encodings of M2.
- **Speculative exactness (M2).** The oracle first failed every stream whose first divergence from plain
  decode was at or above the bundle's tie margin. Two of the 0.8B's streams failed that rule, and the oracle
  now takes such a divergence to appeal: the checkpoint in MLX at float32 judges it, and the stream passes as a
  tie when that model ranks its token within the same margin of its first choice. A report records every tie
  on appeal with both gaps (`harness/soliton_harness/eval/speculative.py`).

## What is not in this repository

Design documents and the knowledge base live in `knowledge/`, a folder kept in the same working tree
but excluded by `.gitignore` and refused by the pre-commit hook. Start at `knowledge/README.md` when
you have it.

## Setup

What you need depends on what you want to do:

| To | You need |
|---|---|
| build, run the checks and run the fast tests | an Apple silicon Mac, Python 3.13 (any 3.13 release) and Xcode with Swift 6, as the active developer directory |
| run a bundle: `soliton run`, and `soliton eval`, `soliton bench` and `soliton speculate` on a bundle | also macOS 27.0.1 or later. The bundle writer records it as the bundle's minimum (`MIN_OS` in `compiler/soliton/bundle/__init__.py`), and both runtimes refuse a bundle on an older macOS |
| judge the M1 contract | the contract's machine, an Apple M5 with 24 GB (`tasks/m1-qwen38-27b-4bit-exact/task.toml`) |

```sh
make                                      # venv from requirements.lock, Swift builds, checks, tests
git config core.hooksPath .githooks       # enable the pre-commit guard (once per clone)
git config soliton.denylist /path/outside/the/working/copy/denylist.txt   # optional: denylist check on commit and in make check
```

`make build` builds the Swift packages, `make check` runs the repository checks, `make test` the fast test
tier, and `make lock` re-resolves the Python dependencies into `requirements.lock`.

**Xcode must be the active developer directory.** `xcode-select -p` should print a path inside `Xcode.app`.
If it prints `/Library/Developer/CommandLineTools`, select Xcode (`sudo xcode-select -s /Applications/Xcode.app`)
or set `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` for the `make` commands. The Swift tests
import the `Testing` module, which the Command Line Tools' SDK does not carry, so with them active
`tools/check_interfaces.py` reports those imports as violations.

**`make test` does not build.** The Python tests run against what is built: without `make build`, the tests
that need the runtime library (`libsoliton.dylib`) or the bench driver are skipped, each with that reason, and
two tests of energy runs fail asking for `make build`. `make` on its own builds first.

**On a macOS older than 27.0.1** (checked on 26.7.3) the build, the checks and the tests of the compiler's
stages, the lowering passes, the schemas and the tools all work. The tests that need a
bundle to run are skipped there, each with the reason (`needs macOS 27.0.1 to run a bundle`), and so is one
test, in its four variants, that hands a back-end package straight to Core ML, which crashes the interpreter on
26.7.3 (and on a virtual machine at 27.0.1, where the same rule skips it). `conftest.py` at the root holds both
rules, and pytest's summary lists every skip. The Swift tests
(`make test-swift`) pass there too: the runtime's tests that open a bundle as the running macOS are skipped
with the reason (`needs macOS 27.0.1 to open a bundle`), by the `opensABundle` condition in
`runtime/Tests/SolitonRuntimeTests/Support.swift`.

**CI** (`.github/workflows/ci.yml`) runs on GitHub's `xcode-27` runner, which is macOS 27.0.1, for every pull
request and every commit on `main`: the checks, the Swift build with the interface check on its binaries, the
Swift tests, and every Python test in the environment of `requirements.lock`, in four parts side by side
(`make test-python PYTEST_ARGS=...` runs one part here). The runner's macOS is the one a bundle needs, so the
tests that run a bundle run there, on the CPU. It runs nothing on the Neural Engine, and it does not run
`check_names.py`, whose denylist stays outside the repository.
One part, `tests/checkpoints`, runs a real checkpoint through the compiler, which the tiny random models of the
other tests cannot stand in for: `mlx-community/Qwen3.5-0.8B-4bit` (652 MB), downloaded at a pinned revision and
kept from run to run. It is authored, traced and lowered, and two things are held: what the lowered programs
compute, in the reference interpreter's emulation of the device against the checkpoint in MLX at fp32, under
`soliton eval`'s logit gates; and what they cost (the calls of a step, the ops of each kind, the weights in each
encoding), against the record in `tests/checkpoints/qwen3.5-0.8b-4bit.json`, so that a change of cost is a
change of that file, seen in review. That is the interpreter, not the device: Core ML, the runtimes and the
Neural Engine's own speed and arithmetic are not in it. Elsewhere these tests run when the checkpoint is in the
local Hugging Face cache (`hf download mlx-community/Qwen3.5-0.8B-4bit --revision <the record's>`), and are
skipped when it is not.
The runner is a virtual machine with no Neural Engine: the three tests that expect Core ML to plan on one, and
the one that expects TF32 to change a GPU matmul, are skipped there with the reason, by two more rules in the
root `conftest.py`, and run on any Mac that has the hardware. The test that hands a back-end package straight
to Core ML is skipped there too: Core ML ends the process in it on the runner at 27.0.1 as well.
A skipped test checks nothing, so `tools/check_skips.py` compares the skips of each test run with
`.github/expected-skips.toml`: a test that newly skips there, or a count that changes, fails the job until that
file records it.
CI also reads every commit of the branch (`tools/check_commit_emails.py`): an author or committer address that is
not a GitHub noreply address fails the run, as a merge made on github.com from an account that does not keep its
address private leaves one. The check reports it; only that account setting prevents it. A job that fails keeps
its test reports as an artifact of the run for two weeks.

### Convert and run

From a checkpoint to generated text, on a machine that can run a bundle. The checkpoint is a directory or a
Hugging Face repository already in the local cache; `soliton models` lists what each model package supports.

```sh
. .venv/bin/activate
soliton models                                              # the model packages and what each supports
soliton convert mlx-community/Qwen3.5-0.8B-4bit --mode exact -o out/qwen3.5-0.8b.soliton
soliton verify out/qwen3.5-0.8b.soliton                     # manifest, content hash and paths
soliton inspect out/qwen3.5-0.8b.soliton                    # model, functions, states, step programs
soliton run out/qwen3.5-0.8b.soliton --prompt "The Neural Engine is" --max-tokens 32
```

`soliton convert` needs `make build` first: it plans every function's placement through the bench driver.
`soliton <command> --help` describes every option.

### Gemma 4 E2B from Google's files

Google trained Gemma 4 E2B for mobile in 2, 4 and 8 bits, with a drafter to match, and publishes it in formats that
`soliton convert` does not read. `python -m soliton.models.gemma4.mobile` writes them as MLX checkpoints, each weight
with the code and the scale it was trained with; nothing is quantized again. Only the picture encoder's last projection,
which Google stores in float32, is rounded, to bfloat16 like the rest of the encoder. All the sources are public:

| Source, at a pinned revision | What is used | Size | License |
|---|---|---|---|
| [`google/gemma-4-E2B-it-qat-mobile-ct`](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-ct) at `594b1c79` | the text model and the picture encoder | 2.7 GB | Apache-2.0 |
| [`litert-community/gemma-4-E2B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) at `c6a1202a` | the drafter in `gemma-4-E2B-it_coreai_4k.litertlm` | 3.2 GB | Apache-2.0 |
| [`google/gemma-4-E2B-it-assistant`](https://huggingface.co/google/gemma-4-E2B-it-assistant) at `2d874ef7` | `config.json`, which describes the drafter | 3 kB | Apache-2.0 |
| [`coreai-core`](https://pypi.org/project/coreai-core/) 1.0.0, Apple's Python package of Core AI | reads the drafter's program | | BSD-3-Clause |

Download them:

```sh
. .venv/bin/activate
pip install coreai-core==1.0.0                              # only the drafter needs it
hf download google/gemma-4-E2B-it-qat-mobile-ct --revision 594b1c7919e98f8275aefdc844c306d709e61727 \
    --local-dir out/google/mobile
hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it_coreai_4k.litertlm \
    --revision c6a1202a829ddd234650c1adaebfa7215c935c8b --local-dir out/google/litert
hf download google/gemma-4-E2B-it-assistant config.json --revision 2d874ef7d29f9a30599a1e4b3c1cbc9595f005df \
    --local-dir out/google/assistant
```

Write the three checkpoints (2.5 GB), then convert them into one bundle (3.6 GB, of which 1.0 GB are the weights):

```sh
python -m soliton.models.gemma4.mobile text out/google/mobile -o out/e2b/text
python -m soliton.models.gemma4.mobile vision out/google/mobile -o out/e2b/vision
python -m soliton.models.gemma4.mobile assistant out/google/litert/gemma-4-E2B-it_coreai_4k.litertlm \
    --config out/google/assistant/config.json -o out/e2b/assistant
soliton convert out/e2b/text --component vision=out/e2b/vision --component assistant=out/e2b/assistant \
    --mode lut4-g16-pc --periods 4 --join-caches --verify-rows 4 --buckets 2048 -o out/gemma-4-e2b.soliton
```

`--buckets 2048` gives the bundle room for 2,048 tokens of prompt and answer, and `--verify-rows 4` for three drafts a
step. The picture encoder and the drafter are optional: leave out a `--component` to convert without it. A bundle made
from these files is a changed form of Google's models, so their license's terms go with it.

The files take 12 GB of disk in all: the downloads 5.9 GB, the checkpoints and the bundle the rest. The conversion's
workspace under `work/` adds little, since it shares its large files with the bundle. Have more than that free: the
conversion also writes temporary files, whose size has not been measured.

## Releases

A release is the runtime library alone, for a program that runs bundles without building Soliton: `libsoliton.dylib`
(Apple silicon, macOS 15.0 or later), its C header and the licenses, in one archive, with the debug symbols beside it.
It holds no compiler and no converted model. A bundle names the macOS it needs itself, today 27.0.1 or later.

Three numbers say what fits together. `release.json` in the archive holds them:

| Number | Where | It rises when |
|---|---|---|
| version, `0.x.y` | the tag, and the library's own version (`otool -L`) | every release. `x` rises when the ABI or the bundle format does, or when a call behaves differently; `y` for anything else |
| C ABI | `soliton_abi_version()`, `SOLITON_ABI_VERSION` | the interface grows. Earlier calls, option fields and status codes keep working, so a program built against an older header runs on a newer library |
| bundle format | `format_version` in a bundle's manifest | an older library could read the bundle wrongly. A library reads the format it names and refuses any other; it also refuses, by name, a step or a field it does not know, at the same number |

The archive's C interface is what `soliton.h` declares. The library also exports Swift symbols, which are not a part
of it and may change in any release.

A release stays marked as a pre-release until the published file has run on a Mac with a Neural Engine: the machine
that builds and tests it has none. A published file is never replaced; a fix is a new version.

`make release VERSION=0.1.0` builds the files into `out/release/0.1.0/` and checks them (`tools/build_release.py`
lists the checks), and publishes nothing. `.github/workflows/release.yml` does the same on GitHub: started by hand it
is a dry run that keeps the files with the run, and a `v0.1.0` tag on `main` also makes a draft pre-release, which a
maintainer publishes. The files of a tag carry a build attestation, which the release's notes say how to check.

## License

Soliton is licensed under the Apache License, Version 2.0: see `LICENSE` and `NOTICE`.
`THIRD_PARTY_NOTICES.md` lists the third-party material in this repository (the MTP head, the picture encoder and
the drafter that follow mlx-vlm's, four Qwen model configurations, and the Python 3.13.7 texts that `soliton eval`
reads) with its licenses.

## Acknowledgments

Soliton builds on [MLX](https://github.com/ml-explore/mlx) and
[mlx-lm](https://github.com/ml-explore/mlx-lm), whose model definitions it traces and whose results it is
judged against; on [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), whose MTP drafter its speculative decoding
follows; on [coremltools](https://github.com/apple/coremltools), its back end's emitter; and on the
[Qwen](https://huggingface.co/Qwen) models and their mlx-community conversions.
[oMLX](https://github.com/jundot/omlx), an MLX inference server for Apple silicon, is related work on
serving these models on a Mac.
