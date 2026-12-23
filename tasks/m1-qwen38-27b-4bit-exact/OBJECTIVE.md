# M1: Qwen3.8-27B, `exact` 4-bit, on the Neural Engine

> **Status: draft.** Values marked *(frozen at M0 exit)* are set from the M0 experiments
> (`knowledge/docs/plan/roadmap.md`) and then become immutable for implementers.

## Objective

Build, from the MLX 4-bit checkpoint `mlx-community/Qwen3.8-27B-4bit`, a Soliton bundle that runs the
text model with the checkpoint's **exact** weights entirely on the Neural Engine of the reference
machine (Apple M5, 24 GB, macOS 27.0.1 or later), and prove it: placement verdict `ne_verified` for every
function, same-weights parity against MLX in reference mode, and harness measurements against MLX on
the GPU. The plan is `knowledge/docs/01-first-target.md`.

## Sources and code

- **Allowed:** MLX, mlx-lm, coremltools and the system frameworks at the pinned versions, through their
  documented public interfaces (`tools/check_interfaces.py`); the knowledge base and its experiment scripts.
- **Disallowed:** undocumented or private interfaces; re-implementing the model outside its MLX
  definition; model-specific code outside `compiler/soliton/models/qwen3_5/`; editing this directory.

## Scope (paths implementers may edit)

`compiler/`, `runtime/`, `harness/`, `schemas/`, `tests/`, `tools/` (except trust-policy files);
locally, `knowledge/kb/` for new pages and experiment records only (never committed).

## Workload (implementers may not change it)

| Item | Value |
|---|---|
| Checkpoint | `mlx-community/Qwen3.8-27B-4bit` at the revision in `reference/meta.json` |
| Fidelity mode | `exact` |
| Capacity bucket | T = 8192 |
| Bring-up rungs (must pass first) | tiny random `qwen3_5`; Qwen3.5-0.8B 4-bit; Qwen3.5-9B 4-bit |
| Bench workloads | W1 (512 / 1024, 5 trials), W2 (4096 / 128), W3 (prompts {64, 512, 2048} × generate {128, 512}), W6 (≈ 8,000 / 128) |
| Baseline engine | `mlx/gpu`: stock mlx-lm with the same checkpoint and identical prompt tokens, interleaved |
| Reference | the same checkpoint in MLX reference mode (fp32 activations, `MLX_ENABLE_TF32=0`), cached by `soliton eval refs` |

## Correctness (any failing check invalidates the round)

| Check | Gate |
|---|---|
| Placement | every function `ne_verified` (L1: 100% planned Neural Engine by cost; L2: one labeled interval per call, Neural Engine share ≥ 95% *(frozen at M0 exit)*; CPU-only and GPU controls pass) |
| Boundary parity | worst-position cosine ≥ 0.9995 and PSNR ≥ 40 dB at every superblock boundary, the values `soliton eval` enforces (`harness/soliton_harness/eval/gates.py`) *(frozen after the 0.8B and 9B rungs)* |
| Logit parity (teacher-forced, 2,048 positions) | mean KL ≤ 1e-3; top-1 ≥ 99% with near-ties (reference margin < 1e-3) logged, not failed; p99.9 KL reported *(frozen after the 0.8B and 9B rungs)* |
| Long context | the logit gates hold in every position band up to 8,192 |
| Oracles | greedy pins (≥ 90% exact over 32 tokens; others diverge no earlier than token 8); determinism; fresh-context equivalence; chunk-seam equivalence (64-token chunks with a right-padded last chunk vs 16-token chunks vs token-by-token); turn-seam equivalence (a second turn prefilled after decoding vs the conversation prefilled at once); sentinel echo (≥ 90%); known answers (≥ 75%) |
| Numerics | no NaN or Inf at any boundary |
| Memory | peak footprint ≤ 18 GB for conversion and for running W6 |
| Determinism | identical inputs and seed give identical tokens |

## Metrics (from harness records only)

| Metric | Direction | Gate |
|---|---|---|
| decode tok/s (W1, W6) | maximize | reported with interval and verdict vs `mlx/gpu`; no floor: `exact` is the correctness milestone, and performance gates start with native 4-bit (ADR-028) |
| TTFT (W2, W3) | minimize | reported with interval and verdict vs `mlx/gpu` |
| cost-model residual per function | — | within ±20% |
| fixed call overhead share | minimize | ≤ 5% of the decode step |
| energy per token by compute unit (root-enabled energy study) | minimize | reported |
| peak footprint | minimize | ≤ 18 GB |
| cold and warm bundle load | minimize | reported |

## Candidate contract (interfaces to implement)

- Compiler CLI: `soliton author | trace | lower | package | convert | inspect`
  (`knowledge/docs/architecture/interfaces.md`).
- Bundle schema `soliton-bundle` v1 (`knowledge/docs/design/12-bundle.md`).
- Runtime C ABI as in `knowledge/docs/architecture/interfaces.md`, with the
  `autoregressive` driver and the host-op vocabulary of `knowledge/docs/design/09-partitioning.md`.
- Harness CLI: `soliton bench | placement | eval | report | probe | verify`.

## Deliverables

The bundle; its `reports/`; the harness run folders (plan, records, traces, energy); the milestone
report from `soliton report`; experiment records for anything newly learned.
