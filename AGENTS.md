# Rules for contributors and coding agents

One line per rule; each names what enforces it. Rules marked `Unenforced` hold by review until a check
exists. Design documents and the knowledge base live in `knowledge/`, a local folder that is never
committed; paths below that start with `knowledge/` exist only in a full working copy.

## Repository scope
- Commit code, schemas, tests, tools and task contracts only; never commit anything under `knowledge/`. — `.gitignore` + `.githooks/pre-commit`
- Author and commit with a GitHub noreply address; no other address enters the history. — `tools/check_commit_emails.py` (CI, on every commit of the branch)

## Interfaces and names
- Use documented, public interfaces only: no code loaded dynamically or looked up by string, no symbols bound by name, no underscore-prefixed members of third-party packages, and no frameworks, headers or build flags the SDK does not provide. — `tools/check_interfaces.py` (sources; `--binaries` on build products) + review checklist
- Record every environment variable, settings key and entitlement the code uses in `tools/interfaces-allowlist.toml`, with where it is documented. — `tools/check_interfaces.py`
- Never write a denylisted term, in code or in documents; the denylist lives outside the working copy. — `tools/check_names.py --denylist <file>` (also run by the pre-commit hook when configured)
- Tag every technical claim in `knowledge/docs/` and `knowledge/kb/` with `[S:id]`, `[E:EXP-NNNN]` or `[H]`, and register new sources in `knowledge/kb/SOURCES.md`. — review checklist; `knowledge/tools/check_docs.py` checks that every tag resolves

## Correctness and measurement
- Never edit `tasks/**`, oracle code or gate thresholds as an implementer. — `tools/check_trust_policy.py` against the hash lock `tools/trust-policy.lock`, which only a maintainer re-approves (`--approve`)
- Headline numbers come only from the harness (`soliton bench`, `soliton eval`), never from ad-hoc runs. — review checklist (Unenforced)
- Every "runs on the Neural Engine" claim carries the placement verdict of the exact artifact and the evidence levels it reached. — `soliton placement` computes the verdict from evidence records; `soliton bench` and `soliton report` will label every result with it
- Keep every benchmark sample; no re-running for a better result. — `soliton bench` stores all runs; verdicts use all samples
- Never edit a device profile by hand; regenerate it with `soliton probe`. — each profile records the hash of the raw samples behind every probe (Unenforced: no verifier yet)
- Never edit or delete a run in a results store; record a new run instead. — `soliton_harness.store` writes each run once, and `soliton store merge` refuses differing copies
- Declare an experiment's success bar (`minimum_ratio` or threshold) before running it. — run plans and experiment records record it first (Unenforced for experiments)
- Profiled runs are diagnostic; never score a run that had Instruments or `powermetrics` attached unless the workload is an energy study. — `soliton bench` marks such runs `diagnostic`
- fp32 references run with TF32 disabled or on the CPU. — reference-cache keys record the setting; `soliton eval` refuses others

## Code structure
- Respect the dependency rules between trees and modules (`knowledge/docs/architecture/components.md`); the harness never imports the compiler. — `tools/check_imports.py`
- Give every new Python module a dependency rule, in `tools/check_imports.py` and the architecture documents, before writing it. — `tools/check_imports.py`
- Model-specific code lives only in `compiler/soliton/models/<family>/`; the runtime, passes and back ends stay model-agnostic. — `tools/check_imports.py` module rules + review
- Every authoring override and composite marker ships a parity test against the stock MLX code, and every guard a failing-config test. — `tools/check_models.py`
- Every model package ships tiny-config conformance tests (author → trace → lower → fp32 CPU run vs MLX). — planned `tools/check_models.py` (once trace and lower exist)
- Every IR pass ships an equivalence test against the reference interpreter. — planned `tests/passes/` coverage check
- No run-time op between a compressed constant and its consumer. — IR verifier
- No fp32 or bool values and no integer arithmetic inside Neural Engine regions; integers appear only as compressed-constant data. — IR verifier
- Split a function into more segments when it is too big or compiles too slowly, at block boundaries first, and report the added call overhead. — partitioner + review
- Record a change of what a real checkpoint's lowered programs cost (a step's calls, the ops of each kind, the weights in each encoding) in `tests/checkpoints/`, in the same change. — `tests/checkpoints` (CI, on the checkpoint it downloads)
- Every bug fix adds a regression test that fails at the merge base. — review checklist (Unenforced)
- Every schema change ships valid and invalid fixtures, each invalid one with the error it must raise; definitions shared by several schemas stay identical. — `tests/schemas/test_schemas.py`

## Knowledge (local)
- Keep KB pages to one topic and under about 400 lines, with the status table and standard sections. — `knowledge/tools/check_docs.py` checks the status table, the Sources section and the length; the rest by review
- Record design changes as new entries in `knowledge/docs/design/decisions.md`; never rewrite an accepted decision, supersede it. — review checklist (Unenforced)
