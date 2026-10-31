# Task contracts

Each directory here is a **protected task contract**: the objective, the workload, the metrics, the
oracle commands and the gates that define "done" for one milestone or work item
(`knowledge/docs/plan/engineering-method.md`). Implementers never edit
these files; changes need maintainer approval and, for gates, a decision record.

| Contract | Milestone | Status |
|---|---|---|
| [m1-qwen38-27b-4bit-exact](m1-qwen38-27b-4bit-exact/OBJECTIVE.md) | M1: Qwen3.8-27B, `exact` 4-bit, on the Neural Engine | **draft**: thresholds marked "frozen at M0 exit" are set from the M0 experiments |

Files per contract:

| File | Content |
|---|---|
| `OBJECTIVE.md` | objective; allowed and disallowed sources and code; workload; metrics; candidate contract; correctness; scope |
| `task.toml` | `check` and `measure` commands, timeouts, back end, required device |
| `objectives.toml` | metric names, directions, relative noise |
| `reference/meta.json` | pinned checkpoint, tool versions, dataset revisions |
