#!/usr/bin/env python3
"""Fail when a protected file changed without maintainer approval (standard library only).

Protected: the task contracts (`tasks/**`), the evaluation oracles (`harness/soliton_harness/eval/**`),
the speculative exactness oracle's input schema with its fixtures and the oracle's fixture tests (the
streams it judges, and the cases that pin its verdicts), the other code and data that decide a verdict
(the placement verdict in `placement/evidence.py`, the verdict statistics in `stats.py`, the workloads
with their noise floors in `workloads.py`, and the benchmark matrices in `harness/matrices/`), the
evaluation report's schema with its fixtures, the tests that pin the evaluation's metrics, oracles,
references and bundle runs, and this check. `tools/trust-policy.lock` records the SHA-256 of every
protected file; an added, removed or modified file fails the check. A maintainer approves a change by
re-recording the hashes with --approve, which shows in review as a change to the lock. The lock guards
files, not a running process: code outside it that an oracle's process imports could still change what
runs, so review watches what protected code imports.

usage:
  python3 tools/check_trust_policy.py [--root DIR]
  python3 tools/check_trust_policy.py --approve --maintainer NAME [--root DIR]
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys

PROTECTED_DIRS = ("tasks", "harness/soliton_harness/eval", "harness/matrices", "tests/harness/fixtures/speculative",
                  "schemas/fixtures/valid/soliton-token-streams", "schemas/fixtures/invalid/soliton-token-streams",
                  "schemas/fixtures/valid/soliton-eval-report", "schemas/fixtures/invalid/soliton-eval-report")
PROTECTED_FILES = ("tools/check_trust_policy.py", "schemas/soliton-token-streams.v1.schema.json",
                   "schemas/soliton-eval-report.v1.schema.json",
                   "harness/soliton_harness/placement/evidence.py", "harness/soliton_harness/stats.py",
                   "harness/soliton_harness/workloads.py",
                   "tests/harness/test_eval_speculative.py", "tests/harness/test_eval_metrics.py",
                   "tests/harness/test_eval_oracles.py", "tests/harness/test_eval_refs.py",
                   "tests/harness/test_eval_bundle.py")
LOCK = "tools/trust-policy.lock"
IGNORED_PARTS = {"__pycache__", ".DS_Store"}
RULE = "implementers never edit task contracts, oracle code or gate thresholds"


def protected(root):
    files = [root / f for f in PROTECTED_FILES if (root / f).is_file()]
    for d in PROTECTED_DIRS:
        if (root / d).is_dir():
            files += [p for p in (root / d).rglob("*") if p.is_file() and p.suffix != ".pyc"
                      and not IGNORED_PARTS & set(p.relative_to(root).parts)]
    return {p.relative_to(root).as_posix(): "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def changes(old, new):
    out = []
    for path in sorted(set(old) | set(new)):
        if path not in new:
            out.append(f"{path}: protected file removed")
        elif path not in old:
            out.append(f"{path}: protected file added")
        elif old[path] != new[path]:
            out.append(f"{path}: protected file modified")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    ap.add_argument("--approve", action="store_true", help="record the current protected files (maintainers only)")
    ap.add_argument("--maintainer", help="who approves; required with --approve")
    args = ap.parse_args()
    root = args.root.resolve()
    lock_path, current = root / LOCK, protected(root)
    previous = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None

    if args.approve:
        if not args.maintainer:
            ap.error("--approve needs --maintainer NAME")
        approved = changes(previous["files"] if previous else {}, current)
        lock = {"format": "soliton-trust-lock", "format_version": 1, "approved_by": args.maintainer,
                "approved_on": datetime.date.today().isoformat(), "files": current}
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        print(f"recorded {len(current)} protected files in {LOCK}; approved {len(approved)} changes as "
              f"{args.maintainer}")
        for c in approved:
            print("  ", c)
        return 0

    if previous is None:
        print(f"error: {LOCK} is missing. Fix: a maintainer records the protected files with --approve")
        return 1
    found = changes(previous["files"], current)
    for c in found:
        print(f"error: {c} ({RULE}). Fix: restore it, or ask a maintainer to approve the change with "
              "`python3 tools/check_trust_policy.py --approve --maintainer NAME`")
    print(f"checked {len(current)} protected files against {LOCK} (approved by {previous['approved_by']} on "
          f"{previous['approved_on']}): {len(found)} unapproved changes")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
