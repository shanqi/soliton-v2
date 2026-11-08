#!/usr/bin/env python3
"""Refuse denylisted terms anywhere in the working copy (standard library only).

The denylist is one term per line (case-insensitive substring match; lines starting with # are
comments). It is held by the maintainers OUTSIDE the working copy, so the terms never enter it; the
tool refuses a denylist stored inside. Matches are reported by path and line, never by term.

usage:
  python3 tools/check_names.py --denylist FILE            # every text file, including knowledge/ if present
  git diff --cached --name-only | python3 tools/check_names.py --denylist FILE --stdin
"""
import argparse
import os
import pathlib
import sys

# Environments, build products and caches hold third-party or generated files, not the project's own text.
SKIP_DIRS = {".git", ".venv", ".venv-lock", ".build", ".swiftpm", "DerivedData", "__pycache__", ".pytest_cache",
             ".ruff_cache"}
# Recordings and compiled models: machine-generated bundles (a trace captures the whole system).
BUNDLES = (".trace", ".mlpackage", ".mlmodelc")
# A Soliton bundle's tokenizer/ is its checkpoint's, a third-party vocabulary; the rest of the bundle (its manifest,
# provenance and reports) is the project's output and is scanned.
BUNDLE_TOKENIZER = (".soliton", "tokenizer")
TEXT_SUFFIXES = {".md", ".py", ".swift", ".c", ".h", ".m", ".mm", ".toml", ".json", ".yaml", ".yml",
                 ".txt", ".plist", ".out", ".sh", ".cfg", ".ini", ""}


def candidates(root, from_stdin):
    if from_stdin:
        for line in sys.stdin:
            rel = line.strip()
            if rel:
                yield root / rel
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(BUNDLES)
                                 and not (d == BUNDLE_TOKENIZER[1] and dirpath.endswith(BUNDLE_TOKENIZER[0])))
            for name in sorted(filenames):
                yield pathlib.Path(dirpath) / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denylist", required=True, type=pathlib.Path)
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    ap.add_argument("--stdin", action="store_true", help="read paths (relative to --root) from stdin")
    args = ap.parse_args()
    root, deny = args.root.resolve(), args.denylist.resolve()
    if root == deny or root in deny.parents:
        print("error: the denylist must live outside the working copy")
        return 1
    terms = [t.strip().lower() for t in deny.read_text(encoding="utf-8").splitlines()
             if t.strip() and not t.lstrip().startswith("#")]
    hits, scanned = [], 0
    for path in candidates(root, args.stdin):
        if not path.is_file() or path.is_symlink() or path.suffix not in TEXT_SUFFIXES:
            continue
        scanned += 1
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            low = line.lower()
            if any(term in low for term in terms):
                hits.append(f"{path.relative_to(root)}:{n}: denylisted term")
    for h in hits:
        print("error:", h)
    print(f"scanned {scanned} files: {len(hits)} denylisted terms")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
