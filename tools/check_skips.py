#!/usr/bin/env python3
"""Fail when a test run skipped a test that is not expected to be skipped there (standard library only).

A skipped test checks nothing, and a run with more skips than the last one still passes. This check reads a
test run's JUnit reports (pytest's `--junitxml`, `swift test`'s `--xunit-output`) and compares every skip with the
ones a TOML file expects of that run on that machine:

    [[run-name]]
    reason = "needs macOS 27.0.1 to run a bundle"    # found in the skip's reason, as written
    count = 61                                       # optional: exactly this many tests skip for it
    why = "the runner's macOS is older than a bundle's minimum"

It fails when a test is skipped for a reason no entry holds, when the reason of one skip is in two entries, when an
entry's count differs from the tests skipped for it (more or fewer), when an entry matches no skip at all, and when
the reports hold no test. An expected failure (pytest's xfail) counts as a skip, by its reason. A new skip that is
right is recorded in the file, where review sees it. The check does not judge whether a reason is a good one.

usage: python3 tools/check_skips.py --expected FILE --run NAME REPORT.xml [REPORT.xml ...]
"""
import argparse
import collections
import pathlib
import sys
import tomllib
import xml.etree.ElementTree as ET

KEYS = {"reason", "count", "why"}


def expected(path, run):
    """The run's entries, or raises ValueError with what is wrong with the file."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: cannot be read: {exc}") from exc
    entries = data.get(run)
    if not isinstance(entries, list):
        raise ValueError(f"{path}: no [[{run}]] entries (the runs it holds: {', '.join(sorted(data)) or 'none'})")
    for n, entry in enumerate(entries, 1):
        where = f"{path}: [[{run}]] entry {n}"
        if not isinstance(entry, dict) or set(entry) - KEYS:
            raise ValueError(f"{where}: its keys are reason, count and why")
        if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            raise ValueError(f"{where}: needs a reason, the text to find in a skip's reason")
        if not isinstance(entry.get("why"), str) or not entry["why"].strip():
            raise ValueError(f"{where}: needs a why, what makes the skip right on this machine")
        count = entry.get("count")
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise ValueError(f"{where}: count is a whole number of tests, 1 or more")
    reasons = [entry["reason"] for entry in entries]
    if len(set(reasons)) != len(reasons):
        raise ValueError(f"{path}: [[{run}]] names one reason twice")
    return entries


def read(paths):
    """(number of tests, [(test, reason)] of the skipped ones) over the reports."""
    tests, skipped = 0, []
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as exc:
            raise ValueError(f"{path}: cannot be read: {exc}") from exc
        for case in root.iter("testcase"):
            tests += 1
            skip = case.find("skipped")
            if skip is not None:
                name = ".".join(filter(None, [case.get("classname"), case.get("name")]))
                skipped.append((name, " ".join((skip.get("message") or skip.text or "").split())))
    return tests, skipped


def compare(entries, skipped):
    """(tests by entry reason, problems)."""
    found, problems = collections.defaultdict(list), []
    for name, reason in skipped:
        holding = [entry["reason"] for entry in entries if entry["reason"] in reason]
        if len(holding) == 1:
            found[holding[0]].append(name)
        elif holding:
            problems.append(f"{name}: its reason is in {len(holding)} expected entries ({'; '.join(holding)}): "
                            f"{reason or '(none given)'}")
        else:
            problems.append(f"{name}: skipped for a reason that is not expected: {reason or '(none given)'}")
    for entry in entries:
        names, count = found[entry["reason"]], entry.get("count")
        if not names:
            problems.append(f"no test is skipped for \"{entry['reason']}\" any more: remove the entry")
        elif count is not None and len(names) != count:
            problems.append(f"{len(names)} tests are skipped for \"{entry['reason']}\", and {count} are expected:\n"
                            + "\n".join(f"    {name}" for name in sorted(names)))
    return found, problems


def main():
    ap = argparse.ArgumentParser(usage="%(prog)s --expected FILE --run NAME REPORT.xml [REPORT.xml ...]")
    ap.add_argument("--expected", required=True, type=pathlib.Path, help="the TOML file of expected skips")
    ap.add_argument("--run", required=True, help="which of the file's runs these reports are")
    ap.add_argument("reports", nargs="+", type=pathlib.Path, metavar="REPORT.xml")
    args = ap.parse_args()
    try:
        entries = expected(args.expected, args.run)
        tests, skipped = read(args.reports)
    except ValueError as exc:
        print(f"check_skips: {exc}", file=sys.stderr)
        return 2
    found, problems = compare(entries, skipped)
    if not tests:
        problems.append("the reports hold no test")

    print(f"check_skips: {args.run}: {tests} tests, {len(skipped)} skipped")
    for entry in entries:
        if found[entry["reason"]]:
            print(f"{len(found[entry['reason']]):6d}  {entry['reason']} ({entry['why']})")
    for problem in problems:
        print(f"check_skips: {problem}", file=sys.stderr)
    if problems:
        print(f"check_skips: {len(problems)} problem(s). Make the test run, or, when the skip is right on this "
              f"machine, record it in {args.expected} under [[{args.run}]]", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
