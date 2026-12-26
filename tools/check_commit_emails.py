#!/usr/bin/env python3
"""Fail when a commit carries an address that is not a GitHub noreply address (standard library only).

A commit's author and committer addresses are published with it, and stay in the history of every clone. This
repository's commits carry noreply addresses only: `<id>+<login>@users.noreply.github.com` (or the older
`<login>@users.noreply.github.com`), and `noreply@github.com`, which GitHub signs its own commits with. Any other
address fails the check, on every commit that can be reached from the revisions given (HEAD when none is).

A merge made on github.com can rewrite commits with the account's primary address as their committer, when the
account does not keep its address private; the commits then arrive on the branch without passing through a clone.
This check finds them on the branch's next run. It cannot take them back: only the account's setting keeps them from
being made.

The report names each commit and which of its two addresses is wrong, never the address: a log that printed it
would publish it once more. A shallow clone fails the check, since the commits it left out cannot be read.

usage: python3 tools/check_commit_emails.py [--root DIR] [REVISION ...]
"""
import argparse
import pathlib
import re
import subprocess
import sys

NOREPLY = re.compile(r"(?:\d+\+)?[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\[bot\])?@users\.noreply\.github\.com")
GITHUB = "noreply@github.com"
SEPARATOR = "\x1f"
FIX = ("rewrite the commit with a noreply address (git config user.email, then git commit --amend --reset-author or "
       "a rebase) before it reaches a shared branch")


class GitError(RuntimeError):
    """A git command that did not answer."""


def allowed(address):
    return address == GITHUB or NOREPLY.fullmatch(address) is not None


def git(root, *argv):
    try:
        proc = subprocess.run(["git", "-C", str(root), *argv], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitError(f"git {' '.join(argv)}: {exc}") from exc
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(argv)}: {proc.stderr.strip() or f'exit status {proc.returncode}'}")
    return proc.stdout


def commits(root, revisions):
    """[(hash, author address, committer address)] of every commit reachable from the revisions."""
    if git(root, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise GitError("the clone is shallow, so its older commits cannot be read: fetch the whole history "
                       "(git fetch --unshallow; in a workflow, actions/checkout with fetch-depth: 0)")
    out = git(root, "log", f"--format=%H{SEPARATOR}%ae{SEPARATOR}%ce", "--end-of-options", *revisions)
    return [tuple(line.split(SEPARATOR)) for line in out.splitlines() if line]


def violations(found):
    """One line per address that is not a noreply address, naming its commit and its role."""
    out = []
    for commit, author, committer in found:
        for role, address in (("author", author), ("committer", committer)):
            if not allowed(address):
                out.append(f"{commit[:12]}: the {role}'s address is not a GitHub noreply address")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument("revisions", nargs="*", metavar="REVISION", help="check every commit reachable from these "
                        "(default: HEAD)")
    args = parser.parse_args(argv)
    try:
        found = commits(args.root, args.revisions or ["HEAD"])
    except GitError as exc:
        print(f"check_commit_emails: {exc}", file=sys.stderr)
        return 2
    if not found:
        print("check_commit_emails: no commit to check", file=sys.stderr)
        return 2
    wrong = violations(found)
    for line in wrong:
        print(f"check_commit_emails: {line}", file=sys.stderr)
    if wrong:
        print(f"check_commit_emails: {len(wrong)} address(es) on {len({line.split(':')[0] for line in wrong})} of "
              f"{len(found)} commits. Fix: {FIX}", file=sys.stderr)
        return 1
    print(f"check_commit_emails: {len(found)} commits, every author and committer address a GitHub noreply address")
    return 0


if __name__ == "__main__":
    sys.exit(main())
