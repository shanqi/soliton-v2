"""tools/check_commit_emails.py: every commit's author and committer address is a GitHub noreply address."""
import os
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

MINE = "1234567+someone@users.noreply.github.com"
PERSONAL = "someone@example.org"


@pytest.fixture
def env():
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):  # set when the tests run from a hook
        env.pop(name, None)
    return env


@pytest.fixture
def history(tmp_path, env):
    """A scratch repository: history((author address, committer address), ...) commits one commit per pair and
    returns its root."""
    root = tmp_path / "clone"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", "--initial-branch", "main", root], check=True, env=env)

    def commit(*pairs):
        for author, committer in pairs:
            who = {"GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": author, "GIT_COMMITTER_NAME": "c",
                   "GIT_COMMITTER_EMAIL": committer}
            subprocess.run(["git", "commit", "--quiet", "--allow-empty", "-m", "a commit"], cwd=root, check=True,
                           env={**env, **who})
        return root

    return commit


@pytest.fixture
def check(repo, env):
    def run(root, *revisions):
        proc = subprocess.run([sys.executable, str(repo / "tools" / "check_commit_emails.py"), "--root", str(root),
                               *revisions], capture_output=True, text=True, env=env)
        return proc.returncode, proc.stdout + proc.stderr

    return run


def head(root, env, revision="HEAD"):
    return subprocess.run(["git", "rev-parse", revision], cwd=root, check=True, env=env, capture_output=True,
                          text=True).stdout.strip()


def test_noreply_addresses_pass_and_the_commits_are_counted(history, check):
    root = history((MINE, MINE), ("someone@users.noreply.github.com", "noreply@github.com"),
                   ("41898282+github-actions[bot]@users.noreply.github.com", MINE))
    code, out = check(root)
    assert code == 0, out
    assert "3 commits, every author and committer address a GitHub noreply address" in out


@pytest.mark.parametrize("author, committer, role", [(PERSONAL, MINE, "author"), (MINE, PERSONAL, "committer")])
def test_another_address_fails_and_is_not_printed(history, check, env, author, committer, role):
    """The committer alone is what a merge on github.com rewrites. The report names the commit and the role; it
    never repeats the address."""
    root = history((MINE, MINE), (author, committer))
    code, out = check(root)
    assert code == 1, out
    assert f"{head(root, env)[:12]}: the {role}'s address is not a GitHub noreply address" in out
    assert "1 address(es) on 1 of 2 commits" in out
    assert PERSONAL not in out and "example.org" not in out


def test_both_addresses_of_one_commit_are_reported(history, check):
    code, out = check(history((PERSONAL, PERSONAL)))
    assert code == 1
    assert "the author's address" in out and "the committer's address" in out
    assert "2 address(es) on 1 of 1 commits" in out


def test_an_older_commit_is_found_under_newer_ones(history, check, env):
    root = history((MINE, PERSONAL))
    old = head(root, env)
    history((MINE, MINE), (MINE, MINE))
    code, out = check(root)
    assert code == 1 and f"{old[:12]}: the committer's address" in out
    assert "on 1 of 3 commits" in out


def test_the_revisions_given_are_the_ones_checked(history, check, env):
    """HEAD when none is given; a branch HEAD does not hold is checked only when named."""
    root = history((MINE, MINE))
    subprocess.run(["git", "switch", "--quiet", "-c", "side"], cwd=root, check=True, env=env)
    history((PERSONAL, MINE))
    subprocess.run(["git", "switch", "--quiet", "main"], cwd=root, check=True, env=env)
    assert check(root)[0] == 0
    assert check(root, "main")[0] == 0
    code, out = check(root, "side")
    assert code == 1 and "the author's address" in out
    assert check(root, "main", "side")[0] == 1


@pytest.mark.parametrize("address", [
    "someone@users.noreply.github.com.example.org",       # a noreply address as a prefix of another domain
    "noreply@github.com.example.org",
    "someone@noreply.github.com",
    "someone@github.com",
    "some one@users.noreply.github.com",
    "x+someone@users.noreply.github.com",                 # the part before + is the account's number
    "-someone@users.noreply.github.com",
])
def test_an_address_that_only_looks_like_a_noreply_address_fails(history, check, address):
    code, out = check(history((address, MINE)))
    assert code == 1, out
    assert "the author's address is not a GitHub noreply address" in out


def test_a_shallow_clone_is_refused(history, check, tmp_path, env):
    """Its older commits cannot be read, so a pass would say nothing of them."""
    root = history((PERSONAL, MINE), (MINE, MINE))
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", root.as_uri(), shallow], check=True, env=env)
    code, out = check(shallow)
    assert code == 2 and "the clone is shallow" in out and "fetch-depth: 0" in out


def test_a_folder_that_is_no_repository_and_a_revision_it_does_not_have_are_errors(history, check, tmp_path):
    code, out = check(tmp_path)
    assert code == 2 and "check_commit_emails: git " in out
    code, out = check(history((MINE, MINE)), "no-such-branch")
    assert code == 2 and "no-such-branch" in out


def test_a_revision_is_never_read_as_an_option(history, check):
    code, out = check(history((MINE, MINE)), "--all")
    assert code == 2, out

