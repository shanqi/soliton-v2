"""tools/check_trust_policy.py: protected files change only with maintainer approval."""


def test_repository_matches_its_lock(tool, repo):
    code, out = tool("check_trust_policy.py", "--root", repo)
    assert code == 0, out


def test_missing_lock_fails(tool, tree):
    code, out = tool("check_trust_policy.py", "--root", tree({"tasks/m1/OBJECTIVE.md": "goal\n"}))
    assert code == 1
    assert "tools/trust-policy.lock is missing" in out


def test_changes_need_approval(tool, tree):
    root = tree({"tasks/m1/OBJECTIVE.md": "goal\n", "tasks/m1/task.toml": "[task]\n", "tools/.keep": ""})
    code, out = tool("check_trust_policy.py", "--root", root, "--approve", "--maintainer", "tester")
    assert code == 0, out
    assert tool("check_trust_policy.py", "--root", root)[0] == 0

    (root / "tasks/m1/OBJECTIVE.md").write_text("an easier goal\n")
    (root / "tasks/m1/task.toml").unlink()
    (root / "tasks/m1/objectives.toml").write_text("[metric]\n")
    (root / "harness/soliton_harness/eval").mkdir(parents=True)
    (root / "harness/soliton_harness/eval/oracles.py").write_text("PASS = True\n")
    code, out = tool("check_trust_policy.py", "--root", root)
    assert code == 1
    assert "tasks/m1/OBJECTIVE.md: protected file modified" in out
    assert "tasks/m1/task.toml: protected file removed" in out
    assert "tasks/m1/objectives.toml: protected file added" in out
    assert "harness/soliton_harness/eval/oracles.py: protected file added" in out
    assert "approved by tester" in out

    code, out = tool("check_trust_policy.py", "--root", root, "--approve", "--maintainer", "tester")
    assert code == 0 and "approved 4 changes" in out
    assert tool("check_trust_policy.py", "--root", root)[0] == 0


def test_caches_are_not_protected_files(tool, tree):
    root = tree({"harness/soliton_harness/eval/parity.py": "x = 1\n", "tools/.keep": ""})
    tool("check_trust_policy.py", "--root", root, "--approve", "--maintainer", "tester")
    cache = root / "harness/soliton_harness/eval/__pycache__"
    cache.mkdir()
    (cache / "parity.cpython-313.pyc").write_bytes(b"\0")
    code, out = tool("check_trust_policy.py", "--root", root)
    assert code == 0, out


def test_approval_needs_a_maintainer(tool, tree):
    code, out = tool("check_trust_policy.py", "--root", tree({"tasks/a.md": "x\n"}), "--approve")
    assert code == 2
    assert "--approve needs --maintainer NAME" in out
