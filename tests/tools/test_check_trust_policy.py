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


def test_the_speculative_oracles_schema_and_fixture_tests_are_protected(tool, tree):
    """The speculative exactness oracle's input schema and its fixtures, the oracle's fixture tests and their
    fixtures are locked with the oracle code; the other schemas, fixtures and tests are not."""
    protected = ("schemas/soliton-token-streams.v1.schema.json", "tests/harness/test_eval_speculative.py",
                 "tests/harness/fixtures/speculative/plain-decode.json",
                 "schemas/fixtures/valid/soliton-token-streams/given-prompts.json",
                 "schemas/fixtures/invalid/soliton-token-streams/expected.json")
    others = ("schemas/soliton-record.v1.schema.json", "tests/harness/test_bench.py",
              "tests/harness/fixtures/placement/calls.json", "schemas/fixtures/valid/soliton-record/run.jsonl")
    root = tree({**{path: "{}\n" for path in protected + others}, "tools/.keep": ""})
    code, out = tool("check_trust_policy.py", "--root", root, "--approve", "--maintainer", "tester")
    assert code == 0 and "recorded 5 protected files" in out, out
    for path in protected + others:
        (root / path).write_text("{\"easier\": true}\n")
    (root / "tests/harness/fixtures/speculative/another-case.json").write_text("{}\n")
    code, out = tool("check_trust_policy.py", "--root", root)
    assert code == 1
    assert all(f"{path}: protected file modified" in out for path in protected)
    assert "tests/harness/fixtures/speculative/another-case.json: protected file added" in out
    assert not any(path in out for path in others)
