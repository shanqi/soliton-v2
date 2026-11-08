"""tools/check_names.py: denylisted terms, reported by place and never by term."""


def test_denylist_inside_the_working_copy_is_refused(tool, tree):
    root = tree({"README.md": "hello\n", "deny.txt": "zebraquartz\n"})
    code, out = tool("check_names.py", "--root", root, "--denylist", root / "deny.txt")
    assert code == 1
    assert "the denylist must live outside the working copy" in out


def test_hits_are_reported_by_place_not_term(tool, tree, tmp_path):
    root = tree({"docs/a.md": "fine\nmentions ZebraQuartz here\n", "b.py": "x = 1\n"})
    deny = tmp_path / "deny.txt"
    deny.write_text("# comment lines are ignored\n\nzebraquartz\n")
    code, out = tool("check_names.py", "--root", root, "--denylist", deny)
    assert code == 1
    assert "docs/a.md:2: denylisted term" in out
    assert "zebraquartz" not in out.lower()
    assert "2 files: 1 denylisted terms" in out


def test_stdin_checks_only_the_listed_paths(tool, tree, tmp_path):
    root = tree({"a.md": "zebraquartz\n", "b.md": "clean\n"})
    deny = tmp_path / "deny.txt"
    deny.write_text("zebraquartz\n")
    code, out = tool("check_names.py", "--root", root, "--denylist", deny, "--stdin", stdin="b.md\n")
    assert code == 0, out
    code, out = tool("check_names.py", "--root", root, "--denylist", deny, "--stdin", stdin="a.md\n")
    assert code == 1


def test_environments_and_build_products_are_skipped(tool, tree, tmp_path):
    root = tree({".venv/lib/site.py": "zebraquartz\n", "runtime/.build/out.txt": "zebraquartz\n", "a.md": "clean\n",
                 "harness/results/runs/r/traces/run.trace/data.txt": "zebraquartz\n"})
    deny = tmp_path / "deny.txt"
    deny.write_text("zebraquartz\n")
    code, out = tool("check_names.py", "--root", root, "--denylist", deny)
    assert code == 0, out


def test_a_bundle_s_tokenizer_is_skipped_but_the_rest_of_the_bundle_is_not(tool, tree, tmp_path):
    """A Soliton bundle (out/<name>.soliton, where the M1 contract's ladder checks write it) holds its checkpoint's
    tokenizer, whose vocabulary is third-party text: skipped. Its manifest, provenance and reports are the project's
    output, and a JSON file of the project's own is checked as ever."""
    root = tree({"out/q.soliton/tokenizer/tokenizer.json": '{"vocab": {"zebraquartz": 1}}\n',
                 "out/q.soliton/manifest.json": '{"format": "soliton-bundle"}\n', "schemas/x.json": '{"a": 1}\n'})
    deny = tmp_path / "deny.txt"
    deny.write_text("zebraquartz\n")
    code, out = tool("check_names.py", "--root", root, "--denylist", deny)
    assert code == 0, out
    for path in ("out/q.soliton/manifest.json", "schemas/x.json"):
        (root / path).write_text('{"zebraquartz": 1}\n')
        code, out = tool("check_names.py", "--root", root, "--denylist", deny)
        assert code == 1 and f"{path}:1" in out
        (root / path).write_text('{"a": 1}\n')
