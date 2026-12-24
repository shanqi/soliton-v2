""".githooks/pre-commit: nothing under the local knowledge folder is committed."""
import os
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def commit(repo, tmp_path):
    """Stage files in a scratch repository and run the hook: commit({"path": "text"}) returns (exit code, stderr)."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):  # set when the tests run from a hook
        env.pop(name, None)
    root = tmp_path / "clone"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", root], check=True, env=env)

    def run(files):
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", "--force", "--", *files], cwd=root, check=True, env=env)
        proc = subprocess.run(["sh", repo / ".githooks" / "pre-commit"], cwd=root, env=env, capture_output=True,
                              text=True)
        return proc.returncode, proc.stderr

    return run


def test_a_commit_outside_the_knowledge_folder_passes(commit):
    code, err = commit({"README.md": "x\n", "docs/knowledge/note.md": "x\n", "knowledgeable.md": "x\n",
                        "tools/café.md": "x\n", "a b/c d.md": "x\n"})
    assert (code, err) == (0, "")


@pytest.mark.parametrize("path", ["knowledge/kb/page.md", "knowledge/café.md", "knowledge/a page with spaces.md",
                                  'knowledge/a "quoted" name.md', "knowledge/日本語/メモ.md"])
def test_a_file_in_the_knowledge_folder_is_refused_and_named_whole(commit, path):
    """Git prints a name with non-ASCII characters quoted and escaped ("knowledge/caf\\303\\251.md"), which a pattern
    anchored on `knowledge/` missed, and a name with spaces was printed one word to a line."""
    code, err = commit({"README.md": "x\n", path: "x\n"})
    assert code == 1 and "knowledge/ is local-only" in err
    listed = [line[2:] for line in err.splitlines() if line.startswith("  ")]
    assert len(listed) == 1 and "README.md" not in err
    assert listed == [path] or (listed[0].startswith('"knowledge/') and '"' in path)
