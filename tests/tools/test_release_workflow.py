""".github/workflows/release.yml: a release is built and tested by a job that can only read the repository, and written,
as a draft, by one that runs none of its code. The steps that refuse a release are run here, as GitHub runs them."""
import io
import json
import os
import pathlib
import re
import subprocess
import tarfile

import pytest
import yaml

WORKFLOWS = pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows"
TAG_ONLY = "${{ github.event_name == 'push' }}"        # the only push that starts the workflow is a tag's


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))


def steps(workflow, job):
    return workflow["jobs"][job]["steps"]


def step(workflow, job, text):
    """The one step of a job whose name, action or command holds `text`."""
    (found,) = [s for s in steps(workflow, job) if text in f"{s.get('name')}\n{s.get('uses')}\n{s.get('run')}"]
    return found


def position(workflow, job, text):
    return steps(workflow, job).index(step(workflow, job, text))


@pytest.fixture
def execute(tmp_path):
    """execute(step, cwd, name=value, ...) runs a step's commands as GitHub's `shell: bash` does; returns (exit code,
    combined output). `gh` and `python` are stood in for by scripts that record their arguments, one a line."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    for name in ("gh", "python"):
        (bin_dir / name).write_text(f'#!/bin/bash\nprintf "%s\\n" {name} "$@" >> "{calls}"\n'
                                    f'exit "${{{name.upper()}_EXIT:-0}}"\n')
        (bin_dir / name).chmod(0o755)

    def run(step, cwd, **env):
        calls.write_text("")
        outside = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GH_", "GITHUB_"))}
        proc = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", step["run"]], cwd=cwd,
                              env={**outside, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **env},
                              capture_output=True, text=True)
        run.calls = calls.read_text().splitlines()
        return proc.returncode, proc.stdout + proc.stderr

    return run


# ---------------------------------------------------------------------------------------------- rights


def test_it_starts_by_hand_or_by_a_version_tag_only(workflow):
    starts = workflow[True]                                    # yaml reads the key `on` as True
    assert starts["push"] == {"tags": ["v*"]} and set(starts) == {"push", "workflow_dispatch"}
    assert set(starts["workflow_dispatch"]["inputs"]) == {"version"}
    assert starts["workflow_dispatch"]["inputs"]["version"]["required"] is True
    assert workflow["concurrency"]["cancel-in-progress"] is False


def test_only_a_tags_draft_job_can_write(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"build", "draft"}
    build, draft = workflow["jobs"]["build"], workflow["jobs"]["draft"]
    assert "permissions" not in build and "if" not in build
    assert draft["permissions"] == {"contents": "write", "id-token": "write", "attestations": "write"}
    assert draft["if"] == TAG_ONLY and draft["needs"] == "build"


def test_the_job_that_can_write_runs_no_code_of_the_repository(workflow):
    """It has no checkout, and its commands name nothing the build could have put there but data."""
    assert [s["uses"] for s in steps(workflow, "draft") if "uses" in s] == ["actions/download-artifact@v8",
                                                                            "actions/attest@v4"]
    commands = "\n".join(s.get("run", "") for s in steps(workflow, "draft"))
    assert not re.search(r"\b(python3?|make|swift|bash|sh|git)\b|\./", commands)


def test_the_token_reaches_only_the_steps_that_call_github(workflow):
    text = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert "secrets." not in text
    for job in workflow["jobs"]:
        assert "env" not in workflow["jobs"][job]
        for s in steps(workflow, job):
            assert ("GH_TOKEN" in s.get("env", {})) == ("gh release" in s.get("run", "")), s
            assert "${{" not in s.get("run", ""), s            # an expression in a command is text put into a script


def test_the_jobs_are_built_as_cis_are(workflow):
    ci = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    build = workflow["jobs"]["build"]
    assert build["runs-on"] == ci["jobs"]["swift"]["runs-on"] and workflow["defaults"] == ci["defaults"]
    checkout = build["steps"][0]
    assert checkout["uses"] in [s.get("uses") for s in ci["jobs"]["swift"]["steps"]]
    assert checkout["with"] == {"persist-credentials": False, "fetch-depth": 0}
    for name, job in workflow["jobs"].items():
        assert isinstance(job.get("timeout-minutes"), int), name
        for s in job["steps"]:
            assert s.get("uses", "actions/").startswith("actions/"), s          # GitHub's own actions only


# ---------------------------------------------------------------------------------------------- the build job


def test_the_build_is_the_tools_and_its_library_is_tested(workflow):
    tests = step(workflow, "build", "swift test")["run"]
    assert "--package-path runtime -c release -Xswiftc -enable-testing" in tests
    skips = step(workflow, "build", "tools/check_skips.py")
    assert skips["if"] == "${{ !cancelled() }}" and "--run swift-runtime" in skips["run"]
    assert '"$RUNNER_TEMP/swift-runtime.xml"' in tests
    assert '"$RUNNER_TEMP/swift-runtime-swift-testing.xml"' in skips["run"]
    opened = step(workflow, "build", "SOLITON_RUNTIME_LIB")["run"]
    assert "soliton-runtime-$VERSION-macos-arm64.tar.gz" in opened and "binding.library()" in opened
    assert 'SOLITON_RUNTIME_LIB="$RUNNER_TEMP/unpacked/lib/libsoliton.dylib"' in opened
    keep = step(workflow, "build", "actions/upload-artifact@")
    assert keep["with"]["path"] == "out/release/${{ steps.archive.outputs.version }}/"
    assert keep["with"]["if-no-files-found"] == "error"
    assert keep["with"]["name"] == step(workflow, "draft", "actions/download-artifact@")["with"]["name"]
    order = [position(workflow, "build", text) for text in (
        "git merge-base", "tools/build_release.py", "swift test", "tools/check_skips.py", "SOLITON_RUNTIME_LIB",
        "actions/upload-artifact@")]
    assert order == sorted(order) and order[-1] == len(steps(workflow, "build")) - 1


@pytest.mark.parametrize("given, ref, version", [
    ("0.2.0", "main", "0.2.0"), ("", "v0.1.0", "0.1.0"), ("0.2.0", "v0.1.0", "0.2.0"),
], ids=["by-hand", "tag", "by-hand-on-a-tag"])
def test_the_version_is_the_one_given_or_the_tags(workflow, execute, tmp_path, given, ref, version):
    build, output = step(workflow, "build", "tools/build_release.py"), tmp_path / "output"
    assert build["env"] == {"VERSION_GIVEN": "${{ inputs.version }}"} and build["id"] == "archive"
    code, out = execute(build, tmp_path, VERSION_GIVEN=given, GITHUB_REF_NAME=ref, GITHUB_OUTPUT=str(output))
    assert code == 0, out
    assert execute.calls == ["python", "tools/build_release.py", "--version", version]
    assert output.read_text() == f"version={version}\n"


def test_a_version_the_tool_refuses_reaches_no_later_step(workflow, execute, tmp_path):
    code, _ = execute(step(workflow, "build", "tools/build_release.py"), tmp_path, VERSION_GIVEN="0.1.0; true",
                      GITHUB_REF_NAME="main", GITHUB_OUTPUT=str(tmp_path / "output"), PYTHON_EXIT="2")
    assert code == 2 and execute.calls[-1] == "0.1.0; true" and not (tmp_path / "output").exists()


@pytest.mark.parametrize("where, passes", [("main", True), ("older", True), ("branch", False)])
def test_a_tag_that_is_not_on_main_is_refused(workflow, execute, tmp_path, where, passes):
    """In a clone as actions/checkout leaves it: the tag's commit checked out, main as the remote's branch."""
    check = step(workflow, "build", "git merge-base")
    assert check["if"] == TAG_ONLY
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):   # set when the tests run from a hook
        env.pop(name, None)
    for role in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{role}_NAME": "a", f"GIT_{role}_EMAIL": "1+a@users.noreply.github.com"}
    origin, clone = tmp_path / "origin", tmp_path / "clone"

    def git(*argv, cwd=origin):
        subprocess.run(["git", *map(str, argv)], cwd=cwd, check=True, env=env, capture_output=True)

    origin.mkdir()
    git("init", "--initial-branch", "main")
    for branch, message in ((None, "older"), (None, "main"), ("branch", "branch")):
        if branch:
            git("checkout", "-b", branch)
        git("commit", "--allow-empty", "-m", message)
        git("tag", f"v-{message}")
    git("clone", origin, clone, cwd=tmp_path)
    git("checkout", "--detach", f"v-{where}", cwd=clone)
    code, out = execute(check, clone, GITHUB_REF_NAME="v0.1.0")
    assert (code == 0) is passes, out
    assert ("::error::v0.1.0 is not a commit of main" in out) is not passes


# ---------------------------------------------------------------------------------------------- the draft job


@pytest.fixture
def downloaded(tmp_path):
    """The release files as the draft job downloads them, of version 0.1.0."""
    folder = tmp_path / "release"
    folder.mkdir()
    stem = "soliton-runtime-0.1.0-macos-arm64"
    for name, held in ((f"{stem}.tar.gz", "release.json"), (f"{stem}-symbols.tar.gz", "symbols")):
        data = json.dumps({"version": "0.1.0"}).encode()
        with tarfile.open(folder / name, "w:gz") as tar:
            info = tarfile.TarInfo(held)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sums = subprocess.run(["shasum", "-a", "256", f"{stem}.tar.gz", f"{stem}-symbols.tar.gz"], cwd=folder, check=True,
                          capture_output=True, text=True).stdout
    (folder / "SHA256SUMS").write_text(sums)
    (folder / "release-notes.md").write_text("notes\n")
    return folder


def test_files_of_another_version_or_changed_ones_are_refused(workflow, execute, downloaded):
    check = step(workflow, "draft", "SHA256SUMS\n")
    assert check["working-directory"] == "release"
    assert execute(check, downloaded, GITHUB_REF_NAME="v0.1.0")[0] == 0
    code, out = execute(check, downloaded, GITHUB_REF_NAME="v0.2.0")
    assert code == 1 and "::error::the tag is v0.2.0 and the archive is version 0.1.0" in out
    with open(downloaded / "soliton-runtime-0.1.0-macos-arm64-symbols.tar.gz", "ab") as f:
        f.write(b"\0")
    assert execute(check, downloaded, GITHUB_REF_NAME="v0.1.0")[0] != 0


def test_a_tag_that_has_a_release_is_refused(workflow, execute, tmp_path):
    check = step(workflow, "draft", "gh release view")
    code, out = execute(check, tmp_path, GITHUB_REF_NAME="v0.1.0", GH_EXIT="0")
    assert code == 1 and "::error::v0.1.0 has a release" in out
    assert execute.calls == ["gh", "release", "view", "v0.1.0"]
    assert execute(check, tmp_path, GITHUB_REF_NAME="v0.1.0", GH_EXIT="1")[0] == 0


def test_the_release_is_a_draft_pre_release_with_the_three_files(workflow, execute, downloaded):
    make = step(workflow, "draft", "gh release create")
    assert make["working-directory"] == "release"
    code, out = execute(make, downloaded, GITHUB_REF_NAME="v0.1.0")
    assert code == 0, out
    assert execute.calls[:-3] == ["gh", "release", "create", "v0.1.0", "--verify-tag", "--draft", "--prerelease",
                                  "--title", "Soliton runtime 0.1.0", "--notes-file", "release-notes.md"]
    assert set(execute.calls[-3:]) == {"soliton-runtime-0.1.0-macos-arm64.tar.gz", "SHA256SUMS",
                                       "soliton-runtime-0.1.0-macos-arm64-symbols.tar.gz"}


def test_nothing_is_published(workflow):
    commands = "\n".join(s.get("run", "") for job in workflow["jobs"] for s in steps(workflow, job))
    assert re.findall(r"\bgh +\S+ +\S+", commands) == ["gh release view", "gh release create"]


def test_the_notes_name_this_workflow_as_the_attestations_signer():
    tool = (WORKFLOWS.parents[1] / "tools" / "build_release.py").read_text(encoding="utf-8")
    assert "--signer-workflow {REPOSITORY}/.github/workflows/release.yml" in tool
    assert "--source-ref refs/tags/v{version}" in tool


def test_the_files_are_attested_after_their_checks_and_before_the_draft(workflow):
    attest = step(workflow, "draft", "actions/attest@")
    assert attest["with"] == {"subject-checksums": "release/SHA256SUMS"}
    order = [position(workflow, "draft", text) for text in (
        "actions/download-artifact@", "shasum -a 256 -c", "gh release view", "actions/attest@", "gh release create")]
    assert order == sorted(order) and order == list(range(len(steps(workflow, "draft"))))
