""".github/workflows/ci.yml: CI runs what `make` runs here, on every test, with no more rights than it needs."""
import json
import pathlib
import re
import tomllib

import pytest
import yaml

# The checks CI does not run, each with why.
NOT_IN_CI = {"check_names.py": "its denylist stays outside the repository, so CI has none to give it"}
# A check of this repository's tools/, not of a folder of tools elsewhere in the working tree.
CHECK = re.compile(r"(?<![\w/])tools/(check_\w+\.py)((?:\s+--\w[\w-]*)*)")


@pytest.fixture(scope="module")
def workflow():
    path = pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def steps(workflow, job=None):
    jobs = [workflow["jobs"][job]] if job else workflow["jobs"].values()
    return [step for j in jobs for step in j["steps"]]


def commands(workflow, job=None):
    return "\n".join(step.get("run", "") for step in steps(workflow, job))


def parts(workflow):
    """The parts of the Python tests: name -> what it gives pytest."""
    return {part["part"]: part["tests"].split() for part in workflow["jobs"]["python"]["strategy"]["matrix"]["include"]}


def checks(text):
    """The (check, its flags) pairs a Makefile or the workflow's commands run."""
    return {(name, " ".join(flags.split())) for name, flags in CHECK.findall(text)}


def recipe(repo, target):
    """The command lines of one target of the Makefile."""
    lines = (repo / "Makefile").read_text(encoding="utf-8").split("\n")
    start = next(n for n, line in enumerate(lines) if line.startswith(f"{target}:"))
    body = []
    for line in lines[start + 1:]:
        if not line.startswith("\t"):
            break
        body.append(line)
    return "\n".join(body)


def test_ci_runs_every_check_but_the_ones_named_here(workflow, repo):
    ran = {name for name, _ in checks(commands(workflow))}
    present = {path.name for path in (repo / "tools").glob("check_*.py")}
    assert present - ran == set(NOT_IN_CI)
    assert not ran & set(NOT_IN_CI)


def test_ci_runs_the_checks_of_make_check_and_make_check_binaries_as_make_does(workflow, repo):
    """Each check with the flags the Makefile gives it; the options of a check that take a value are not compared."""
    made = checks(recipe(repo, "check")) | checks(recipe(repo, "check-binaries"))
    assert {name for name, _ in made} >= {"check_imports.py", "check_interfaces.py", "check_trust_policy.py"}
    assert {(name, flags) for name, flags in made if name not in NOT_IN_CI} <= checks(commands(workflow))
    binaries = re.search(r"check_interfaces\.py --binaries (.+)", recipe(repo, "check-binaries")).group(1)
    assert f"check_interfaces.py --binaries {binaries}" in commands(workflow, "swift")


def test_ci_builds_and_tests_the_swift_packages_make_does(workflow, repo):
    packages = set(re.findall(r"test --package-path (\S+)", recipe(repo, "test-swift")))
    assert packages == set(re.findall(r"build --package-path (\S+)", recipe(repo, "build"))) and packages
    assert packages == set(re.findall(r"swift test --package-path (\S+)", commands(workflow, "swift")))
    for job in ("swift", "python"):                # what the binaries check reads, and what the Python tests run on
        assert re.search(r"^make build$", commands(workflow, job), re.MULTILINE)


def test_the_parts_of_the_python_tests_are_all_of_them(workflow, repo):
    """Each part but one names folders of tests; that one runs every test outside exactly those folders, so no test
    is in two parts and none in no part."""
    assert 'make test-python PYTEST_ARGS="${{ matrix.tests }} ' in commands(workflow, "python")
    assert re.search(r"^\t\$\(PY\) -m pytest -q \$\(PYTEST_ARGS\)$", recipe(repo, "test-python"), re.MULTILINE)
    given = parts(workflow)
    rest = [name for name, args in given.items() if all(arg.startswith("--ignore=") for arg in args)]
    assert len(rest) == 1
    named = [path for name, args in given.items() if name != rest[0] for path in args]
    assert sorted(named) == sorted(arg.removeprefix("--ignore=") for arg in given[rest[0]])
    assert len(set(named)) == len(named)
    for path in named:
        assert (repo / path).is_dir() and not path.startswith("-"), path
        assert not any(other != path and other.startswith(f"{path}/") for other in named), path


def test_every_test_run_has_its_skips_checked(workflow, repo):
    expected = tomllib.loads((repo / ".github" / "expected-skips.toml").read_text(encoding="utf-8"))
    python = {f"python-{part}" for part in parts(workflow)}
    packages = re.findall(r'swift test --package-path \S+ --xunit-output "\$RUNNER_TEMP/([\w-]+)\.xml"',
                          commands(workflow, "swift"))
    assert len(packages) == 2
    assert set(expected) == python | set(packages) | {"fast"}
    assert '--junitxml="$RUNNER_TEMP/fast.xml"' in commands(workflow, "checks")
    assert re.search(r'--run fast \\\s+"\$RUNNER_TEMP/fast\.xml"', commands(workflow, "checks"))
    assert f"for run in {' '.join(packages)}; do" in commands(workflow, "swift")
    assert '--run "python-${{ matrix.part }}" "$RUNNER_TEMP/python.xml"' in commands(workflow, "python")
    assert "--junitxml=$RUNNER_TEMP/python.xml" in commands(workflow, "python")
    for job in workflow["jobs"]:
        check = [step for step in steps(workflow, job) if "tools/check_skips.py" in step.get("run", "")]
        assert len(check) == 1 and "--expected .github/expected-skips.toml" in check[0]["run"]
        assert check[0]["if"] == "${{ !cancelled() }}"       # a failed test run still has its skips reported


def test_the_workflow_has_no_more_rights_than_it_needs(workflow, repo):
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow[True]) <= {"push", "pull_request", "workflow_dispatch"}    # yaml reads the key `on` as True
    assert workflow[True]["push"] == {"branches": ["main"]}
    text = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "secrets." not in text and "GITHUB_TOKEN" not in text
    for name, job in workflow["jobs"].items():
        assert "permissions" not in job, name
        assert isinstance(job.get("timeout-minutes"), int), name
        checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
        assert len(checkouts) == 1 and checkouts[0]["with"]["persist-credentials"] is False, name
        for step in job["steps"]:
            assert step.get("uses", "actions/").startswith("actions/"), step     # GitHub's own actions only


def test_ci_reads_the_addresses_of_every_commit_of_the_branch(workflow):
    """The whole history is fetched, and the commit checked is the branch's own: on a pull request its head, since
    the checkout there is a merge commit GitHub makes, which is not the branch's."""
    checkout = next(step for step in steps(workflow, "checks") if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 0
    check = [step for step in steps(workflow, "checks") if "tools/check_commit_emails.py" in step.get("run", "")]
    assert len(check) == 1 and check[0]["if"] == "${{ !cancelled() }}"
    assert check[0]["env"] == {"HEAD_COMMIT": "${{ github.event.pull_request.head.sha || github.sha }}"}
    assert check[0]["run"] == 'python tools/check_commit_emails.py "$HEAD_COMMIT"'


def test_a_failed_job_keeps_the_reports_its_skips_were_read_from(workflow):
    """Each job's last step, on failure only, under a name of its own (a matrix job's with its part)."""
    names = set()
    for name, job in workflow["jobs"].items():
        keep = job["steps"][-1]
        assert keep["uses"].startswith("actions/upload-artifact@") and keep["if"] == "${{ failure() }}", name
        assert keep["with"]["if-no-files-found"] == "ignore" and keep["with"]["retention-days"] == 14, name
        check = next(step for step in job["steps"] if "tools/check_skips.py" in step.get("run", ""))
        kept = keep["with"]["path"].removeprefix("${{ runner.temp }}/")
        assert kept != keep["with"]["path"] and kept.endswith(".xml"), name
        stem = kept.removesuffix(".xml").rstrip("*")
        assert f'"$RUNNER_TEMP/{stem}' in check["run"] or f"for run in {stem}" in check["run"], name
        names.add(keep["with"]["name"])
        assert ("${{ matrix.part }}" in keep["with"]["name"]) == ("strategy" in job), name
    assert len(names) == len(workflow["jobs"])


def test_the_checkpoint_ci_downloads_is_the_one_its_tests_name(workflow, repo):
    """One part of the Python tests runs a real checkpoint. Its tests skip without the checkpoint's files, so CI
    gets the repo and revision their record names, from an earlier run's cache or else by download, before the
    tests, and expects no skip of that part."""
    matrix = workflow["jobs"]["python"]["strategy"]["matrix"]["include"]
    (part,) = [entry for entry in matrix if "checkpoint" in entry or "revision" in entry]
    (record,) = (repo / part["tests"]).glob("*.json")
    record = json.loads(record.read_text(encoding="utf-8"))
    assert (part["checkpoint"], part["revision"]) == (record["checkpoint"], record["revision"])
    assert re.fullmatch(r"[0-9a-f]{40}", part["revision"])              # a commit, which no later upload moves
    expected = tomllib.loads((repo / ".github" / "expected-skips.toml").read_text(encoding="utf-8"))
    assert expected[f"python-{part['part']}"] == []
    names = [step.get("name") or step.get("uses") for step in steps(workflow, "python")]
    (kept,) = [step for step in steps(workflow, "python") if step.get("uses", "").startswith("actions/cache@")]
    (download,) = [step for step in steps(workflow, "python") if "hf download" in step.get("run", "")]
    assert kept["if"] == "${{ matrix.checkpoint }}"
    assert kept["with"]["key"] == "checkpoint-${{ matrix.checkpoint }}-${{ matrix.revision }}"
    assert download["if"] == f"${{{{ matrix.checkpoint && steps.{kept['id']}.outputs.cache-hit != 'true' }}}}"
    assert download["env"]["CHECKPOINT"] == "${{ matrix.checkpoint }}"
    assert download["env"]["REVISION"] == "${{ matrix.revision }}"
    assert download["run"] == '.venv/bin/hf download "$CHECKPOINT" --revision "$REVISION"'
    order = [names.index(step.get("name")) for step in (kept, download)] + [names.index("Tests")]
    assert order == sorted(order) and names.index("The whole environment, at the locked versions") < order[0]


def test_only_a_pull_requests_older_run_is_cancelled(workflow):
    """A pull request's runs share a group; every other run, a commit on main among them, is a group of its own."""
    assert workflow["concurrency"] == {
        "group": "ci-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}",
        "cancel-in-progress": True}
