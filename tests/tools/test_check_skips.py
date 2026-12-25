"""tools/check_skips.py: a test run's skips are the expected ones, no more and no fewer."""
import pytest

EXPECTED = '''[[python]]
reason = "needs macOS 27.0.1 to run a bundle"
count = 2
why = "the runner's macOS is older"

[[python]]
reason = "no plan here"
why = "the runner plans nothing"

[[swift]]
reason = "needs macOS 27.0.1 to open a bundle"
count = 1
why = "the runner's macOS is older"
'''
BUNDLE = "needs macOS 27.0.1 to run a bundle (the bundle writer's MIN_OS); this is 26.7.3"


def report(*cases):
    """A JUnit report of (name, skip reason or None) cases, as pytest writes one."""
    rows = []
    for name, reason in cases:
        skip = "" if reason is None else f'<skipped type="pytest.skip" message="{reason}">t.py:1: {reason}</skipped>'
        rows.append(f'<testcase classname="tests.t" name="{name}" time="0.1">{skip}</testcase>')
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{"".join(rows)}</testsuite></testsuites>'


@pytest.fixture
def check(tool, tree):
    def run(*reports, expected=EXPECTED, name="python"):
        files = {"expected.toml": expected, **{f"report{n}.xml": text for n, text in enumerate(reports)}}
        root = tree(files)
        return tool("check_skips.py", "--expected", root / "expected.toml", "--run", name,
                    *(root / f"report{n}.xml" for n in range(len(reports))))

    return run


def test_the_expected_skips_pass_and_are_counted(check):
    code, out = check(report(("a", None), ("b", BUNDLE), ("c", BUNDLE)), report(("d", "no plan here: no driver")))
    assert code == 0, out
    assert "python: 4 tests, 3 skipped" in out
    assert "     2  needs macOS 27.0.1 to run a bundle (the runner's macOS is older)" in out
    assert "     1  no plan here (the runner plans nothing)" in out


def test_a_skip_for_another_reason_fails(check):
    code, out = check(report(("a", BUNDLE), ("b", BUNDLE), ("c", "no plan here"),
                             ("d", "no runtime library here: not built")))
    assert code == 1
    assert "tests.t.d: skipped for a reason that is not expected: no runtime library here: not built" in out
    assert "record it in" in out and "under [[python]]" in out


def test_more_or_fewer_skips_than_the_count_fail_and_name_the_tests(check):
    plan = ("p", "no plan here")
    code, out = check(report(("a", BUNDLE), ("b", BUNDLE), ("c", BUNDLE), plan))
    assert code == 1
    assert '3 tests are skipped for "needs macOS 27.0.1 to run a bundle", and 2 are expected' in out
    assert "    tests.t.a\n    tests.t.b\n    tests.t.c" in out
    code, out = check(report(("a", BUNDLE), plan))
    assert code == 1
    assert '1 tests are skipped for "needs macOS 27.0.1 to run a bundle", and 2 are expected' in out


def test_an_entry_without_a_count_takes_any_number_but_none(check):
    bundle = [("a", BUNDLE), ("b", BUNDLE)]
    assert check(report(*bundle, ("c", "no plan here"), ("d", "no plan here"), ("e", "no plan here")))[0] == 0
    code, out = check(report(*bundle))
    assert code == 1
    assert 'no test is skipped for "no plan here" any more: remove the entry' in out


def test_each_run_has_its_own_entries(check):
    swift = report(("s", "needs macOS 27.0.1 to open a bundle; this is 26.7.3"))
    assert check(swift, name="swift")[0] == 0
    code, out = check(swift)
    assert code == 1
    assert "tests.t.s: skipped for a reason that is not expected" in out
    code, out = check(swift, name="rust")
    assert code == 2
    assert "no [[rust]] entries (the runs it holds: python, swift)" in out


def test_a_run_that_skips_nothing_is_an_empty_list(check):
    none = 'driver = []\n' + EXPECTED
    code, out = check(report(("a", None), ("b", None)), expected=none, name="driver")
    assert code == 0, out
    assert "driver: 2 tests, 0 skipped" in out
    code, out = check(report(("a", None), ("b", "no plan here")), expected=none, name="driver")
    assert code == 1
    assert "tests.t.b: skipped for a reason that is not expected: no plan here" in out


def test_an_expected_failure_counts_by_its_reason(check):
    xfail = ('<testsuite><testcase classname="tests.t" name="x"><skipped type="pytest.xfail" '
             'message="no plan here yet"/></testcase></testsuite>')
    assert check(report(("a", BUNDLE), ("b", BUNDLE)), xfail)[0] == 0


def test_a_skip_without_a_reason_is_not_expected(check):
    bare = '<testsuite><testcase classname="tests.t" name="x"><skipped/></testcase></testsuite>'
    code, out = check(report(("a", BUNDLE), ("b", BUNDLE), ("c", "no plan here")), bare)
    assert code == 1
    assert "tests.t.x: skipped for a reason that is not expected: (none given)" in out


def test_a_reason_in_two_entries_fails(check):
    both = EXPECTED + '\n[[python]]\nreason = "to run a bundle"\nwhy = "the same skips again"\n'
    code, out = check(report(("a", BUNDLE), ("b", BUNDLE), ("c", "no plan here")), expected=both)
    assert code == 1
    assert "tests.t.a: its reason is in 2 expected entries" in out


def test_reports_without_a_test_fail(check):
    code, out = check('<testsuites><testsuite name="pytest"/></testsuites>')
    assert code == 1
    assert "the reports hold no test" in out


@pytest.mark.parametrize("expected, message", [
    ("[[python]]\nreason = 'x'\n", "needs a why"),
    ("[[python]]\nwhy = 'y'\n", "needs a reason"),
    ("[[python]]\nreason = 'x'\nwhy = 'y'\ncount = 0\n", "count is a whole number of tests, 1 or more"),
    ("[[python]]\nreason = 'x'\nwhy = 'y'\ncount = true\n", "count is a whole number of tests, 1 or more"),
    ("[[python]]\nreason = 'x'\nwhy = 'y'\nat_most = 3\n", "its keys are reason, count and why"),
    ("[[python]]\nreason = 'x'\nwhy = 'y'\n[[python]]\nreason = 'x'\nwhy = 'z'\n", "names one reason twice"),
    ("[python]\nreason = 'x'\n", "no [[python]] entries"),
    ("[[python]\n", "cannot be read"),
])
def test_a_malformed_file_is_refused(check, expected, message):
    code, out = check(report(("a", None)), expected=expected)
    assert code == 2
    assert message in out


def test_a_missing_or_broken_report_is_refused(tool, tree):
    root = tree({"expected.toml": EXPECTED, "broken.xml": "<testsuite>"})
    for name in ("broken.xml", "absent.xml"):
        code, out = tool("check_skips.py", "--expected", root / "expected.toml", "--run", "python", root / name)
        assert code == 2
        assert f"{name}: cannot be read" in out
