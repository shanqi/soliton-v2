"""The Swift runtime's contract-test fixtures hold what the compiler's interpreter and the bundle writer give now."""
import swift_fixtures


def test_the_swift_runtimes_fixtures_are_current(tmp_path):
    for name, value in swift_fixtures.fixtures(tmp_path).items():
        assert (swift_fixtures.FIXTURES / name).read_text() == swift_fixtures.text(value), (
            f"{name} is stale: run `python tests/runtime/swift_fixtures.py`")
