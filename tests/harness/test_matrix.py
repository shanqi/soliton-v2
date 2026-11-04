"""soliton_harness.matrix: matrices load only when valid, and name their baseline."""
import pytest

from soliton_harness import matrix

BASE = ("format: soliton-matrix\nformat_version: 1\nmodels: [out/x.soliton]\nengines: [soliton/coreml/ne, mlx/gpu]\n"
        "workloads: [W1]\nruns: 3\n")


def write(tmp_path, text):
    path = tmp_path / "m.yaml"
    path.write_text(text)
    return path


def test_a_valid_matrix_loads_with_its_digest(tmp_path):
    document, digest = matrix.load(write(tmp_path, BASE))
    assert document["engines"] == ["soliton/coreml/ne", "mlx/gpu"] and digest.startswith("sha256:")
    assert matrix.load(write(tmp_path, BASE + "\n# a comment\n"))[1] == digest
    assert matrix.baseline_engine(document) == "mlx/gpu"


@pytest.mark.parametrize("extra, error", [("runs_per_arm: 3\n", "Additional properties"),
                                          ("success_bars:\n  W2: {metric: decode_tok_s, minimum_ratio: 1}\n",
                                           "which the matrix does not run"),
                                          ("baseline: soliton/coreml/cpu\n", "not one of the matrix's engines")])
def test_an_invalid_matrix_is_refused(tmp_path, extra, error):
    with pytest.raises(matrix.MatrixError, match=error):
        matrix.load(write(tmp_path, BASE + extra))


def test_runs_below_three_are_refused(tmp_path):
    with pytest.raises(matrix.MatrixError, match="runs"):
        matrix.load(write(tmp_path, BASE.replace("runs: 3", "runs: 2")))


def test_the_baseline(tmp_path):
    one = matrix.load(write(tmp_path, BASE.replace("[soliton/coreml/ne, mlx/gpu]", "[soliton/coreml/ne]")))[0]
    assert matrix.baseline_engine(one) is None
    two = matrix.load(write(tmp_path, BASE.replace("mlx/gpu]", "soliton/coreml/cpu]")))[0]
    assert matrix.baseline_engine(two) == "soliton/coreml/ne"


def test_model_paths_resolve_from_here_or_beside_the_matrix(tmp_path, monkeypatch):
    (tmp_path / "x.soliton").mkdir()
    path = write(tmp_path, BASE)
    assert matrix.model_path("x.soliton", path) == tmp_path / "x.soliton"
    monkeypatch.chdir(tmp_path)
    assert matrix.model_path("x.soliton", path).resolve() == (tmp_path / "x.soliton").resolve()
    with pytest.raises(matrix.MatrixError):
        matrix.model_path("y.soliton", path)


def test_the_checked_in_matrices_load(repo):
    found = sorted((repo / "harness" / "matrices").glob("*.yaml"))
    assert found
    for path in found:
        document, _ = matrix.load(path)
        assert matrix.baseline_engine(document) in (None, *document["engines"])
