"""`soliton author` and `soliton models`: the stage-1 artifacts of a checkpoint directory, and refusals."""
import argparse
import hashlib
import json
import pathlib

import jsonschema
import pytest

from soliton import authoring, cli
from soliton.models.qwen3_5.tests.configs import real

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-model-spec.v1.schema.json")
                    .read_text())


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_models(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


@pytest.fixture
def checkpoint(tmp_path):
    d = tmp_path / "models--mlx-community--Qwen3.8-27B-4bit" / "snapshots" / ("0" * 40)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(real("qwen3.8-27b-4bit")))
    (d / "README.md").write_text("---\nlicense: apache-2.0\nlibrary_name: mlx\n---\n# card\n")
    (d / "model.safetensors").write_bytes(b"\0" * 1000)
    return d


def test_author_writes_the_stage_one_artifacts(checkpoint, tmp_path, capsys):
    work = tmp_path / "work"
    assert run("author", checkpoint, "-w", work) == 0
    spec = json.loads((work / "authored" / "spec.json").read_text())
    jsonschema.validate(spec, SCHEMA)
    assert spec["source"]["repo"] == "mlx-community/Qwen3.8-27B-4bit"
    overrides = json.loads((work / "authored" / "overrides.json").read_text())
    assert [(o["name"], o["target"]) for o in overrides] == [
        ("pure-ops-recurrence", "mlx_lm.models.qwen3_5.gated_delta_update"),
        ("no-contiguous", "mlx_lm.models.qwen3_5.mx"),
        ("composite:gated_delta", "mlx_lm.models.qwen3_5.gated_delta_update")]
    source = json.loads((work / "authored" / "source.json").read_text())
    assert source["license"] == "apache-2.0" and source["mlx_module"] == "mlx_lm.models.qwen3_5"
    assert source["files"]["model.safetensors"] == {"bytes": 1000,
                                                    "sha256": "sha256:" + hashlib.sha256(b"\0" * 1000).hexdigest()}
    assert "guards passed" in capsys.readouterr().out


def test_author_refuses_what_the_package_refuses(checkpoint, tmp_path, capsys):
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"]["hidden_act"] = "gelu"
    (checkpoint / "config.json").write_text(json.dumps(config))
    assert run("author", checkpoint, "-w", tmp_path / "work") == 1
    assert "guard hidden-act-silu" in capsys.readouterr().err
    assert not (tmp_path / "work").exists()


def test_an_unknown_family_names_the_closest_ones(tmp_path):
    with pytest.raises(authoring.UnknownFamily, match="closest registered: qwen3_5"):
        authoring.resolve({"model_type": "qwen3_6"})


def test_a_repo_id_resolves_through_the_hub_cache(checkpoint, tmp_path, monkeypatch):
    (checkpoint.parents[1] / "refs").mkdir()
    (checkpoint.parents[1] / "refs" / "main").write_text("0" * 40)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert cli.checkpoint_directory("mlx-community/Qwen3.8-27B-4bit") == checkpoint
    with pytest.raises(FileNotFoundError, match="download the checkpoint first"):
        cli.checkpoint_directory("mlx-community/Unknown-1B")


def test_models_lists_the_families(capsys):
    assert run("models") == 0
    out = capsys.readouterr().out
    assert "qwen3_5: model_type qwen3_5; MLX definition mlx_lm.models.qwen3_5" in out and "Qwen3.8-27B 4-bit" in out
