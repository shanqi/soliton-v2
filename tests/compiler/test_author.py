"""`soliton author` and `soliton models`: the stage-1 artifacts of a checkpoint, how a repo id finds its snapshot
in the Hugging Face cache, and refusals that end in a message, not a traceback."""
import argparse
import hashlib
import json
import pathlib

import jsonschema
import pytest

from soliton import authoring, cli
from soliton.authoring import registry
from soliton.authoring.registry import installed_version
from soliton.models.qwen3_5 import host_files
from soliton.models.qwen3_5.tests.configs import real, tiny_drafter, write_tiny, write_tiny_drafter

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-model-spec.v1.schema.json")
                    .read_text())
REPO = "mlx-community/Qwen3.8-27B-4bit"
REV = "0" * 40


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_models(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


def snapshot(cache, revision=REV, with_ref=False):
    """A cached snapshot laid out as huggingface_hub writes it: files are links to content-named blobs."""
    repo = cache / f"models--{REPO.replace('/', '--')}"
    d = repo / "snapshots" / revision
    d.mkdir(parents=True)
    (repo / "blobs").mkdir(exist_ok=True)
    files = {"config.json": json.dumps(real("qwen3.8-27b-4bit")).encode(),
             "README.md": b"---\nlicense: apache-2.0\n---\n",
             "tokenizer.json": b"{}", "tokenizer_config.json": b"{}", "chat_template.jinja": b"{{ messages }}",
             "model.safetensors.index.json": b"{}"}
    for name, data in files.items():
        (d / name).write_bytes(data)
    weights = b"\0" * 1000
    blob = repo / "blobs" / hashlib.sha256(weights).hexdigest()
    blob.write_bytes(weights)
    (d / "weights.bin").symlink_to(blob)
    if with_ref:
        (repo / "refs").mkdir(exist_ok=True)
        (repo / "refs" / "main").write_text(revision)
    return d


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path / "hub"


def test_author_writes_the_stage_one_artifacts(cache, tmp_path, capsys):
    d = snapshot(cache)
    work = tmp_path / "work"
    assert run("author", REPO, "-w", work) == 0
    spec = json.loads((work / "authored" / "spec.json").read_text())
    jsonschema.validate(spec, SCHEMA)
    assert spec["source"] == {"repo": REPO, "revision": REV, "config_sha256": "sha256:" + hashlib.sha256(
        (d / "config.json").read_bytes()).hexdigest()}
    overrides = json.loads((work / "authored" / "overrides.json").read_text())
    assert [(o["name"], o["target"]) for o in overrides] == [
        ("pure-ops-recurrence", "mlx_lm.models.qwen3_5.gated_delta_update"),
        ("no-contiguous", "mlx_lm.models.qwen3_5.mx"),
        ("composite:gated_delta", "mlx_lm.models.qwen3_5.gated_delta_update")]
    source = json.loads((work / "authored" / "source.json").read_text())
    assert source["license"] == "apache-2.0" and source["mlx_module"] == "mlx_lm.models.qwen3_5"
    assert source["host"] == {"tokenizer": ["tokenizer.json", "tokenizer_config.json"],
                              "chat_template": "chat_template.jinja"}
    assert source["files"]["weights.bin"] == {"bytes": 1000, "sha256": "sha256:" + hashlib.sha256(b"\0" * 1000)
                                              .hexdigest()}                  # from the blob's name, not re-read
    assert "guards passed" in capsys.readouterr().out


@pytest.mark.parametrize("setup, ref, expected", [
    (lambda c: snapshot(c), REPO, REV),                                      # no refs/: the only snapshot
    (lambda c: (snapshot(c), snapshot(c, "1" * 40, with_ref=True)), REPO, "1" * 40),
    (lambda c: (snapshot(c), snapshot(c, "1" * 40)), f"{REPO}@{REV}", REV),
])
def test_a_repo_id_finds_its_snapshot(cache, setup, ref, expected):
    setup(cache)
    assert cli.checkpoint_directory(ref).name == expected


def test_ambiguous_or_missing_snapshots_are_named(cache):
    snapshot(cache)
    snapshot(cache, "1" * 40)
    with pytest.raises(FileNotFoundError, match="name one as"):
        cli.checkpoint_directory(REPO)
    with pytest.raises(FileNotFoundError, match="no snapshot " + "2" * 40):
        cli.checkpoint_directory(f"{REPO}@{'2' * 40}")
    with pytest.raises(FileNotFoundError, match="download the checkpoint first"):
        cli.checkpoint_directory("mlx-community/Unknown-1B")


def test_the_cache_follows_huggingface_hub_s_variables(tmp_path, monkeypatch):
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cli.hub_cache() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert cli.hub_cache() == tmp_path / "home" / "hub"
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "old"))
    assert cli.hub_cache() == tmp_path / "old"


def test_refusals_end_in_a_message(cache, tmp_path, capsys):
    d = snapshot(cache)
    config = json.loads((d / "config.json").read_text())
    config["text_config"]["hidden_act"] = "gelu"
    (d / "config.json").write_text(json.dumps(config))
    assert run("author", d, "-w", tmp_path / "work") == 1
    assert "guard hidden-act-silu" in capsys.readouterr().err and not (tmp_path / "work").exists()
    (d / "config.json").write_text("{not json")
    assert run("author", d, "-w", tmp_path / "work") == 1
    assert "soliton author:" in capsys.readouterr().err
    (d / "config.json").write_text(json.dumps(real("qwen3.8-27b-4bit")))
    (tmp_path / "a-file").write_text("")
    assert run("author", d, "-w", tmp_path / "a-file") == 1
    (d / "chat_template.jinja").unlink()
    assert run("author", d, "-w", tmp_path / "work") == 1
    assert "no chat template" in capsys.readouterr().err


def test_a_blob_linked_on_to_a_shared_store_keeps_its_name_as_its_hash(cache, tmp_path):
    """Some caches link the repo's blob onward into a shared store; the first hop still names the content."""
    d = snapshot(cache)
    blob = (d / "weights.bin").resolve()
    store = tmp_path / "store" / blob.name[:2]
    store.mkdir(parents=True)
    (store / blob.name).write_bytes(blob.read_bytes())
    blob.unlink()
    blob.symlink_to(store / blob.name)
    assert authoring.file_digest(d / "weights.bin") == "sha256:" + blob.name
    plain = tmp_path / ("e" * 64)                      # a 64-hex name outside a cache's blobs/ is hashed
    plain.write_bytes(b"x")
    (tmp_path / "link").symlink_to(plain)
    assert authoring.file_digest(tmp_path / "link") == "sha256:" + hashlib.sha256(b"x").hexdigest()


def test_broken_checkpoints_end_in_a_message(cache, tmp_path, capsys):
    d = snapshot(cache)
    (d / "model.safetensors").write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{\"x\":")      # truncated
    assert run("author", d, "-w", tmp_path / "work") == 1
    assert "not a safetensors file" in capsys.readouterr().err
    (d / "model.safetensors").unlink()
    (d / "config.json").write_text("[1, 2]")
    assert run("author", d, "-w", tmp_path / "work") == 1
    assert "holds a JSON list, not an object" in capsys.readouterr().err


def test_host_files_name_the_tokenizer_and_chat_template(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="no tokenizer_config.json"):
        host_files(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    assert host_files(tmp_path)["chat_template"] == "tokenizer_config.json"


def test_an_unknown_family_names_the_closest_ones():
    with pytest.raises(authoring.UnknownFamily, match="closest registered: qwen3_5.*add-a-model"):
        authoring.resolve({"model_type": "qwen3_6"})


def test_models_lists_the_families(capsys):
    assert run("models") == 0
    out = capsys.readouterr().out
    assert "qwen3_5: model_type qwen3_5; MLX definition mlx_lm.models.qwen3_5" in out and "Qwen3.8-27B 4-bit" in out
    assert "component mtp, from a checkpoint of its own (soliton author --component mtp=…): 7 guards" in out


@pytest.fixture(scope="module")
def tiny_pair(tmp_path_factory):
    """The tiny checkpoint and a drafter checkpoint of its MTP head."""
    return (write_tiny(tmp_path_factory.mktemp("tiny")), write_tiny_drafter(tmp_path_factory.mktemp("drafter")))


def test_a_component_from_a_checkpoint_of_its_own_is_authored_beside_the_text(tiny_pair, tmp_path, capsys):
    """`--component mtp=<drafter>`: the spec's second component records the drafter's source, quantization, guards and
    config keys, source.json its files; the text component is as it is without it."""
    main, drafter = tiny_pair
    work, plain = tmp_path / "work", tmp_path / "plain"
    assert run("author", main, "-w", work, "--component", f"mtp={drafter}") == 0
    out = capsys.readouterr().out
    assert f"component mtp from {drafter}, 1 layer, prefill(S=64), extend(S=8), draft(S=1), head(S=1)" in out
    assert "mtp guards passed: drafter-checkpoint, mtp-one-layer" in out
    spec = json.loads((work / "authored" / "spec.json").read_text())
    jsonschema.validate(spec, SCHEMA)
    text, head = spec["components"]
    assert run("author", main, "-w", plain) == 0
    assert json.loads((plain / "authored" / "spec.json").read_text())["components"] == [text]
    assert (head["name"], head["kind"], head["mlx_module"]) == ("mtp", "draft",
                                                                "mlx_vlm.speculative.drafters.qwen3_5_mtp")
    assert head["source"] == {"repo": str(drafter), "revision": None, "config_sha256": "sha256:" + hashlib.sha256(
        (drafter / "config.json").read_bytes()).hexdigest()}
    assert head["quantization"] == {"mode": "affine", "bits": 4, "group_size": 64}
    assert head["guards"][-1] == "config-keys-accounted" and "text_config.hidden_size" in \
        head["config_keys"]["consumed"] and "block_size" in head["config_keys"]["ignored"]
    assert head["states"] == [{"kind": "kv", "layers": [0], "tensors": ["k", "v"], "shape_per_layer": [1, 2, "T", 64],
                               "dtype": "fp16", "capacity": "bucketed", "update": "positional"}]
    source = json.loads((work / "authored" / "source.json").read_text())
    weights = drafter / "model.safetensors"
    assert source["components"]["mtp"]["files"]["model.safetensors"] == {
        "bytes": weights.stat().st_size, "sha256": "sha256:" + hashlib.sha256(weights.read_bytes()).hexdigest()}
    assert source["components"]["mtp"]["reference"] == {"mlx-vlm": installed_version("mlx-vlm")}   # its parity's
    assert "components" not in json.loads((plain / "authored" / "source.json").read_text())


def test_a_verify_call_takes_the_rows_asked_for(tiny_pair, tmp_path, capsys):
    """`--verify-rows 4`: the text's verify entry point and the drafter's extend, which takes a verify call's rows, in 4
    rows each instead of the family's 8; the rest of the spec, and the spec without the option, as they are."""
    main, drafter = tiny_pair
    specs = []
    for name, asked in (("plain", ()), ("eight", ("--verify-rows", "8")), ("four", ("--verify-rows", "4"))):
        assert run("author", main, "-w", tmp_path / name, "--component", f"mtp={drafter}", *asked) == 0
        specs.append(json.loads((tmp_path / name / "authored" / "spec.json").read_text()))
        assert authoring.verify_rows(tmp_path / name / "authored" / "spec.json") == (4 if name == "four" else 8)
    assert "verify(S=4)" in capsys.readouterr().out
    plain, eight, four = specs
    jsonschema.validate(four, SCHEMA)
    assert plain == eight != four
    changed = [(c["name"], e["name"], e["seq_len"])
               for c, own in zip(four["components"], plain["components"], strict=True)
               for e, was in zip(c["entry_points"], own["entry_points"], strict=True) if e != was]
    assert changed == [("text", "verify", 4), ("mtp", "extend", 4)]
    for c in four["components"]:
        for e in c["entry_points"]:
            e["seq_len"] = 8 if e["name"] in ("verify", "extend") else e["seq_len"]
    assert four == plain


def test_rows_no_verify_call_takes_are_refused(tiny_pair, tmp_path, capsys):
    main, _ = tiny_pair
    for rows in ("1", "0", "-4"):
        assert run("author", main, "-w", tmp_path / "w", "--verify-rows", rows) == 1
        assert f"2 rows or more, not {rows}" in capsys.readouterr().err
    assert not (tmp_path / "w").exists()
    spec = authoring.author(main)
    spec.components[0].entry_points = [e for e in spec.components[0].entry_points if e.name != "verify"]
    with pytest.raises(ValueError, match="qwen3_5 model package has no verify entry point to give 4 rows"):
        registry.verifying(spec, 4)
    (tmp_path / "spec.json").write_text(spec.dumps())
    assert authoring.verify_rows(tmp_path / "spec.json") is None


def test_component_refusals_end_in_a_message(tiny_pair, tmp_path, capsys):
    main, drafter = tiny_pair
    work = tmp_path / "work"
    assert run("author", main, "-w", work, "--component", f"vision={drafter}") == 1
    assert "authors no component 'vision'" in capsys.readouterr().err
    (tmp_path / "other").mkdir()
    other = write_tiny_drafter(tmp_path / "other", tiny_drafter(rms_norm_eps=1e-5))
    assert run("author", main, "-w", work, "--component", f"mtp={other}") == 1
    assert "guard mtp-matches-model: rms_norm_eps differ" in capsys.readouterr().err
    assert run("author", main, "-w", work, "--component", f"mtp={drafter}", "--component", f"mtp={drafter}") == 2
    assert "a component is given twice" in capsys.readouterr().err
    assert run("author", main, "-w", work, "--component", f"mtp={tmp_path / 'missing'}") == 1
    assert "neither a directory nor a repo" in capsys.readouterr().err
    assert not work.exists()
    with pytest.raises(SystemExit):
        run("author", main, "-w", work, "--component", "mtp")


def test_a_failed_author_leaves_the_old_authored_whole(tmp_path, monkeypatch):
    """authored/ is built aside and renamed: when the checkpoint cannot be hashed (a file that goes unreadable, an
    interrupt) the old spec.json stays beside the old source.json, never a new spec beside a stale source; a later
    author replaces both."""
    (tmp_path / "tiny").mkdir()
    checkpoint = write_tiny(tmp_path / "tiny")
    work = tmp_path / "w"
    assert run("author", checkpoint, "-w", work) == 0
    before = {p.name: p.read_bytes() for p in (work / "authored").iterdir()}
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"]["rms_norm_eps"] = 1e-5
    (checkpoint / "config.json").write_text(json.dumps(config))

    def unreadable(directory):
        raise OSError("model.safetensors: Input/output error")
    with monkeypatch.context() as patched:
        patched.setattr(registry, "files_of", unreadable)
        assert run("author", checkpoint, "-w", work) == 1
    assert {p.name: p.read_bytes() for p in (work / "authored").iterdir()} == before
    assert sorted(p.name for p in work.iterdir()) == ["authored"]
    assert run("author", checkpoint, "-w", work) == 0
    after = {p.name: p.read_bytes() for p in (work / "authored").iterdir()}
    assert set(after) == set(before) and after["spec.json"] != before["spec.json"]
    assert after["source.json"] != before["source.json"] and sorted(p.name for p in work.iterdir()) == ["authored"]
