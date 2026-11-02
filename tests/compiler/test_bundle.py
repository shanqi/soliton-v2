"""`soliton package`, `inspect` and `verify` (stage 4 in 02-workflow.md; 12-bundle.md, ADR-034) on the tiny checkpoint:
the bundle's manifest matches its schema, its step programs are the lowered programs with every binding defined before
it is read, its packages are the workspace's (hard links), its embedding table is the checkpoint's bytes, and verify
finds a changed or missing file. Nothing runs on the Neural Engine here."""
import argparse
import json
import pathlib
import shutil
import struct

import jsonschema
import mlx.core as mx
import pytest

from soliton import bundle, cli, ir
from soliton.models.qwen3_5.tests.configs import write_tiny

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" /
                     "soliton-bundle.v1.schema.json").read_text())
SESSION = {"tokens", "position", "lengths"}


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in (cli.add_author, cli.add_trace, cli.add_lower, cli.add_package, cli.add_inspect, cli.add_verify):
        add(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


@pytest.fixture(scope="module")
def lowered(tmp_path_factory):
    checkpoint = write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)
    work = tmp_path_factory.mktemp("work") / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1", "--no-check") == 0
    assert run("lower", work) == 0
    return work, checkpoint


def residency(work, share=None, off=()):
    index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())
    return {pkg: {fn: ({"cpu": 1.0} if (pkg, fn) in off else share or {"neural_engine": 1.0})
                  for fn in info["functions"]} for pkg, info in index["packages"].items()}


@pytest.fixture(scope="module")
def packaged(lowered, tmp_path_factory):
    work, checkpoint = lowered
    root = tmp_path_factory.mktemp("bundle")
    (root / "residency.json").write_text(json.dumps(residency(work)))
    assert run("package", work, "-o", root / "tiny.soliton", "--residency", root / "residency.json") == 0
    return root / "tiny.soliton"


def test_the_manifest_matches_its_schema_and_names_every_function(packaged, lowered):
    work, _ = lowered
    manifest = json.loads((packaged / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "converted" and manifest["fidelity"]["mode"] == "exact"
    component = manifest["components"][0]
    functions = {(f["package"].rsplit("/", 1)[1], f["name"]): f for f in component["functions"]}
    assert set(functions) == {("sb00.mlpackage", "decode_t128"), ("sb00.mlpackage", "prefill_t128"),
                              *((f"head_0{j}.mlpackage", "head") for j in range(4))}
    assert {f["load"] for (_, name), f in functions.items() if name.startswith("prefill")} == {"on_demand"}
    assert {f["load"] for (_, name), f in functions.items() if not name.startswith("prefill")} == {"eager"}
    decode = functions["sb00.mlpackage", "decode_t128"]
    assert [s["name"] for s in decode["states"]] == [f"{k}_{i}" for i in range(3) for k in ("conv", "recurrent")]
    kinds = {s["kind"]: s for s in component["states"]}
    assert kinds["kv"]["shape_per_layer"][-1] == "T" and kinds["kv"]["buckets"] == [128]
    assert kinds["recurrent"]["scale"] == 256 and kinds["recurrent"]["layers"] == [0, 1, 2]
    for name in ("sb00.mlpackage", "compiled/sb00.mlmodelc"):           # hard links, no second copy
        made = next(p for p in sorted((work / "lowered" / "coreml" / name).rglob("*")) if p.is_file())
        assert (packaged / "components" / "text" / made.relative_to(work / "lowered" / "coreml")).stat().st_ino == \
            made.stat().st_ino


def test_step_programs_bind_every_value_before_it_is_read(packaged):
    """Each binding a step reads is a session input, a persistent state or written by an earlier step; decode ends in
    the head, its shards' logits merged and sampled, and prefill in the stack's KV stores."""
    component = json.loads((packaged / "manifest.json").read_text())["components"][0]
    states = {f"{s['kind'] if s['kind'] != 'kv' else t}[{layer}]" for s in component["states"] for layer in s["layers"]
              for t in (("kv_k", "kv_v") if s["kind"] == "kv" else (s["kind"],))}
    inputs = {(f["package"].rsplit("/", 1)[1].removesuffix(".mlpackage"), f["name"]): f for f in component["functions"]}

    def names(bindings):
        return [bindings] if isinstance(bindings, str) else list(bindings.values() if isinstance(bindings, dict)
                                                                 else bindings)
    for program, steps in component["step_programs"].items():
        defined = SESSION | states
        for step in steps:
            for b in names(step.get("in", [])) + step.get("states", []):
                assert b in defined, (program, step["op"], b)
            if step["op"] == "predict":
                f = inputs[tuple(step["function"].split("."))]
                assert set(step["in"]) == {i["name"] for i in f["inputs"]}
                assert set(step["out"]) == {o["name"] for o in f["outputs"]}
            defined |= set(names(step.get("out", [])))
        ops = [s["op"] for s in steps]
        assert ops[0] == "host.embedding_lookup"
        if program == "decode":
            assert ops[-2:] == ["host.logits_merge", "host.sample"] and ops.count("predict") == 5
        else:
            assert ops.count("predict") == 1 and ops[-1] == "host.kv_store"


def test_host_data_is_the_checkpoints(packaged, lowered):
    """The embedding table byte for byte as the checkpoint stores it, and the tokenizer files as they are."""
    work, checkpoint = lowered
    store = ir.WeightStore(checkpoint)
    path = packaged / "host" / "embedding" / "embedding.safetensors"
    data = path.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + n])
    assert set(header) == {f"language_model.model.embed_tokens.{k}" for k in ("weight", "scales", "biases")}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        assert data[8 + n + begin:8 + n + end] == store.raw(name).tobytes(), name
    described = json.loads((packaged / "host" / "embedding" / "embedding.json").read_text())
    assert described["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (packaged / "tokenizer" / name).read_bytes() == (checkpoint / name).read_bytes()


def test_verify_finds_a_changed_or_missing_file(packaged, tmp_path, capsys):
    assert run("verify", packaged) == 0 and run("inspect", packaged) == 0
    assert "converted" in capsys.readouterr().out
    copy = tmp_path / "copy.soliton"
    shutil.copytree(packaged, copy)
    with open(copy / "tokenizer" / "tokenizer.json", "a") as f:
        f.write(" ")
    assert run("verify", copy) == 1 and "content hash differs" in capsys.readouterr().err
    shutil.rmtree(copy / "components" / "text" / "head_00.mlpackage")
    assert any("no package components/text/head_00.mlpackage" in p for p in bundle.verify(copy))


def test_a_function_off_the_neural_engine_degrades_the_bundle_and_a_missing_plan_is_refused(lowered, tmp_path, capsys):
    work, _ = lowered
    (tmp_path / "residency.json").write_text(json.dumps(residency(work, off={("sb00", "decode_t128")})))
    assert run("package", work, "-o", tmp_path / "b.soliton", "--residency", tmp_path / "residency.json") == 0
    manifest = json.loads((tmp_path / "b.soliton" / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "degraded" and manifest["degraded_reasons"] == ["sb00.decode_t128 is planned "
                                                                                 "{'cpu': 1.0}"]
    partial = residency(work)
    del partial["head_02"]
    (tmp_path / "residency.json").write_text(json.dumps(partial))
    assert run("package", work, "-o", tmp_path / "b.soliton", "--residency", tmp_path / "residency.json") == 1
    assert "no planned residency for head_02.head" in capsys.readouterr().err
    assert json.loads((tmp_path / "b.soliton" / "manifest.json").read_text())["status"] == "degraded"   # kept
    assert not (tmp_path / "b.soliton.partial").exists()
