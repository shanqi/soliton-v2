"""`soliton package`, `inspect` and `verify` (stage 4 in 02-workflow.md; 12-bundle.md, ADR-034) on tiny checkpoints:
the bundle's manifest matches its schema; its step programs are the lowered programs, one per entry point and KV
capacity, every binding defined before it is read and each segment's states its own layers'; its packages are the
workspace's (hard links) and its host data the authored checkpoint's; a degraded bundle, a residency planned for other
packages or a path that is not a bundle is refused; verify finds a changed or missing file. Nothing runs on the Neural
Engine here."""
import argparse
import json
import pathlib
import shutil
import struct

import jsonschema
import mlx.core as mx
import pytest

from soliton import bundle, cli, ir
from soliton.models.gemma4.tests import configs as gemma4_configs
from soliton.models.qwen3_5.tests.configs import write_tiny, write_tiny_drafter
from soliton_harness import placement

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


def workspace(root, *shapes, check=True, files=None, lower=(), drafter=False, write=write_tiny, **config):
    """A tiny checkpoint (`write`'s, with `files` added before authoring; with a drafter checkpoint of its MTP head
    as the `mtp` component) authored, traced and lowered in root/w (with the `lower` options)."""
    (root / "tiny").mkdir(parents=True)
    checkpoint = write(root / "tiny", mx.bfloat16, **config)
    for name, text in (files or {}).items():
        (checkpoint / name).write_text(text)
    work = root / "w"
    if drafter:
        (root / "drafter").mkdir()
        write_tiny_drafter(root / "drafter", dtype=mx.bfloat16)
    assert run("author", checkpoint, "-w", work, *(("--component", f"mtp={root / 'drafter'}") if drafter else ())) == 0
    assert run("trace", checkpoint, "-w", work, *(a for s in shapes for a in ("--shape", s)),
               *(() if check else ("--no-check",))) == 0
    assert run("lower", work, *lower) == 0
    return work, checkpoint


def residency(work, off=()):
    """A residency file as `soliton placement --plan-all` writes it, every function wholly on the Neural Engine but
    those in `off`."""
    coreml = work / "lowered" / "coreml"
    index = json.loads((coreml / "functions.json").read_text())
    return {"format": "soliton-residency", "format_version": 1, "packages": {
        pkg: {"compiled_digest": bundle.tree_digest(coreml / info["compiled"]),
              "functions": {fn: {"cpu": 1.0} if (pkg, fn) in off else {"neural_engine": 1.0}
                            for fn in info["functions"]}}
        for pkg, info in index["packages"].items()}}


def package(work, out, plan, *flags):
    (out.parent / "residency.json").write_text(json.dumps(plan))
    return run("package", work, "-o", out, "--residency", out.parent / "residency.json", *flags)


@pytest.fixture(scope="module")
def lowered(tmp_path_factory):
    return workspace(tmp_path_factory.mktemp("one"), "decode=1,128", "prefill=64,128", "head=1")


@pytest.fixture(scope="module")
def packaged(lowered, tmp_path_factory):
    work, _ = lowered
    out = tmp_path_factory.mktemp("bundle") / "tiny.soliton"
    assert package(work, out, residency(work)) == 0
    return out


def bindings(value):
    return [value] if isinstance(value, str) else list(value.values() if isinstance(value, dict) else value)


def defined_before_read(component, given=frozenset()):
    """Every program's bindings are session inputs, persistent states, earlier steps' outputs or those `given` (the
    driver's)."""
    states = {f"{n}[{layer}]" for s in component["states"] for n in s["names"] for layer in s["layers"]}
    for program, steps in component["step_programs"].items():
        defined = SESSION | states | set(given)
        for step in steps:
            for b in bindings(step.get("in", [])) + step.get("states", []):
                assert b in defined, (program, step["op"], b)
            defined |= set(bindings(step.get("out", [])))


def test_the_manifest_matches_its_schema_and_names_every_function(packaged, lowered):
    work, _ = lowered
    manifest = json.loads((packaged / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "converted" and manifest["fidelity"]["mode"] == "exact"
    assert manifest["eos_token_ids"] == []          # the tiny checkpoint names none
    component = manifest["components"][0]
    functions = {(f["package"].rsplit("/", 1)[1], f["name"]): f for f in component["functions"]}
    assert set(functions) == {("sb00.mlpackage", "decode_t128"), ("sb00.mlpackage", "prefill_t128"),
                              *((f"head_0{j}.mlpackage", "head") for j in range(4))}
    assert {f["load"] for (_, name), f in functions.items() if name.startswith("prefill")} == {"on_demand"}
    assert {f["load"] for (_, name), f in functions.items() if not name.startswith("prefill")} == {"eager"}
    assert not any(f.get("states") for f in functions.values())            # inputs and outputs, no Core ML state
    states = [f"{k}_{i}" for i in range(3) for k in ("conv", "recurrent", "recurrent_lo")]     # two-part, the default
    ports = {k: [p["name"] for p in functions["sb00.mlpackage", "decode_t128"][k]] for k in ("inputs", "outputs")}
    assert [n for n in ports["inputs"] if n in states] == states
    assert {f"{n}_next" for n in states} <= set(ports["outputs"])
    kinds = {s["kind"]: s for s in component["states"]}
    assert kinds["kv"]["names"] == ["kv_k", "kv_v"] and kinds["kv"]["shape_per_layer"][-1] == "T"
    assert kinds["kv"]["buckets"] == [128] and kinds["recurrent"]["scale"] == 256
    assert set(component["step_programs"]) == {"decode_t128", "prefill_t128"}
    for name in ("sb00.mlpackage", "compiled/sb00.mlmodelc"):           # hard links, no second copy
        made = next(p for p in sorted((work / "lowered" / "coreml" / name).rglob("*")) if p.is_file())
        assert (packaged / "components" / "text" / made.relative_to(work / "lowered" / "coreml")).stat().st_ino == \
            made.stat().st_ino


def carried(step):
    """The conv and recurrent states a `predict` step takes, in order, each of which it returns to the same binding."""
    states = [b for b in step["in"].values() if b.startswith(("conv[", "recurrent"))]
    assert "states" not in step and set(states) == {b for b in step["out"].values()
                                                    if b.startswith(("conv[", "recurrent"))}
    return states


def test_step_programs_bind_every_value_before_it_is_read(packaged):
    """Decode ends in the head, its shards' logits merged and sampled; prefill in the stack's KV stores; the segment
    takes its blocks' states and returns each one's next value to the same binding."""
    component = json.loads((packaged / "manifest.json").read_text())["components"][0]
    defined_before_read(component)
    functions = {f"{f['package'].rsplit('/', 1)[1].removesuffix('.mlpackage')}.{f['name']}": f
                 for f in component["functions"]}
    for program, steps in component["step_programs"].items():
        ops = [s["op"] for s in steps]
        assert ops[0] == "host.embedding_lookup"
        predicts = [s for s in steps if s["op"] == "predict"]
        for p in predicts:
            f = functions[p["function"]]
            assert set(p["in"]) == {i["name"] for i in f["inputs"]}
            assert set(p["out"]) == {o["name"] for o in f["outputs"]}
        assert carried(predicts[0]) == [f"{k}[{i}]" for i in range(3)                   # two-part, the default
                                        for k in ("conv", "recurrent", "recurrent_lo")]
        if program.startswith("decode"):
            assert ops[-2:] == ["host.logits_merge", "host.sample"] and len(predicts) == 5
            assert {p["in"]["hidden"] for p in predicts[1:]} == {"h_out"}
        else:
            assert len(predicts) == 1 and ops[-1] == "host.kv_store"


@pytest.fixture(scope="module")
def verifying(tmp_path_factory):
    """The tiny checkpoint with verify (S = 8) and its `states` variant, the head at one row and at eight, packaged."""
    root = tmp_path_factory.mktemp("verify")
    work, _ = workspace(root, "decode=1,128", "prefill=64,128", "verify=8,128", "head=1", "head=8",
                        lower=("--verify-states",))
    out = root / "tiny.soliton"
    assert package(work, out, residency(work)) == 0
    return out


def test_verify_programs_end_in_the_head_at_their_rows(verifying):
    """verify_t128 and its `states` variant (ADR-042): eight rows through the segment, whose hidden rows are `h_out`
    (as decode's and prefill's are, for a drafter), then the head at eight rows (`head_s8` in every head package), the
    shards' logits merged and sampled row by row; the variant's segment also gives each DeltaNet block's rows of
    states, bound by block. Every verify function loads eagerly; the manifest matches its schema."""
    manifest = json.loads((verifying / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    component = manifest["components"][0]
    defined_before_read(component)
    functions = {f"{f['package'].rsplit('/', 1)[1].removesuffix('.mlpackage')}.{f['name']}": f
                 for f in component["functions"]}
    assert set(functions) == {"sb00.decode_t128", "sb00.prefill_t128", "sb00.verify_t128", "sb00.verify_states_t128",
                              *(f"head_0{j}.{n}" for j in range(4) for n in ("head", "head_s8"))}
    assert set(component["step_programs"]) == {"decode_t128", "prefill_t128", "verify_t128", "verify_states_t128"}
    assert {functions[k]["load"] for k in functions if "verify" in k or "head" in k} == {"eager"}
    states = {s["kind"]: s for s in component["states"]}
    conv, recurrent = states["conv"]["shape_per_layer"], states["recurrent"]["shape_per_layer"]
    for name in ("verify_t128", "verify_states_t128"):
        steps = component["step_programs"][name]
        ops = [s["op"] for s in steps]
        predicts = [s for s in steps if s["op"] == "predict"]
        assert ops[0] == "host.embedding_lookup" and steps[0]["attrs"]["shape"][-1] == 8
        assert ops[-2:] == ["host.logits_merge", "host.sample"]
        assert [p["function"] for p in predicts] == [f"sb00.{name}", *(f"head_0{j}.head_s8" for j in range(4))]
        assert predicts[0]["out"]["hidden_out"] == "h_out" and {p["in"]["hidden"] for p in predicts[1:]} == {"h_out"}
        assert next(s for s in steps if s["op"] == "host.make_mask")["kind"] == "verify"
        assert {i["name"]: i["shape"] for i in functions[f"sb00.{name}"]["inputs"]}["hidden"][-1] == 8
    assert component["step_programs"]["prefill_t128"][-1]["op"] == "host.kv_store"
    outputs = {o["name"]: o["shape"] for o in functions["sb00.verify_states_t128"]["outputs"]}
    rows = {n: s for n, s in outputs.items() if "rows" in n}
    assert rows == {**{n: [1, conv[3], 1, conv[1] - 1 + 8] for n in ("conv_rows", "conv_rows_1", "conv_rows_2")},
                    **{n: [*recurrent[:3], recurrent[3] * 8] for n in ("recurrent_rows", "recurrent_rows_1",
                                                                        "recurrent_rows_2")}}
    out = next(s for s in component["step_programs"]["verify_states_t128"] if s["op"] == "predict")["out"]
    assert sorted(b for n, b in out.items() if "rows" in n) == sorted(f"{k}_rows_{L}" for k in ("conv", "recurrent")
                                                                      for L in range(3))


def test_host_data_is_the_checkpoints(packaged, lowered):
    """The embedding table byte for byte as the checkpoint stores it, its format in the lookup step, and the tokenizer
    files as they are."""
    _, checkpoint = lowered
    store = ir.WeightStore(checkpoint)
    data = (packaged / "host" / "embedding" / "embedding.safetensors").read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + n])
    assert set(header) == {f"language_model.model.embed_tokens.{k}" for k in ("weight", "scales", "biases")}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        assert data[8 + n + begin:8 + n + end] == store.raw(name).tobytes(), name
    component = json.loads((packaged / "manifest.json").read_text())["components"][0]
    lookup = component["step_programs"]["decode_t128"][0]
    assert lookup["attrs"]["format"] == {"kind": "affine", "bits": 4, "group_size": 64}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (packaged / "tokenizer" / name).read_bytes() == (checkpoint / name).read_bytes()


def test_verify_finds_a_changed_or_missing_file_and_ignores_finders(packaged, tmp_path, capsys):
    assert run("verify", packaged) == 0 and run("inspect", packaged) == 0
    assert "converted" in capsys.readouterr().out
    copy = tmp_path / "copy.soliton"
    shutil.copytree(packaged, copy)
    (copy / "tokenizer" / ".DS_Store").write_bytes(b"\0")
    assert bundle.verify(copy) == []
    with open(copy / "tokenizer" / "tokenizer.json", "a") as f:
        f.write(" ")
    assert run("verify", copy) == 1 and "content hash differs" in capsys.readouterr().err
    shutil.rmtree(copy / "components" / "text" / "head_00.mlpackage")
    assert any("no package components/text/head_00.mlpackage" in p for p in bundle.verify(copy))


def test_verify_says_where_the_schemas_are_read_from_when_there_are_none(tmp_path, monkeypatch, capsys):
    """The packages hold no copy of the schemas: an install that is not editable finds none beside itself, and the
    error has to say so, not read as a fault of the bundle. $SOLITON_SCHEMAS names them, as it does for the harness."""
    schemas = pathlib.Path(__file__).resolve().parents[2] / "schemas"
    (tmp_path / "b.soliton").mkdir()
    (tmp_path / "b.soliton" / "manifest.json").write_text("{}")
    monkeypatch.setenv("SOLITON_SCHEMAS", str(tmp_path / "missing"))
    assert run("verify", tmp_path / "b.soliton") == 1
    err = capsys.readouterr().err
    assert f"no bundle schema at {tmp_path / 'missing' / 'soliton-bundle.v1.schema.json'}" in err
    assert "$SOLITON_SCHEMAS" in err and "editable install" in err
    monkeypatch.setenv("SOLITON_SCHEMAS", str(schemas))
    assert cli.bundle_schema() == schemas / "soliton-bundle.v1.schema.json"
    assert run("verify", tmp_path / "b.soliton") == 1 and "manifest: " in capsys.readouterr().err
    monkeypatch.delenv("SOLITON_SCHEMAS")
    assert cli.bundle_schema() == schemas / "soliton-bundle.v1.schema.json"


def test_a_degraded_bundle_needs_leave_and_a_plan_for_other_packages_is_refused(lowered, tmp_path, capsys):
    work, _ = lowered
    out = tmp_path / "b.soliton"
    assert package(work, out, residency(work, off={("sb00", "decode_t128")})) == 1
    assert "would be degraded: sb00.decode_t128 is planned {'cpu': 1.0}" in capsys.readouterr().err
    assert package(work, out, residency(work, off={("sb00", "decode_t128")}), "--allow-degraded") == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "degraded" and manifest["degraded_reasons"] == ["sb00.decode_t128 is planned "
                                                                                 "{'cpu': 1.0}"]
    stale = residency(work)
    stale["packages"]["head_02"]["compiled_digest"] = "sha256:" + "0" * 64
    assert package(work, out, stale) == 1
    assert "planned for another build of head_02" in capsys.readouterr().err
    assert json.loads((out / "manifest.json").read_text())["status"] == "degraded"       # the old bundle stays
    assert not (tmp_path / "b.soliton.partial").exists()
    del stale["packages"]["head_02"]
    assert package(work, out, stale) == 1 and "no planned residency for head_02.head" in capsys.readouterr().err


def test_only_a_bundle_is_replaced(lowered, tmp_path, capsys):
    work, _ = lowered
    (tmp_path / "notes.soliton").mkdir()
    (tmp_path / "notes.soliton" / "notes.txt").write_text("x")
    assert package(work, tmp_path / "notes.soliton", residency(work)) == 1
    assert "exists and is not a bundle" in capsys.readouterr().err
    assert (tmp_path / "notes.soliton" / "notes.txt").read_text() == "x"
    assert package(work, tmp_path / "bundle", residency(work)) == 1 and "ends in .soliton" in capsys.readouterr().err


def test_two_segments_at_two_capacities(tmp_path, capsys):
    """Eight layers (two segments) traced unchecked at two KV capacities: a step program per entry point and capacity,
    each calling its capacity's functions; the hidden rows pass from segment to segment and on to the head; each
    segment's states are its own blocks'; unchecked traces degrade the bundle; host data changed since authoring is
    refused."""
    work, checkpoint = workspace(tmp_path / "two", "decode=1,128", "decode=1,256", "prefill=64,128", "head=1",
                                 check=False, num_hidden_layers=8,
                                 layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2)
    out = tmp_path / "two.soliton"
    assert package(work, out, residency(work)) == 1
    assert "replay checks were skipped" in capsys.readouterr().err
    assert package(work, out, residency(work), "--allow-degraded") == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    component = manifest["components"][0]
    assert set(component["step_programs"]) == {"decode_t128", "decode_t256", "prefill_t128"}
    defined_before_read(component)
    for program, steps in component["step_programs"].items():
        capacity = program.rpartition("_t")[2]
        predicts = [s for s in steps if s["op"] == "predict"]
        segments = [p for p in predicts if p["function"].startswith("sb")]
        assert [p["function"] for p in segments] == [f"sb0{s}.{program}" for s in range(2)], program
        assert segments[1]["in"]["hidden"] == segments[0]["out"]["hidden_out"]
        assert carried(segments[1]) == [f"{k}[{i}]" for i in (4, 5, 6)                  # two-part, the default
                                        for k in ("conv", "recurrent", "recurrent_lo")]
        stores = [s for s in steps if s["op"] == "host.kv_store"]
        assert {s["out"][0] for s in stores} == {f"kv_{t}[{L}]" for t in "kv" for L in (3, 7)}
        if program.startswith("decode"):
            assert {p["in"]["hidden"] for p in predicts[2:]} == {"h_out"} and len(predicts) == 6
            assert {s["attrs"]["capacity"] for s in steps if s["op"] == "host.make_mask"} == {int(capacity)}
    (checkpoint / "tokenizer.json").write_text('{"changed": true}')
    assert package(work, out, residency(work), "--allow-degraded") == 1
    assert "not the file the workspace was authored from" in capsys.readouterr().err


def test_a_bundle_holds_every_table_and_kv_shape_its_spec_declares(tmp_path, capsys):
    """The gemma4 bundle: the per-layer embeddings' table beside the token embeddings', each byte for byte the
    checkpoint's; every lookup scales its rows, so names its table, and a block's own rows are its columns of the
    second; the stack's two readers of the token rows share one lookup; a KV state per shape; no one RoPE for the
    pipeline, whose blocks rotate by two. A lookup's table that is gone, or outside the bundle, is a problem."""
    work, checkpoint = workspace(tmp_path / "g", "decode=1,128", "prefill=64,128", "head=1",
                                 write=gemma4_configs.write_tiny)
    out = tmp_path / "g.soliton"
    assert package(work, out, residency(work)) == 0 and run("verify", out) == 0 and run("inspect", out) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    store, sizes = ir.WeightStore(checkpoint), 0
    for directory, parameter in (("embedding", "embed_tokens"), ("layer_tokens", "embed_tokens_per_layer")):
        data = (out / "host" / directory / "embedding.safetensors").read_bytes()
        (n,) = struct.unpack("<Q", data[:8])
        header = json.loads(data[8:8 + n])
        assert set(header) == {f"language_model.model.{parameter}.{k}" for k in ("weight", "scales", "biases")}
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            assert data[8 + n + begin:8 + n + end] == store.raw(name).tobytes(), name
            sizes += end - begin
    assert manifest["footprint"]["host_bytes"] == sizes
    component = manifest["components"][0]
    defined_before_read(component)
    assert [(s["kind"], s["layers"], s["shape_per_layer"], s["names"]) for s in component["states"]] == [
        ("kv", [0, 1, 3, 4], [1, 64, 1, "T"], ["kv_k", "kv_v"]), ("kv", [2, 5], [1, 128, 1, "T"], ["kv_k", "kv_v"])]
    for steps in component["step_programs"].values():
        first, *rest = [s for s in steps if s["op"] == "host.embedding_lookup"]
        assert steps[0] == first and first["out"] == "h" and first["table"] == "host/embedding"
        assert first["attrs"]["scale"] == 16.0 and "columns" not in first["attrs"]
        assert [(s["out"], s["table"], s["attrs"]["scale"], s["attrs"]["columns"]) for s in rest] == [
            (f"layer_embeddings_{L}", "host/layer_tokens", 8.0, [64 * L, 64 * (L + 1)]) for L in range(12)]
        segments = [s for s in steps if s["op"] == "predict" and s["function"].startswith("sb")]
        assert len(segments) == 4 and {s["in"]["embeddings"] for s in segments} == {"h"}
        assert [sorted(b for b in s["in"].values() if b.startswith("kv")) for s in segments] == [
            ["kv_k[2]", "kv_v[2]"], *[["kv_k[5]", "kv_v[5]"]] * 3]       # the last two share the second's
        assert len([s for s in steps if s["op"] == "host.kv_window"]) == 8
    assert manifest["pipelines"][0]["host"] == {"embedding": "host/embedding"}
    steps = component["step_programs"]["decode_t128"]
    steps[1]["table"] = "../g"
    (out / "manifest.json").write_text(json.dumps(manifest))
    assert any("lookups: ../g leaves the bundle" in p for p in bundle.verify(out))
    shutil.rmtree(out / "host" / "layer_tokens")
    assert any("lookups: no host data host/layer_tokens" in p for p in bundle.verify(out))


def test_a_spec_whose_tables_the_programs_cannot_use_is_refused(lowered):
    """No declared table of the hidden rows, and a table of rows by block for a stack that takes none."""
    with pytest.raises(bundle.BundleError, match="must hold the token rows"):
        bundle._tables({"host_tables": [{"name": "a", "parameter": "p", "rows": "layer_embeddings", "columns": 4}]})
    tables = bundle._tables({"host_tables": [{"name": "t", "parameter": "p", "rows": "hidden"},
                                             {"name": "a", "parameter": "q", "rows": "layer_embeddings",
                                              "columns": 4}]})
    assert [t["path"] for t in tables] == ["host/embedding", "host/a"]
    work, _ = lowered
    program = ir.loads((work / "lowered" / "text" / "decode@S1,T128.ir.json").read_text()).functions[0]
    with pytest.raises(bundle.BundleError, match="takes no layer_embeddings, which the spec's host table a makes"):
        bundle._lookups(program, [{**t, "format": {"kind": "fp16"}} for t in tables])
    picture = [{"token": 5}]                # a lookup that takes rows from the caller names its table, as a scaled one
    (step,), _ = bundle._lookups(program, [{**tables[0], "format": {"kind": "fp16"}, "placeholders": picture}])
    assert step["table"] == "host/embedding" and step["attrs"]["placeholders"] == picture
    (step,), _ = bundle._lookups(program, [{**tables[0], "format": {"kind": "fp16"}}])
    assert "table" not in step and "placeholders" not in step["attrs"]


def test_the_harness_digests_a_package_as_the_bundle_writer_does(lowered):
    """`soliton placement --plan-all` and `soliton package` compute one digest per compiled package."""
    work, _ = lowered
    compiled = work / "lowered" / "coreml" / "compiled" / "sb00.mlmodelc"
    assert placement.tree_digest(compiled) == bundle.tree_digest(compiled)



def test_sampling_defaults_come_from_the_authored_generation_config(lowered, tmp_path, capsys):
    """generation_config.json gives the manifest's sampling defaults and end-of-text ids when it was authored; one
    added, changed or removed since is refused. The sample step names no method: the session's sampler applies."""
    work, checkpoint = lowered
    added = checkpoint / "generation_config.json"
    added.write_text(json.dumps({"temperature": 1.5}))
    try:
        assert package(work, tmp_path / "a.soliton", residency(work)) == 1
        assert "was added after the workspace was authored" in capsys.readouterr().err
    finally:
        added.unlink()
    config = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "do_sample": True, "eos_token_id": [7, 1]}
    work, checkpoint = workspace(tmp_path / "g", "decode=1,128", "head=1",
                                 files={"generation_config.json": json.dumps(config)})
    assert package(work, tmp_path / "g.soliton", residency(work)) == 0
    manifest = json.loads((tmp_path / "g.soliton" / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["sampling_defaults"] == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert manifest["eos_token_ids"] == [1, 7]
    sample = manifest["components"][0]["step_programs"]["decode_t128"][-1]
    assert sample == {"op": "host.sample", "in": "logits", "out": "next_token"}
    (checkpoint / "generation_config.json").write_text(json.dumps({**config, "temperature": 1.5}))
    assert package(work, tmp_path / "g.soliton", residency(work)) == 1
    assert "not the file the workspace was authored from" in capsys.readouterr().err
    (checkpoint / "generation_config.json").unlink()
    assert package(work, tmp_path / "g.soliton", residency(work)) == 1
    assert "was removed after the workspace was authored" in capsys.readouterr().err


def test_the_end_of_text_ids_are_mlx_lms(tmp_path):
    """As mlx-lm's `load` takes them: config.json's top-level `eos_token_id` (0 too), replaced by
    generation_config.json's where that names one; none without either (the tiny checkpoint, and the 0.8B, whose config
    names one only in its text config); a file that is not the authored one is refused."""
    def source(*names):
        return {"files": {n: {"sha256": "sha256:" + bundle.file_digest(tmp_path / n)} for n in names}}

    def write(name, config):
        (tmp_path / name).write_text(json.dumps(config))

    assert bundle._eos_ids(source(), tmp_path) == []
    write("config.json", {"text_config": {"eos_token_id": 3}})
    assert bundle._eos_ids(source("config.json"), tmp_path) == []
    write("config.json", {"eos_token_id": 0})
    assert bundle._eos_ids(source("config.json"), tmp_path) == [0]
    write("config.json", {"eos_token_id": 3})
    assert bundle._eos_ids(source("config.json"), tmp_path) == [3]
    write("generation_config.json", {"eos_token_id": [7, 1, 7]})
    assert bundle._eos_ids(source("config.json", "generation_config.json"), tmp_path) == [1, 7]
    for unnamed in ({"temperature": 0.6}, {"eos_token_id": 0}, {"eos_token_id": []}):
        write("generation_config.json", unnamed)
        assert bundle._eos_ids(source("config.json", "generation_config.json"), tmp_path) == [3], unnamed
    with pytest.raises(bundle.BundleError, match="not the file the workspace was authored from"):
        bundle._eos_ids(source("generation_config.json"), tmp_path)


def test_a_palettized_bundle_records_its_mode_and_calibration(tmp_path, capsys):
    """The manifest's fidelity mode is the lowering's, every projection taller than 32k rows palettized and the
    DeltaNet gates fp16 in reports/weights.json; provenance/ holds the calibration statistics' record."""
    from test_lower_stage import calibration_file

    root = tmp_path / "lut"
    work, _ = workspace(root, "decode=1,128", "prefill=64,128", "head=1")
    stats = calibration_file(tmp_path / "stats.safetensors", work)
    assert run("lower", work, "--mode", "lut4-g32", "--calibration", stats) == 0
    out = tmp_path / "lut.soliton"
    assert package(work, out, residency(work)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["fidelity"]["mode"] == "lut4-g32"
    encodings = json.loads((out / manifest["fidelity"]["encodings"]).read_text()).values()
    affine = {e["path"].rsplit(".", 2)[-2]: e["target_encoding"] for e in encodings
              if e["source_format"]["kind"] == "affine"}
    assert {k for k, v in affine.items() if v == "fp16"} == {"in_proj_a", "in_proj_b"}
    assert set(affine.values()) == {"lut4-g32", "fp16"}
    record = json.loads((out / "provenance" / "calibration.json").read_text())
    assert record["format"] == "soliton-calibration" and record["file"] == "stats.safetensors"
    assert bundle.verify(out) == []
    assert bundle._mode([{"target_encoding": e} for e in ("fp16", "exact", "lut4-g32")]) == "mixed"
    assert bundle._mode([{"target_encoding": "fp16"}]) == "fp16"


@pytest.mark.parametrize("mode", ["lut4-g32", "fp16"])
def test_a_bundle_with_an_int8_head_is_mixed(tmp_path, mode):
    """`--int8 lm_head` beside lut4-g32 or fp16: the manifest's fidelity mode is `mixed`, reports/weights.json holds the
    head int8-pc and every other projection as the mode holds it, and the bundle verifies. An fp16 model with an
    int8-pc head has an int8-pc model's encodings (whose DeltaNet gates are fp16 too): the mode comes from the
    lowering's record in functions.json."""
    from test_lower_stage import calibration_file

    root = tmp_path / "mixed"
    work, _ = workspace(root, "decode=1,128", "prefill=64,128", "head=1")
    stats = ("--calibration", calibration_file(tmp_path / "stats.safetensors", work)) if mode == "lut4-g32" else ()
    assert run("lower", work, "--mode", mode, *stats, "--int8", "lm_head") == 0
    out = tmp_path / "mixed.soliton"
    assert package(work, out, residency(work)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["fidelity"]["mode"] == "mixed"
    encodings = json.loads((out / manifest["fidelity"]["encodings"]).read_text()).values()
    affine = {e["path"].rsplit(".", 2)[-2]: e["target_encoding"] for e in encodings
              if e["source_format"]["kind"] == "affine"}
    assert affine.pop("lm_head") == "int8-pc"
    assert {k for k, v in affine.items() if v == "fp16"} >= {"in_proj_a", "in_proj_b"}
    assert set(affine.values()) == {mode, "fp16"}
    assert bundle.verify(out) == []


def test_the_bundles_mode_reads_the_lowerings_int8_selectors():
    scaled = [{"target_encoding": e} for e in ("fp16", "int8-pc")]
    assert bundle._mode(scaled) == "int8-pc"                                        # no record: the encodings alone
    assert bundle._mode(scaled, {"mode": "int8-pc", "int8": []}) == "int8-pc"
    assert bundle._mode(scaled, {"mode": "int8-pc", "int8": ["lm_head"]}) == "int8-pc"
    for mode in ("fp16", "exact", "lut4-g32"):      # a model whose only native projection is its int8-pc head
        assert bundle._mode(scaled, {"mode": mode, "int8": ["lm_head"]}) == "mixed", mode
    assert bundle._mode([{"target_encoding": "fp16"}], {"mode": "fp16", "int8": ["lm_head"]}) == "fp16"  # none chosen
    assert bundle._mode([{"target_encoding": e} for e in ("fp16", "lut4-g32")], {"mode": "lut4-g32", "int8": []}) \
        == "lut4-g32"
    for kinds in (("lut4-g16-pc",), ("fp16", "lut4-g16-pc"), ("fp16", "lut4-g16-pc", "int8-pc")):   # tables and scales
        assert bundle._mode([{"target_encoding": e} for e in kinds], {"mode": "lut4-g16-pc", "int8": []}) == "mixed"


@pytest.fixture(scope="module")
def drafted(tmp_path_factory):
    """The tiny checkpoint with its MTP drafter as the `mtp` component (prefill, extend, draft, its bare head at one row
    and at eight) beside decode and the head, lowered in `exact`, packaged."""
    root = tmp_path_factory.mktemp("drafted")
    work, _ = workspace(root, "decode=1,128", "head=1", "mtp.prefill=64,128", "mtp.extend=8,128", "mtp.draft=1,128",
                        "mtp.head=1", "mtp.head=8", drafter=True)
    out = root / "tiny.soliton"
    assert package(work, out, residency(work)) == 0
    return out


def test_the_drafter_is_a_component_of_its_own_that_no_pipeline_runs(drafted, capsys):
    """components/mtp/ holds its packages; its programs' token rows are the embedding lookup's (`e`), their hidden
    rows the driver's (`h`), extend and draft end in its bare head at their rows and sampling, prefill in the KV
    writes; its masks are those of the text's entry points of their rows. The chat pipeline runs the text alone, the
    fidelity mode is the text's (`exact`, beside the drafter's lut4-g32 head) and the report keys the drafter's weights
    by its name. The manifest matches its schema and soliton verify passes."""
    manifest = json.loads((drafted / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    text, mtp = manifest["components"]
    assert (text["name"], text["kind"], mtp["name"], mtp["kind"]) == ("text", "decoder", "mtp", "draft")
    defined_before_read(text)
    defined_before_read(mtp, given={"h"})
    assert sorted((drafted / "components" / "mtp").iterdir()) and all(
        f["package"].startswith("components/mtp/mtp_") for f in mtp["functions"])
    functions = {f"{f['package'].rsplit('/', 1)[1].removesuffix('.mlpackage')}.{f['name']}" for f in mtp["functions"]}
    assert functions == {"mtp_sb00.prefill_t128", "mtp_sb00.extend_t128", "mtp_sb00.draft_t128",
                         *(f"mtp_head_0{j}.{n}" for j in range(4) for n in ("head", "head_s8"))}
    assert set(mtp["step_programs"]) == {"prefill_t128", "extend_t128", "draft_t128"}
    assert mtp["states"] == [{"kind": "kv", "layers": [0], "shape_per_layer": [1, 128, 1, "T"], "dtype": "fp16",
                              "names": ["kv_k", "kv_v"], "buckets": [128], "pattern": "readonly_io"}]
    for name, mask, head in (("prefill_t128", "prefill", None), ("extend_t128", "verify", "head_s8"),
                             ("draft_t128", "decode", "head")):
        steps = mtp["step_programs"][name]
        assert steps[0]["op"] == "host.embedding_lookup" and steps[0]["out"] == "e"
        call = next(s for s in steps if s["op"] == "predict")
        assert call["in"]["hidden"] == "h" and call["in"]["embeddings"] == "e" and call["out"]["hidden_out"] == "h_out"
        assert next(s for s in steps if s["op"] == "host.make_mask")["kind"] == mask
        if head is None:
            assert steps[-1]["op"] == "host.kv_store"
        else:
            assert [s["function"] for s in steps if s["op"] == "predict"][1:] == [f"mtp_head_0{j}.{head}"
                                                                                 for j in range(4)]
            assert [s["op"] for s in steps[-2:]] == ["host.logits_merge", "host.sample"]
    assert [p["components"] for p in manifest["pipelines"]] == [["text"]]
    assert manifest["fidelity"]["mode"] == "exact"
    report = json.loads((drafted / "reports" / "weights.json").read_text())
    assert report["mtp/language_model.lm_head.weight"] == {**report["mtp/language_model.lm_head.weight"],
                                                          "component": "mtp", "target_encoding": "lut4-g32"}
    assert report["language_model.lm_head.weight"]["target_encoding"] == "exact"
    source = json.loads((drafted / "provenance" / "source.json").read_text())
    assert set(source["components"]) == {"mtp"}
    assert run("verify", drafted) == 0


def test_a_bundle_names_a_local_checkpoint_by_its_directory_and_holds_no_path_to_it(drafted):
    """A checkpoint read from a directory is recorded by the directory's name, in the manifest and in provenance/, and
    no text file of the bundle holds its path on the author's machine; the workspace keeps the path, for the later
    stages. A Hugging Face repo id, or a relative path, is recorded as given."""
    root = drafted.parent
    manifest = json.loads((drafted / "manifest.json").read_text())
    assert (manifest["model"]["source"], manifest["model"]["revision"]) == ("tiny", None)
    spec = json.loads((drafted / "provenance" / "spec.json").read_text())
    source = json.loads((drafted / "provenance" / "source.json").read_text())
    assert spec["source"]["repo"] == source["repo"] == "tiny"
    assert [c["source"]["repo"] for c in spec["components"] if "source" in c] == ["drafter"]
    assert source["components"]["mtp"]["repo"] == "drafter"
    authored = (root / "w" / "authored" / "spec.json").read_text()
    assert json.loads(authored)["source"]["repo"] == str(root / "tiny")
    assert (drafted / "provenance" / "spec.json").read_text() == authored.replace(
        json.dumps(str(root / "tiny")), '"tiny"').replace(json.dumps(str(root / "drafter")), '"drafter"')
    texts = [p for p in drafted.rglob("*") if p.is_file() and p.suffix in (".json", ".jinja", ".txt", ".plist")]
    assert drafted / "manifest.json" in texts
    for file in texts:
        assert str(root) not in file.read_text(errors="replace"), file.relative_to(drafted)
    assert bundle.shared_repo("mlx-community/Qwen3.8-27B-4bit", "ab" * 20) == "mlx-community/Qwen3.8-27B-4bit"
    assert bundle.shared_repo("tests/fixtures/qwen3_5-tiny-4bit", None) == "tests/fixtures/qwen3_5-tiny-4bit"
    assert bundle.shared_repo("/", None) == "checkpoint"


def test_a_speculative_pipeline_names_the_text_and_its_drafter_where_the_text_verifies():
    """ABI 2's `speculative` pipeline (ADR-048) lists the text first and its drafter after it, and is written only
    when the text has a verify program and the bundle a drafter component; `chat` runs the text alone as before."""
    rope = {"dims": 64, "base": 1e7}
    chat = {"name": "chat", "driver": "autoregressive", "components": ["text"],
            "host": {"embedding": "host/embedding", "rope": {"partial_dims": 64, "theta": 1e7}}}
    assert bundle._pipelines(rope, {"decode_t128": [], "prefill_t128": []}, ["mtp"]) == [chat]
    assert bundle._pipelines(rope, {"decode_t128": [], "verify_t128": []}, []) == [chat]
    assert bundle._pipelines(rope, {"decode_t128": [], "verify_t128": [], "verify_states_t128": []}, ["mtp"]) == [
        chat, {**chat, "name": "speculative", "driver": "speculative", "components": ["text", "mtp"]}]
    assert [p["name"] for p in bundle._pipelines(None, {"verify_t128": []}, ["a", "b"])] == [
        "chat", "speculative-a", "speculative-b"]
    assert bundle._pipelines(None, {"verify_t128": []}, [])[0]["host"] == {"embedding": "host/embedding"}


def drafted_workspace(drafted, root):
    """A copy of the drafted bundle's workspace (authored, traced and lowered), and its checkpoint and drafter."""
    work = root / "w"
    shutil.copytree(drafted.parent / "w", work, symlinks=True)
    return work, drafted.parent / "tiny", drafted.parent / "drafter"


def test_a_component_lowered_before_it_was_authored_away_is_named(drafted, tmp_path, capsys):
    """Re-authored without its drafter, a workspace whose lowered modules still hold the drafter's is refused before
    anything is packaged, the component named."""
    from soliton import authoring

    work, checkpoint, _ = drafted_workspace(drafted, tmp_path)
    authoring.write_authored(checkpoint, work)
    assert package(work, tmp_path / "x.soliton", residency(work)) == 1
    assert "hold component mtp, which authored/spec.json does not declare" in capsys.readouterr().err
    assert not (tmp_path / "x.soliton").exists() and not (tmp_path / "x.soliton.partial").exists()


def test_the_fidelity_mode_leaves_out_a_drafter_by_its_kind(drafted, tmp_path):
    """The same component authored as another kind counts toward the bundle's fidelity mode: its lut4-g32 head beside
    the exact text makes the mode mixed, where as a drafter it leaves the text's `exact`."""
    from test_lower_stage import rebind

    from soliton import authoring
    from soliton.models.qwen3_5 import FAMILY
    from soliton.trace.stage import weight_store

    work, checkpoint, drafter = drafted_workspace(drafted, tmp_path)
    components = {"mtp": drafter}
    store = weight_store(checkpoint, authoring.author(checkpoint, components=components), components)
    spec = json.loads((work / "authored" / "spec.json").read_text())
    spec["components"][1]["kind"] = "encoder"
    (work / "authored" / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(bundle.BundleError, match="authored/spec.json has changed since"):
        bundle.write(work, tmp_path / "encoder.soliton", store, FAMILY.embedding, residency(work), {})
    rebind(work, "lowered")                 # as if traced and lowered again from the edited spec
    manifest = bundle.write(work, tmp_path / "encoder.soliton", store, FAMILY.embedding, residency(work), {},
                            log=lambda *a: None)
    assert manifest["fidelity"]["mode"] == "mixed"
    assert json.loads((drafted / "manifest.json").read_text())["fidelity"]["mode"] == "exact"


def test_a_plain_lowering_asked_for_records_plain(tmp_path):
    """`soliton lower --decay plain` once two-part is the default (ADR-053): functions.json's lowering record and the
    manifest say `plain`, and each recurrent state has one half."""
    work, _ = workspace(tmp_path / "plain", "decode=1,128", "prefill=64,128", "head=1", lower=("--decay", "plain"))
    assert json.loads((work / "lowered" / "coreml" / "functions.json").read_text())["fidelity"]["decay"] == "plain"
    out = tmp_path / "plain.soliton"
    assert package(work, out, residency(work)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    recurrent = next(s for s in manifest["components"][0]["states"] if s["kind"] == "recurrent")
    assert recurrent["decay"] == "plain" and recurrent["names"] == ["recurrent"]


def test_a_two_part_bundle_records_its_decay_and_both_halves(tmp_path):
    """`soliton lower --decay two-part` (ADR-052): functions.json's lowering record and the manifest say `two_part`,
    each recurrent state's two halves are its bindings, every function that holds them names both, and the manifest
    still matches the schema; a component whose modules decay both ways is refused."""
    work, _ = workspace(tmp_path / "two", "decode=1,128", "prefill=64,128", "head=1", lower=("--decay", "two-part"))
    assert json.loads((work / "lowered" / "coreml" / "functions.json").read_text())["fidelity"]["decay"] == "two_part"
    out = tmp_path / "two.soliton"
    assert package(work, out, residency(work)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    component = manifest["components"][0]
    recurrent = next(s for s in component["states"] if s["kind"] == "recurrent")
    assert recurrent["decay"] == "two_part" and recurrent["names"] == ["recurrent", "recurrent_lo"]
    for f in component["functions"]:
        names = {i["name"] for i in f["inputs"]}
        if f["package"].endswith("sb00.mlpackage"):
            assert {f"recurrent_lo_{i}" for i in range(3)} <= names, (f["name"], names)
    assert bundle.verify(out) == []
    modules = {p.name: ir.loads(p.read_text()) for p in (work / "lowered" / "text").glob("*.ir.json")}
    decode = next(k for k in modules if k.startswith("decode"))
    plain = ir.Module(modules[decode].stage, {k: v for k, v in modules[decode].metadata.items() if k != "lowering"},
                      modules[decode].functions, modules[decode].weights, modules[decode].states,
                      modules[decode].templates)
    with pytest.raises(ValueError, match="plain and two_part"):
        bundle._states({**modules, decode: plain})


def edit_config(checkpoint, **text):
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"].update(text)
    (checkpoint / "config.json").write_text(json.dumps(config))


def test_a_workspace_authored_again_since_its_trace_is_not_packaged(tmp_path, capsys):
    """author, trace, lower, then the checkpoint's config changed and authored again: lowered/ holds the old spec's
    IR, and package refuses it (it wrote a `converted` bundle before, whose provenance named the new config)."""
    work, checkpoint = workspace(tmp_path / "stale", "decode=1,128", "head=1")
    edit_config(checkpoint, rms_norm_eps=1e-5)
    assert run("author", checkpoint, "-w", work) == 0
    capsys.readouterr()
    out = tmp_path / "stale.soliton"
    assert package(work, out, residency(work)) == 1
    err = capsys.readouterr().err
    assert "was traced from the authored spec sha256:" in err and "re-run soliton trace and soliton lower" in err
    assert package(work, out, residency(work), "--allow-degraded") == 1         # no leave makes it another spec's
    assert not out.exists() and not (tmp_path / "stale.soliton.partial").exists()


def test_the_replay_status_is_the_lowered_modules_own(tmp_path, capsys):
    """lowered/ made from unchecked traces stays unchecked when traced/ is later replaced by a checked trace: the
    status comes from what each lowered module records of its trace, not from traced/checks.json as it is now (which
    labelled such a bundle `converted`)."""
    work, checkpoint = workspace(tmp_path / "unchecked", "decode=1,128", "head=1", check=False)
    assert run("trace", checkpoint, "-w", work, "--shape", "head=1") == 0
    assert json.loads((work / "traced" / "checks.json").read_text()) == {"replay": "passed"}
    capsys.readouterr()
    out = tmp_path / "unchecked.soliton"
    assert package(work, out, residency(work)) == 1
    assert "replay checks were skipped" in capsys.readouterr().err
    assert package(work, out, residency(work), "--allow-degraded") == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "degraded"
    assert manifest["degraded_reasons"] == ["stage 2's replay checks were skipped (soliton trace --no-check)"]


def test_a_workspace_lowered_before_modules_recorded_their_trace_is_degraded(lowered, tmp_path, capsys):
    """Lowered modules without `trace.spec_sha256` and `trace.replay` (a workspace traced before modules recorded
    them): nothing says which spec they are or whether they were replayed, so the bundle is degraded, each reason
    named, and is written only with leave."""
    work = tmp_path / "w"
    shutil.copytree(lowered[0], work, symlinks=True)
    for path in (work / "lowered").rglob("*.ir.json"):
        module = json.loads(path.read_text())
        del module["metadata"]["trace"]["spec_sha256"], module["metadata"]["trace"]["replay"]
        path.write_text(json.dumps(module))
    out = tmp_path / "old.soliton"
    assert package(work, out, residency(work)) == 1
    err = capsys.readouterr().err
    assert "do not record the authored spec they were traced from" in err
    assert package(work, out, residency(work), "--allow-degraded") == 0
    manifest = json.loads((out / "manifest.json").read_text())
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "degraded" and len(manifest["degraded_reasons"]) == 2
    assert "replay checks are not recorded in the lowered modules" in manifest["degraded_reasons"][1]


def test_verify_finds_a_symbolic_link(packaged, tmp_path, capsys):
    """A directory behind a symbolic link was outside the content hash (the hash walked past it), so a bundle with
    one verified; a link to a file was followed. Both are refused now, by the hash and by `soliton verify`."""
    copy = tmp_path / "copy.soliton"
    shutil.copytree(packaged, copy)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "weight.bin").write_bytes(b"\0" * 16)
    (copy / "components" / "text" / "extra").symlink_to(tmp_path / "outside")
    assert run("verify", copy) == 1
    assert "components/text/extra is a symbolic link" in capsys.readouterr().err
    with pytest.raises(bundle.BundleError, match="components/text/extra is a symbolic link"):
        bundle.content_hash(copy)
    (copy / "components" / "text" / "extra").unlink()
    assert run("verify", copy) == 0
    (copy / "reports" / "notes.json").symlink_to(tmp_path / "outside" / "weight.bin")
    assert any("reports/notes.json is a symbolic link" in p for p in bundle.verify(copy))


@pytest.mark.parametrize("path", ["../outside/embedding", "host/../../outside/embedding", "ABSOLUTE", "LINKED"])
def test_verify_finds_a_manifest_path_that_leaves_the_bundle(packaged, tmp_path, path):
    """A manifest path is held inside the bundle by the writer's verify, as by the readers: no absolute path, no
    `..`, no symbolic link on the way (only the schema's pattern said so before)."""
    copy = tmp_path / "copy.soliton"
    shutil.copytree(packaged, copy)
    shutil.copytree(copy / "host" / "embedding", tmp_path / "outside" / "embedding")
    if path == "LINKED":
        shutil.rmtree(copy / "host")
        (copy / "host").symlink_to(tmp_path / "outside")
    named = {"ABSOLUTE": str(tmp_path / "outside" / "embedding"), "LINKED": "host/embedding"}.get(path, path)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["pipelines"][0]["host"]["embedding"] = named
    (copy / "manifest.json").write_text(json.dumps(manifest))
    problems = bundle.verify(copy)
    wanted = "passes the symbolic link host" if path == "LINKED" else "leaves the bundle"
    assert any(p.startswith("pipeline chat: ") and wanted in p for p in problems), problems


@pytest.mark.parametrize("text, schema_problem", [
    ("{}", "manifest: 'format' is a required property"),
    ("[]", "manifest: [] is not of type 'object'"),
    ('{"format": "soliton-bundle", "components": 3, "pipelines": [{"name": "chat"}]}',
     "manifest: 3 is not of type 'array'"),
])
def test_a_malformed_manifest_gets_its_problems_and_no_traceback(tmp_path, capsys, text, schema_problem):
    """`soliton verify` prints the schema's problems for a manifest too malformed to check further (it lost them to a
    KeyError, and a manifest that is no object ended in a traceback), and `soliton inspect` says the manifest is not
    one; both exit 1."""
    out = tmp_path / "bad.soliton"
    out.mkdir()
    (out / "manifest.json").write_text(text)
    assert run("verify", out) == 1
    assert schema_problem in capsys.readouterr().err
    assert run("inspect", out) == 1
    assert "is not a bundle manifest" in capsys.readouterr().err
