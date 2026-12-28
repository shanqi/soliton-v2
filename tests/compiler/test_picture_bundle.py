"""The bundle of a model with a picture encoder (the tiny gemma4 checkpoint and its encoder): authored, traced, lowered
and packaged by the commands, the encoder a component of kind `encoder` that its functions are planned and loaded on
the GPU for, in 8 bits or, asked for, 4; its program begins with the host's work on a picture, whose learned positions
the bundle holds. Nothing runs on the GPU or the Neural Engine here."""
import json
import pathlib

import jsonschema
import mlx.core as mx
import numpy as np
import pytest
from test_bundle import SCHEMA, defined_before_read, package, run

from soliton import bundle, cli, ir
from soliton.models.gemma4 import vision
from soliton.models.gemma4.tests.configs import write_pictures

SHAPES = ("decode=1,64", "prefill=64,64", "head=1", "vision.encode=72")
PATCHES = {"patch": 4, "cell": 3, "patches": 72, "dims": 64, "base": 100.0}


def lowered(root, *options):
    (root / "tiny").mkdir(parents=True)
    checkpoint, work = write_pictures(root / "tiny", mx.bfloat16), root / "w"
    assert run("author", checkpoint, "-w", work, "--component", f"vision={checkpoint}") == 0
    assert run("trace", checkpoint, "-w", work, *(a for s in SHAPES for a in ("--shape", s))) == 0
    assert run("lower", work, "--mode", "lut4-g16-pc", *options) == 0
    return work, checkpoint


def residency(work, encoder="gpu"):
    """Every function planned on the Neural Engine, and the encoder's on `encoder`."""
    coreml = work / "lowered" / "coreml"
    index = json.loads((coreml / "functions.json").read_text())
    return {"format": "soliton-residency", "format_version": 1, "packages": {
        pkg: {"compiled_digest": bundle.tree_digest(coreml / info["compiled"]),
              "functions": {fn: {encoder if pkg.startswith("vision") else "neural_engine": 1.0}
                            for fn in info["functions"]}} for pkg, info in index["packages"].items()}}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """(workspace, checkpoint, the bundle's path, its manifest)"""
    root = tmp_path_factory.mktemp("pictures")
    work, checkpoint = lowered(root)
    assert package(work, root / "tiny.soliton", residency(work)) == 0
    return work, checkpoint, root / "tiny.soliton", json.loads((root / "tiny.soliton" / "manifest.json").read_text())


def test_the_encoder_is_a_component_on_the_gpu(made):
    work, _, path, manifest = made
    jsonschema.validate(manifest, SCHEMA)
    assert manifest["status"] == "converted" and manifest["fidelity"]["mode"] == "mixed"
    text, encoder = manifest["components"]
    assert (text["kind"], text["compute_policy"]) == ("decoder", "ne")
    assert (encoder["name"], encoder["kind"], encoder["compute_policy"]) == ("vision", "encoder", "gpu")
    assert encoder["states"] == [] and encoder["dims"]["rows"] == 8 and encoder["dims"]["output"] == 256
    (f,) = encoder["functions"]
    assert (f["package"], f["name"], f["load"]) == ("components/vision/vision_sb00.mlpackage", "encode_s72", "eager")
    assert {i["role"]: i["shape"] for i in f["inputs"]} == {
        "hidden": [1, 48, 1, 72], "position_rows": [1, 128, 1, 72], "cos": [1, 1, 64, 72], "sin": [1, 1, 64, 72],
        "key_mask": [1, 1, 1, 72]}
    assert [(o["role"], o["shape"]) for o in f["outputs"]] == [("hidden_out", [1, 256, 1, 8])]
    assert [p["components"] for p in manifest["pipelines"]] == [["text"]]
    index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())["packages"]
    assert {p for p, info in index.items() if info.get("compute_policy") == "gpu"} == {"vision_sb00"}
    assert bundle.verify(path) == []


def test_its_program_begins_with_the_host_s_work_on_a_picture(made):
    _, checkpoint, path, manifest = made
    encoder = manifest["components"][1]
    defined_before_read(encoder, {"picture"})
    ((name, (host, predict)),) = encoder["step_programs"].items()
    assert name == "encode_s72" and predict["op"] == "predict" and list(predict["out"].values()) == ["h_out"]
    assert host["op"] == "host.image_patches" and host["in"] == "picture"
    assert host["out"] == ["h", "position_rows", "cos", "sin", "key_mask"] and host["table"] == "host/vision_positions"
    assert {k: host["attrs"][k] for k in PATCHES} == PATCHES
    values = [ir.Value("t", (2, 40, 128), "bf16"), ir.Value("p", ("H", "W", 3), "uint8")]
    shapes = [list(shape) for shape, _ in ir.infer("host.image_patches", values, host["attrs"])]
    f, ports = encoder["functions"][0], {b: n for n, b in predict["in"].items()}
    assert shapes == [next(i["shape"] for i in f["inputs"] if i["name"] == ports[b]) for b in host["out"]]
    held = mx.load(str(path / host["table"] / "embedding.safetensors"))
    want = mx.load(str(checkpoint / "model.safetensors"))[vision.POSITIONS]
    assert mx.array_equal(held[f"vision.{vision.POSITIONS}"], want)


def test_the_encoder_s_weights_take_8_bits_or_the_4_asked_for(made, tmp_path):
    def encodings(manifest, path):
        found = json.loads((path / manifest["fidelity"]["encodings"]).read_text()).values()
        return {w["target_encoding"] for w in found if w.get("component") == "vision" and ".layers." in w["path"]
                and w["path"].endswith("linear.weight")}
    assert encodings(made[3], made[2]) == {"int8-pc"}
    work, _ = lowered(tmp_path, "--encoder-bits", "4")
    assert package(work, tmp_path / "four.soliton", residency(work)) == 0
    four = json.loads((tmp_path / "four.soliton" / "manifest.json").read_text())
    assert encodings(four, tmp_path / "four.soliton") == {"lut4-g16-pc"} and four["fidelity"]["mode"] == "mixed"

    def size(path):
        return sum(p.stat().st_size for p in (pathlib.Path(path) / "components/vision/vision_sb00.mlpackage")
                   .rglob("weight.bin"))
    assert np.isclose(size(tmp_path / "four.soliton") / size(made[2]), 0.65, atol=0.2)
    index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())
    assert index["fidelity"]["encoder_bits"] == 4


def test_an_encoder_stored_unquantized_is_never_said_to_be_compressed(tmp_path, capsys):
    """Its matrices stay fp16 whatever the mode: the bits asked for are refused, and without them the log says so."""
    checkpoint, work = write_pictures(tmp_path, mx.bfloat16, bits=None), tmp_path / "w"
    assert run("author", checkpoint, "-w", work, "--component", f"vision={checkpoint}") == 0
    assert run("trace", checkpoint, "-w", work, *(a for s in SHAPES for a in ("--shape", s))) == 0
    capsys.readouterr()
    for bits in ("8", "4"):
        assert run("lower", work, "--mode", "lut4-g16-pc", "--backend", "none", "--encoder-bits", bits) == 1
        said = capsys.readouterr().err
        assert f"{bits} bits for an encoder's weights: the checkpoint stores" in said and "quantize" in said
        assert not (work / "lowered").exists()
    assert run("lower", work, "--mode", "lut4-g16-pc", "--backend", "none") == 0
    assert "matrices unquantized, and they stay fp16" in capsys.readouterr().out


def test_an_encoder_planned_elsewhere_makes_the_bundle_degraded(made, tmp_path, capsys):
    work = made[0]
    assert package(work, tmp_path / "off.soliton", residency(work, "neural_engine")) == 1
    assert "vision_sb00.encode_s72 is planned {'neural_engine': 1.0}" in capsys.readouterr().err


def test_a_bundles_summary_counts_an_encoders_functions_planned_on_the_gpu():
    """Each component's functions are counted against the device its compute policy asks for, not the text's."""
    fixture = pathlib.Path(__file__).resolve().parents[2] / "schemas/fixtures/valid/soliton-bundle/picture-encoder.json"
    manifest = json.loads(fixture.read_text())
    said = [line for line in cli.summary(manifest) if line.startswith("component ")]
    assert said[1] == "component vision: 1 functions (1 eager; 1 planned wholly on the GPU)"
    assert said[0].endswith("planned wholly on the Neural Engine)")
    manifest["components"][1]["functions"][0]["planned_residency"] = {"neural_engine": 1.0}
    assert "component vision: 1 functions (1 eager; 0 planned wholly on the GPU)" in cli.summary(manifest)
