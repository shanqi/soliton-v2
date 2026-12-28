"""The bundle of a model with a drafter that reads its KV caches (the tiny gemma4 checkpoint and its drafter): authored,
traced, lowered and packaged by the commands, the drafter a component of kind `draft` whose states name the text as
their owner and whose programs end by picking a token from its clusters, which the bundle holds. Nothing runs on the
Neural Engine here."""
import json

import jsonschema
import mlx.core as mx
import pytest
from test_bundle import SCHEMA, defined_before_read, package, residency, run

from soliton import bundle
from soliton.models.gemma4 import assistant
from soliton.models.gemma4.tests.configs import write_assistant, write_tiny
from soliton_runtime import bundle as reader

SHAPES = ("decode=1,64", "prefill=64,64", "verify=8,64", "head=1", "head=8")


def converted(root, *extra):
    """The tiny checkpoint and, with the shapes `extra` of its entry points, its drafter, lowered and packaged."""
    (root / "tiny").mkdir(parents=True)
    (root / "drafter").mkdir()
    checkpoint, work = write_tiny(root / "tiny", mx.bfloat16), root / "w"
    drafter = write_assistant(root / "drafter", mx.float16)
    assert run("author", checkpoint, "-w", work, *(("--component", f"assistant={drafter}") if extra else ())) == 0
    assert run("trace", checkpoint, "-w", work, *(a for s in (*SHAPES, *extra) for a in ("--shape", s))) == 0
    assert run("lower", work, "--mode", "lut4-g16-pc") == 0
    assert package(work, root / "tiny.soliton", residency(work)) == 0
    return drafter, root / "tiny.soliton", json.loads((root / "tiny.soliton" / "manifest.json").read_text())


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """(the drafter's checkpoint, the bundle's path, its manifest)"""
    return converted(tmp_path_factory.mktemp("drafting"), "assistant.extend=1,64", "assistant.draft=1,64")


def test_the_drafter_is_a_component_whose_caches_are_the_texts(made):
    _, path, manifest = made
    jsonschema.validate(manifest, SCHEMA)
    assert reader.refusals(manifest) == [] and bundle.verify(path) == []
    text, drafter = manifest["components"]
    assert (drafter["name"], drafter["kind"], drafter["compute_policy"]) == ("assistant", "draft", "ne")
    assert [(s["kind"], s["layers"], s["shape_per_layer"], s["names"], s["owner"]) for s in drafter["states"]] == [
        ("kv", [4], [1, 64, 1, "T"], ["kv_k", "kv_v"], "text"), ("kv", [5], [1, 128, 1, "T"], ["kv_k", "kv_v"], "text")]
    assert not any("owner" in s for s in text["states"])
    held = {(tuple(s["shape_per_layer"]), layer) for s in text["states"] for layer in s["layers"]}
    assert {(tuple(s["shape_per_layer"]), s["layers"][0]) for s in drafter["states"]} <= held
    assert [(p["driver"], p["components"]) for p in manifest["pipelines"]] == [
        ("autoregressive", ["text"]), ("speculative", ["text", "assistant"])]
    assert {(f["package"], f["name"], f["load"]) for f in drafter["functions"]} == {
        ("components/assistant/assistant_sb00.mlpackage", f"{e}_t64", "eager") for e in ("extend", "draft")}


def test_its_programs_end_by_picking_a_token_of_its_clusters(made):
    drafter, path, manifest = made
    component = manifest["components"][1]
    defined_before_read(component, {"h"})
    want = {"op": "host.cluster_sample", "table": "host/assistant_clusters",
            "in": ["cluster_scores_0", "cluster_rows_0"], "out": "next_token",
            "attrs": {"clusters": 32, "top": 4, "format": {"kind": "affine", "bits": 4, "group_size": 64}}}
    assert set(component["step_programs"]) == {"extend_t64", "draft_t64"}
    for steps in component["step_programs"].values():
        assert steps[-1] == want and [s["op"] for s in steps].count("predict") == 1
        assert not any(s["op"] == "host.kv_store" for s in steps)
        (predict,) = (s for s in steps if s["op"] == "predict")
        assert set(predict["out"].values()) == {"h_out", "cluster_scores_0", "cluster_rows_0"}
        masks = {(s["kind"], s["attrs"]["pattern"], s["attrs"]["capacity"]) for s in steps
                 if s["op"] == "host.make_mask"}
        assert masks == {("decode", "state_blend", 12), ("decode", "state_blend", 64)}
    held = mx.load(str(path / want["table"] / "embedding.safetensors"))
    stored = mx.load(str(drafter / "model.safetensors"))
    names = json.loads((path / want["table"] / "embedding.json").read_text())
    assert names["beside"] == [f"assistant.{assistant.ORDERING}"] and len(names["tensors"]) == 3
    assert set(held) == {*names["tensors"], *names["beside"]}
    for name, x in held.items():
        assert mx.array_equal(x, stored[name.removeprefix("assistant.")])


def test_the_caches_it_reads_are_counted_once(made, tmp_path):
    """The drafter adds its weights and its table to the footprint, and no cache."""
    alone = converted(tmp_path)[2]
    assert len(alone["components"]) == 1
    kv = [{k: v for k, v in m["footprint"].items() if "kv" in k or "state" in k} for m in (made[2], alone)]
    assert kv[0] == kv[1] != {}
