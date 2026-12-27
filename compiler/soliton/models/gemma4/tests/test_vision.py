"""Parity of the gemma4 picture encoder (vision.py) with its stock definition, mlx-vlm's `VisionModel` and
`MultimodalEmbedder` (03-model-packages.md): in float32 on MLX's CPU stream (so no TF32), on the tiny config's random
weights, with and without limits, for pictures of several shapes, one of them the largest. mlx-vlm gets a picture's
patches row by row with their positions; the encoder gets them cell by cell, padded to its static shape, with what the
host makes for it (`host.image_patches`, by its reference). Then the component: its spec record, its guards, its trace
replayed bit for bit and run by the interpreter, and the host's resize against Pillow's and mlx-vlm's sizes."""
import json

import jsonschema
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from soliton import authoring, interp
from soliton.interp import pictures
from soliton.models.gemma4 import FAMILY, VISION, vision
from soliton.trace import replay
from soliton.trace.capture import run
from soliton.trace.stage import Weights, model_weights, trace_stack, weight_store

from .configs import tiny_pictures, vision_tensors, write_pictures
from .test_spec import SCHEMA

stock_vision = pytest.importorskip("mlx_vlm.models.gemma4.vision")
stock = pytest.importorskip("mlx_vlm.models.gemma4.gemma4")
stock_config = pytest.importorskip("mlx_vlm.models.gemma4.config")
processing = pytest.importorskip("mlx_vlm.models.gemma4.processing_gemma4")
Image = pytest.importorskip("PIL.Image")

SIZES = [(48, 24), (24, 48), (12, 96), (24, 36), (36, 24), (24, 24)]     # (height, width) of up to 72 patches of 4


def picture(height, width, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


def attrs(s, dtype="fp32"):
    return {"patch": s["patch_size"], "cell": s["pooling_kernel_size"], "patches": vision.max_patches(s),
            "dims": s["head_dim"], "base": s["rope_parameters"]["rope_theta"], "dtype": dtype}


def host_inputs(table, image, s):
    """What the host makes of a picture, as the traced encoder's arguments take it (rows, not columns)."""
    patches, rows, cos, sin, mask = pictures.image_patches([np.array(table, np.float32), image], attrs(s))
    return [mx.array(a) for a in (patches[0].transpose(1, 2, 0), rows[0].transpose(1, 2, 0),
                                  cos.transpose(0, 3, 1, 2), sin.transpose(0, 3, 1, 2), mask)]


def test_the_encoder_gives_mlx_vlm_s_rows():
    for clipped in (True, False):
        config = tiny_pictures(use_clipped_linears=clipped)
        s, width = vision.settings(config), config["text_config"]["hidden_size"]
        tensors = vision_tensors(config, bits=None)
        ours = vision.built(config)
        ours.load_weights([(k, v) for k, v in tensors.items() if k != vision.POSITIONS], strict=True)
        tower = stock_vision.VisionModel(stock_config.VisionConfig.from_dict(config["vision_config"]))
        tower.load_weights([(k.removeprefix(vision.TOWER), v) for k, v in tensors.items()
                            if k.startswith(vision.TOWER)], strict=True)
        embed = stock.MultimodalEmbedder(s["hidden_size"], width, eps=s["rms_norm_eps"])
        embed.load_weights([(k.removeprefix(vision.EMBED), v) for k, v in tensors.items()
                            if k.startswith(vision.EMBED)], strict=True)
        for size in SIZES:
            image = picture(*size)                                          # of its final size: nothing to resize
            with mx.stream(mx.cpu):
                want = np.array(embed(tower(mx.array(image.transpose(2, 0, 1)[None].astype(np.float32) / 255))))[0]
                got = np.array(ours(*host_inputs(tensors[vision.POSITIONS], image, s)))[0]
            assert len(want) == size[0] * size[1] // (s["patch_size"] * s["pooling_kernel_size"]) ** 2
            err = float(np.abs(got[:len(want)] - want).max() / np.abs(want).max())
            assert err <= 2e-5, f"{size}, limits {clipped}: {err:.2e}"


@pytest.mark.parametrize("size, target", [((800, 1280), (624, 1008)), ((100, 150), (624, 960)), ((37, 501), (48, 672)),
                                          ((672, 800), (672, 960)), ((640, 17), (640, 48)), ((48, 48), (48, 48))])
def test_the_host_resizes_a_picture_as_pillow_does(size, target):
    """For shapes whose rows Pillow resizes first in every version."""
    image = picture(*size)
    image[:size[0] // 2] = (image[:size[0] // 2] > 128) * 255                  # edges that overshoot 0 and 255
    want = np.array(Image.fromarray(image).resize(target[::-1], resample=Image.BICUBIC))
    np.testing.assert_array_equal(pictures.resized(image, *target), want)


def test_a_picture_s_size_is_mlx_vlm_s():
    rng = np.random.default_rng(0)
    sizes = [(1, 4000), (4000, 1), (47, 47), (1290, 2796), *(tuple(int(x) for x in rng.integers(1, 4000, 2))
                                                          for _ in range(300))]
    for h, w in sizes:
        assert pictures.fitted(h, w, 16, 3, 2520) == processing.get_aspect_ratio_preserving_size(h, w, 16, 2520, 3)


@pytest.fixture(scope="module", params=["fp32", "bf16"])
def component(request, tmp_path_factory):
    d = write_pictures(tmp_path_factory.mktemp("pictures"), {"fp32": mx.float32, "bf16": mx.bfloat16}[request.param])
    return d, authoring.author(d, components={vision.NAME: d})


def test_the_component_s_record(component):
    d, spec = component
    c = spec.component(vision.NAME)
    assert (c.kind, [e.name for e in c.entry_points], c.entry_points[0].seq_len) == ("encoder", ["encode"], 72)
    assert c.image == authoring.ImageInputs(patch=4, cell=3, patches=72, positions=f"vision.{vision.POSITIONS}",
                                            rotary_dims=64, rotary_base=100.0)
    jsonschema.validate(json.loads(spec.dumps()), SCHEMA)
    assert tuple(weight_store(d, spec, {vision.NAME: d}).tensors[c.image.positions][2]) == (2, 40, 128)


def test_the_traced_encoder_replays_bit_for_bit_and_runs_in_the_interpreter(component):
    d, spec = component
    model, store = vision.load_model(d, None), weight_store(d, spec, {vision.NAME: d})
    module, _ = trace_stack(model, FAMILY, spec, 72, None, Weights(store), vision.types(model), entry="encode",
                            component=vision.NAME)
    (f,) = [f for f in module.functions if f.entry != "reference"]
    table = np.array(mx.load(str(d / "model.safetensors"))[vision.POSITIONS].astype(mx.float32))
    s = vision.settings(json.loads((d / "config.json").read_text()))
    given = [x.astype(vision.types(model)["hidden"]) for x in host_inputs(table, picture(25, 31), s)]
    step = vision.stack_step(model, 72, None, vision.types(model))
    (want,) = run(step.fn, given, step.params)
    instance = module.templates[0].instances[0].name
    got = replay.run(module, f.name, {p.value: x for p, x in zip(f.args, given, strict=True)},
                     model_weights(model, module), instance=instance)
    assert mx.array_equal(got[f.results[0].value], want)
    if want.dtype == mx.float32:                                                       # on the CPU: no TF32
        (want,) = run(step.fn, given, step.params, "cpu")
        out = interp.run(module, f.name, {p.value: np.array(x) for p, x in zip(f.args, given, strict=True)},
                         store.bind(module), instance=instance)
        np.testing.assert_allclose(out[f.results[0].value], np.array(want), rtol=0, atol=2e-5)


def test_every_quantization_of_the_encoder_is_authored(tmp_path):
    for bits in (4, None):
        (tmp_path / str(bits)).mkdir()
        d = write_pictures(tmp_path / str(bits), bits=bits)
        q = authoring.author(d, components={vision.NAME: d}).component(vision.NAME).quantization
        assert q is None if bits is None else q["bits"] == 4
        encoder = vision.load(d)
        kind = type(encoder.vision_tower.encoder.layers[0].mlp.up_proj.linear)
        assert kind is (nn.Linear if bits is None else nn.QuantizedLinear)


def test_the_component_names_its_stock_definition():
    assert vision.DEFINITION == stock_vision.VisionModel.__module__ and VISION.reference == "mlx-vlm"
