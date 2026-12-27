"""The limits a Gemma 4 checkpoint may hold for its projections: `<projection>.input_min`, `.input_max`, `.output_min`
and `.output_max`, one value each, between which a projection's input and its output are clipped. They are part of a
model trained with 8-bit activations, whose values beyond a tensor's range saturate: without them its projections see
values it was never trained on. mlx-lm drops them (gemma4_text.Model.sanitize) and computes unclipped; prepare() puts
them back into its loaded model, as parameters of the projections they belong to, so that they trace, lower and are
stored as any other parameter."""
import mlx.core as mx
import mlx.nn as nn

LIMITS = ("input_min", "input_max", "output_min", "output_max")
TEXT = "language_model."


def split(name):
    """(projection, limit) of a text model's tensor name that holds a limit, or None."""
    path, _, limit = name.rpartition(".")
    return (path, limit) if limit in LIMITS and TEXT in name else None


class _Clipped:
    def __call__(self, x):
        y = super().__call__(mx.clip(x, self.input_min, self.input_max))
        return mx.clip(y, self.output_min, self.output_max)


class ClippedLinear(_Clipped, nn.Linear):
    """nn.Linear between its limits."""


class ClippedQuantizedLinear(_Clipped, nn.QuantizedLinear):
    """nn.QuantizedLinear between its limits."""


def clipped(layer, limits):
    """The projection `layer` (nn.Linear or nn.QuantizedLinear) between `limits` ({name: array}), its parameters the
    layer's own beside them, under the same names."""
    outputs, inputs = layer.weight.shape
    if isinstance(layer, nn.QuantizedLinear):
        out = ClippedQuantizedLinear(inputs * 32 // layer.bits, outputs, "bias" in layer, layer.group_size, layer.bits)
    else:
        out = ClippedLinear(inputs, outputs, "bias" in layer)
    out.update(layer.parameters())
    out.input_min, out.input_max, out.output_min, out.output_max = (limits[name] for name in LIMITS)
    return out


def prepare(model, tensors):
    """mlx-lm's loaded model with the limits among the checkpoint's `tensors` ({name: array}) on its text model's
    projections. A projection the model does not have (a block that shares a KV cache has no key and value ones)
    leaves its limits unread."""
    limits = {}
    for name, a in tensors.items():
        if found := split(name):
            limits.setdefault(found[0], {})[found[1]] = a
    for parent, module in list(model.named_modules()):
        found = {child: clipped(layer, limits[path]) for child, layer in module.children().items()
                 if isinstance(layer, nn.Linear | nn.QuantizedLinear)
                 and (path := f"{parent}.{child}".lstrip(".")) in limits}
        if found:
            module.update_modules(found)
    return model
