"""The reference for `host.image_patches`: what the host makes of a picture for an encoder of its patches (the spec's
`ImageInputs`). The picture is resized to whole pooling cells, cut into patches, and laid out cell by cell with the
padding last; beside the patches come their learned position rows, their rotary embedding's cosines and sines, and the
attention mask that hides the padding.

The resize is the two-pass bicubic filter that Pillow applies to 8-bit pictures: its weights in fixed point, each pass
rounded and clipped to 8 bits, along the rows first and then the columns. Pillow 13 takes the columns first for some
shapes, which rounds and clips other values between the passes; for the others, and in Pillow 12 for all, the two
agree value for value. An encoder was trained on pictures resized with a filter that averages over the pixels a
smaller picture leaves out, and the rows of small text depend on it."""
import math

import numpy as np

from soliton.ir.typerules import MASKED

from .reference import cast, reference, rope_angles

BITS = 22                 # the fixed point of the filter's weights: 32 bits less the pixel's 8 and 2 of headroom
SUPPORT = 2.0             # the bicubic kernel's half width


def fitted(height, width, patch, cell, patches):
    """The (height, width) a picture is resized to: its proportions kept, each side a whole number of cells, rounded
    down, and at most `patches` patches; a picture too narrow for one cell takes one."""
    side = patch * cell
    factor = math.sqrt(patches * patch ** 2 / (height * width))
    h, w = (math.floor(factor * x / side) * side for x in (height, width))
    longest = patches // cell ** 2 * side
    if h == 0 and w == 0:
        raise ValueError(f"a picture of {width} x {height} pixels does not make a cell of {side} pixels")
    if h == 0:
        return side, min(width // height * side, longest)
    if w == 0:
        return min(height // width * side, longest), side
    return h, w


def bicubic(x):
    """Keys' cubic convolution kernel for a = -1/2."""
    a, x = -0.5, abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    return (((x - 5) * x + 8) * x - 4) * a if x < 2.0 else 0.0


def weights(source, target):
    """[(the first source pixel, its weights in fixed point)] of each of `target` pixels over `source` ones."""
    scale = source / target
    spread = max(scale, 1.0)
    support, out = SUPPORT * spread, []
    for i in range(target):
        center = (i + 0.5) * scale
        first, last = max(int(center - support + 0.5), 0), min(int(center + support + 0.5), source)
        k = [bicubic((j - center + 0.5) * (1.0 / spread)) for j in range(first, last)]
        total = sum(k)
        k = [v / total for v in k] if total != 0.0 else k
        out.append((first, [int(v * (1 << BITS) + (0.5 if v >= 0 else -0.5)) for v in k]))
    return out


def _pass(image, target):
    """`image` (S, …) uint8 resized along its first axis to `target`."""
    out = np.empty((target, *image.shape[1:]), np.uint8)
    source = image.astype(np.int64)
    for i, (first, k) in enumerate(weights(len(image), target)):
        total = np.tensordot(np.array(k, np.int64), source[first:first + len(k)], axes=1) + (1 << (BITS - 1))
        out[i] = np.clip(total >> BITS, 0, 255)
    return out


def resized(image, height, width):
    """`image` (H, W, 3) uint8 at (height, width): along its rows, then its columns, each only where the size
    changes."""
    if image.shape[1] != width:
        image = _pass(image.transpose(1, 0, 2), width).transpose(1, 0, 2)
    return image if image.shape[0] == height else _pass(image, height)


def placed(rows, columns, cell):
    """The (column, row) of each patch of a picture `rows` by `columns` patches, cell by cell: the cells row by row,
    and the patches of each row by row."""
    return [(x + dx, y + dy) for y in range(0, rows, cell) for x in range(0, columns, cell)
            for dy in range(cell) for dx in range(cell)]


@reference("host.image_patches")
def image_patches(args, attrs):
    """The table of learned positions (2, P, D) and the picture (H, W, 3), uint8, to: the patches (1, 3·patch², 1, N),
    their pixels row by row from -1 to 1; their position rows (1, D, 1, N), the table's for the column and for the row
    added; cos and sin (1, 1, dims, N), a quarter of `dims` angles by the column, repeated, then a quarter by the row,
    repeated; and the mask over the patches as keys (1, 1, 1, N)."""
    table, image = args[0], np.asarray(args[1])
    side, cell, n, dims = (attrs[k] for k in ("patch", "cell", "patches", "dims"))
    height, width = fitted(*image.shape[:2], side, cell, n)
    at = np.array(placed(height // side, width // side, cell))
    real, (x, y) = len(at), at.T
    grid = resized(image, height, width).reshape(height // side, side, width // side, side, 3)
    pixels = 2 * (grid.transpose(0, 2, 1, 3, 4)[y, x].reshape(real, -1).astype(np.float32) * np.float32(1 / 255) - 0.5)

    def rows(values):
        """(real, D) values as (1, D, 1, N), zeros after the real ones."""
        out = np.zeros((1, values.shape[1], 1, n), np.float32)
        out[0, :, 0, :real] = values.T
        return cast(out, attrs.get("dtype", "fp16"))
    learned = np.asarray(table[0], np.float32)[x] + np.asarray(table[1], np.float32)[y]
    angles = np.concatenate([a for p in (x, y) for a in [rope_angles(p, dims // 2, attrs["base"])] * 2], axis=-1)
    mask = np.where(np.arange(n) < real, 0.0, MASKED).reshape(1, 1, 1, n)
    return [rows(pixels), rows(learned), *(rows(f(angles)).transpose(0, 2, 1, 3) for f in (np.cos, np.sin)),
            cast(mask, attrs.get("dtype", "fp16"))]
