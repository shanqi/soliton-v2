"""The checkpoint in MLX at reference precision, for test_qwen3_5_0_8b.py, which runs this file in a process of its
own with TF32 off (the model at fp32 would otherwise stay in the test's memory beside the lowered weights).

usage: python mlx_reference.py CHECKPOINT_DIRECTORY OUT.npz PREFILL STEPS

For each text of TEXTS, cut to its first PREFILL + STEPS tokens, OUT.npz holds `tokens<i>`, `embeddings<i>` (the
embedding of each token, fp32, as the lowered programs take them) and `logprobs<i>` (the fp32 log-probabilities of
one pass on the CPU at the last STEPS + 1 positions: after the prefill's last token and after each later one).
"""
import pathlib
import sys

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from soliton_harness.eval import reference

# Written for this test: prose, code, and questions with worked answers.
TEXTS = (
    "The tide tables for the harbour are printed every spring, and the pilots keep a copy in the wheelhouse. On the "
    "morning of the regatta the wind came round to the north-east, which nobody had expected, and the smaller boats "
    "were held at the mooring until the committee had walked the length of the breakwater and agreed on a new course.",
    "def merge(left, right):\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if "
    "left[i] <= right[j]:\n            out.append(left[i])\n            i += 1\n        else:\n            "
    "out.append(right[j])\n            j += 1\n    out.extend(left[i:])\n    out.extend(right[j:])\n    return out\n"
    "\n\ndef merge_sort(items):\n    if len(items) < 2:\n        return items\n    mid = len(items) // 2\n",
    "Question: A train leaves at 9:40 and arrives at 13:05. It stops for 25 minutes on the way. How long is it moving? "
    "Answer: From 9:40 to 13:05 is 3 hours and 25 minutes. Taking away the 25 minutes of the stop leaves 3 hours, so "
    "the train is moving for 3 hours. Question: A tank holds 240 litres and drains at 16 litres a minute. How long",
)


def main(directory, out, prefill, steps):
    mx.set_default_device(mx.cpu)
    model = load_model(pathlib.Path(directory), lazy=False)[0]
    reference.to_reference_precision(model)
    tokenizer = Tokenizer.from_file(str(pathlib.Path(directory) / "tokenizer.json"))
    arrays = {}
    for i, text in enumerate(TEXTS):
        tokens = tokenizer.encode(text).ids[:prefill + steps]
        if len(tokens) != prefill + steps:
            raise SystemExit(f"text {i} has {len(tokens)} tokens, fewer than {prefill + steps}")
        embeddings = model.language_model.model.embed_tokens(mx.array(tokens)[None])[0]
        arrays[f"tokens{i}"] = np.array(tokens, np.int32)
        arrays[f"embeddings{i}"] = np.array(embeddings.astype(mx.float32))
        arrays[f"logprobs{i}"] = np.array(reference.teacher_forced(model, tokens, steps + 1))
    np.savez(out, **arrays)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
