"""The exact model for the speculative oracle's appeal (ADR-051): the reference checkpoint in MLX at float32
activations, TF32 off, giving at the end of each of a list of token sequences its first choice and the logits of the
tokens asked about.

Plain decode is itself an fp16 program that drifts from the exact model along a run (EXP-0062), so a first divergence
that the speculative oracle finds at or above the tie margin in plain decode's logits is judged again here: the
stream's token passes on appeal when the exact model ranks it within the same margin of its first choice
(speculative.appeal). Each case is the prompt and the stream's tokens before its first divergence; the model runs over
it in chunks of CHUNK through a prompt cache, and only the last position's logits are kept, so that a long context
holds one chunk's logits at a time.

The model runs in a process of its own, as reference mode does (refs.run_reference): TF32 is read once, at a process's
first use of the GPU, so the process starts with MLX_ENABLE_TF32=0 and nothing else in it has touched the GPU. The
oracle starts it only after releasing the bundle, since the two may not fit in memory together (the 27B's resident set
and its fp32 reference each take most of 24 GB).

usage: python -m soliton_harness.eval.exact <checkpoint dir> <cases.json> <answers.json>
  cases.json: {"cases": [{"ids": [...], "tokens": [...]}, ...]}; answers.json: {"answers": [{"top1": id,
  "top1_logit": x, "logits": [the logit of each asked token, in order]}, ...], "versions": {...}}"""
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys
import tempfile

CHUNK = 256
TIMEOUT_S = 4 * 3600


class ExactError(RuntimeError):
    pass


def answers(model, cases):
    """At the end of each case's ids: the exact model's first choice, its logit and the logits of the asked tokens."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    out = []
    for case in cases:
        ids, asked = [int(t) for t in case["ids"]], [int(t) for t in case["tokens"]]
        if not ids:
            raise ExactError("a case with no ids: the exact model has no position to read")
        cache, last = make_prompt_cache(model), None
        for start in range(0, len(ids), CHUNK):
            logits = model(mx.array([ids[start:start + CHUNK]]), cache=cache)
            last = logits[0, -1].astype(mx.float32)
            mx.eval(last)
        row = [float(v) for v in last.tolist()]
        if any(t < 0 or t >= len(row) for t in asked):
            raise ExactError(f"an asked token lies outside the exact model's {len(row)} logits")
        top = max(range(len(row)), key=row.__getitem__)
        out.append({"top1": top, "top1_logit": row[top], "logits": [row[t] for t in asked]})
    return out


def main(argv=None):
    checkpoint, cases_path, answers_path = argv or sys.argv[1:]
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        raise ExactError("the exact model runs with MLX_ENABLE_TF32=0, in a process of its own")
    import mlx.core as mx
    from mlx_lm.utils import load_model

    model, _ = load_model(pathlib.Path(checkpoint))
    model.set_dtype(mx.float32)
    cases = json.loads(pathlib.Path(cases_path).read_text())["cases"]
    result = {"answers": answers(model, cases),
              "versions": {"mlx": mx.__version__, "mlx_lm": importlib.metadata.version("mlx-lm")}}
    pathlib.Path(answers_path).write_text(json.dumps(result) + "\n")


def run(checkpoint, cases, timeout_s=TIMEOUT_S):
    """The exact model's answers for `cases`, from a process of its own with TF32 off; raises ExactError."""
    with tempfile.TemporaryDirectory(prefix="soliton-exact-") as folder:
        cases_path, answers_path = pathlib.Path(folder) / "cases.json", pathlib.Path(folder) / "answers.json"
        cases_path.write_text(json.dumps({"cases": cases}) + "\n")
        try:
            proc = subprocess.run([sys.executable, "-m", "soliton_harness.eval.exact", str(checkpoint),
                                   str(cases_path), str(answers_path)],
                                  env={**os.environ, "MLX_ENABLE_TF32": "0"}, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise ExactError(f"the exact model ran past {timeout_s} s") from None
        if proc.returncode:
            raise ExactError(f"the exact model's process exited with status {proc.returncode}")
        result = json.loads(answers_path.read_text())
    if len(result["answers"]) != len(cases):
        raise ExactError(f"the exact model answered {len(result['answers'])} of {len(cases)} cases")
    return result


if __name__ == "__main__":
    main()
