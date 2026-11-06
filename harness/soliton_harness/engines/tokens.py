"""A content prompt set rendered into token ids by one tokenizer, in a process of its own:

    python -m soliton_harness.engines.tokens --tokenizer <dir> --set content-v1 --vocab V

`soliton bench` runs it, by posix_spawn, once for each tokenizer its arms read (a bundle's own, a checkpoint's) before
it plans a workload on a content set (W8), so that the bench's own process loads no tokenizer library, and gives every
arm the same ids. The set's main split is rendered by content_prompts.tokens (a random entry drawn at vocabulary V)
and printed as one JSON object, prompt id to ids, after RESULT_PREFIX.
"""
import argparse
import json
import pathlib
import sys

from .. import content_prompts
from . import RESULT_PREFIX


def render(folder, name, vocab, split="main"):
    """Prompt id → token ids for the `split` of content set `name`, with the tokenizer in `folder` (through mlx-lm, as
    the bundle and the checkpoint are read)."""
    from mlx_lm.tokenizer_utils import load

    tokenizer = load(pathlib.Path(folder))
    return {e["id"]: content_prompts.tokens(e, tokenizer, vocab) for e in content_prompts.prompts(name, split=split)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soliton_harness.engines.tokens")
    ap.add_argument("--tokenizer", required=True, type=pathlib.Path, help="a folder holding a tokenizer")
    ap.add_argument("--set", required=True, dest="name", help="a content prompt set (content_prompts)")
    ap.add_argument("--vocab", required=True, type=int, help="the vocabulary random entries draw from")
    args = ap.parse_args(argv)
    print(RESULT_PREFIX + json.dumps(render(args.tokenizer, args.name, args.vocab)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
