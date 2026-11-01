"""`soliton eval`: the evaluation oracles. Implementers never edit this package (tools/check_trust_policy.py).

M0 has `soliton eval refs`: reference mode (reference.py) over a pinned prompt set (prompts.py), cached by
refs.py. `parity`, `oracles` and `long` join in step 1.8.
"""
import pathlib


def add_command(subparsers):
    """Register `soliton eval refs <checkpoint> [--revision R] [--prompts v1] [--positions N] [--store DIR]`."""
    from . import prompts, refs

    parser = subparsers.add_parser("eval", help="evaluate against MLX references")
    commands = parser.add_subparsers(dest="eval_command", required=True, metavar="command")
    sub = commands.add_parser("refs", help="build the reference entry of a checkpoint, unless it is cached")
    sub.add_argument("checkpoint", help="a Hugging Face repo or a local checkpoint directory")
    sub.add_argument("--revision", help="the checkpoint's revision (a Hugging Face commit)")
    sub.add_argument("--prompts", choices=sorted(prompts.PROMPT_SETS), default="v1",
                     help="the pinned prompt set (default: v1)")
    sub.add_argument("--positions", type=int, default=32,
                     help="teacher-forced positions per prompt, counted from its end (default: 32)")
    sub.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                     help="root of the results store (default: harness/results)")
    sub.set_defaults(handler=refs.run_command)
