"""`soliton eval`: the evaluation oracles. Implementers never edit this package (tools/check_trust_policy.py).

- `refs`: reference mode (reference.py) over pinned datasets (prompts.py, documents.py), cached by refs.py: M0's
  form on a checkpoint, or every entry a bundle's evaluation reads.
- `parity`, `oracles`, `long` (parity.py, oracles.py, long.py): a bundle through the runtime (runner.py) against its
  references, judged by the gates of its fidelity mode (gates.py, metrics.py), reported by report.py; `oracles
  --speculative` adds the speculative exactness oracle (speculative.py), recorded speculative streams against the
  bundle's own plain decode.
"""
import argparse
import pathlib


def count(least):
    """An argparse type: an integer of at least `least`."""
    def parse(text):
        value = int(text)
        if value < least:
            raise argparse.ArgumentTypeError(f"{value} is less than {least}")
        return value
    return parse


def add_command(subparsers):
    """Register `soliton eval refs|parity|oracles|long`."""
    from . import long, parity, prompts, refs, report, runner, speculative

    parser = subparsers.add_parser("eval", help="evaluate bundles against MLX references")
    commands = parser.add_subparsers(dest="eval_command", required=True, metavar="command")

    def common(sub):
        sub.add_argument("--reference", help="the reference checkpoint: a Hugging Face repo or a local directory "
                                             "(default: the one the bundle was converted from)")
        sub.add_argument("--revision", help="the reference checkpoint's revision (a Hugging Face commit; default: "
                                            "the bundle's)")
        sub.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                         help="root of the results store (default: harness/results)")

    def bundle_options(sub, dataset_help, positions_help, max_position=False):
        common(sub)
        if dataset_help:
            sub.add_argument("--dataset", help=dataset_help)
        else:
            sub.set_defaults(dataset=None)
        sub.add_argument("--positions", type=count(1), help=positions_help)
        if max_position:
            sub.add_argument("--max-position", type=count(1),
                             help="the end of the last long-context band (default: the bundle's largest KV bucket); "
                                  "`refs` builds long's entry only with it")
        else:
            sub.set_defaults(max_position=None)
        sub.add_argument("--boundary-positions", type=count(0), default=parity.BOUNDARY_POSITIONS,
                         help="evaluated positions per text at which each segment boundary is compared; 0 for none "
                              f"(default: {parity.BOUNDARY_POSITIONS})")
        sub.add_argument("--runtime", choices=runner.RUNTIMES, default="swift",
                         help="the runtime that runs the bundle (default: swift, the C ABI)")
        sub.add_argument("--units", choices=runner.UNITS, default="cpu_and_ne",
                         help="Core ML compute units (default: cpu_and_ne)")

    sub = commands.add_parser("refs", help="build the reference entries of a checkpoint (M0) or a bundle, unless "
                                           "cached")
    sub.add_argument("target", metavar="checkpoint|bundle",
                     help="a bundle, or (M0) a Hugging Face repo or local checkpoint directory")
    bundle_options(sub, f"the parity dataset of a bundle (default: {parity.DATASET})",
                   "checkpoint: teacher-forced positions per prompt, from its end (default: 32); bundle: the parity "
                   f"set's positions over all its texts (default: {parity.POSITIONS})", max_position=True)
    sub.add_argument("--prompts", choices=sorted(prompts.PROMPT_SETS), default="v1",
                     help="checkpoint: the pinned prompt set (default: v1)")
    sub.set_defaults(handler=refs.run_command)
    for name, help_text, dataset_help, positions_help in (
            ("parity", "teacher-forced logits and boundary activations against the reference",
             f"a pinned document or prompt set (default: {parity.DATASET}; v1 is M0's prompt set)",
             f"teacher-forced positions over all the dataset's texts (default: {parity.POSITIONS}; 32 per prompt "
             "on a prompt set)"),
            ("oracles", "the generation oracles (pins, top-1, determinism, fresh context, seams, sentinels, known "
                        "answers; with --speculative, speculative exactness)", None,
             f"the teacher-forced top-1 oracle's positions over the parity set (default: {parity.POSITIONS})"),
            ("long", "teacher-forced KL and top-1 in position bands up to the largest bucket",
             f"a pinned document set (default: {long.DATASET})",
             f"teacher-forced positions per band over all the documents (default: {long.POSITIONS})")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("target", metavar="bundle", help="the bundle to evaluate")
        bundle_options(sub, dataset_help, positions_help, max_position=name == "long")
        if name == "oracles":
            speculative.add_arguments(sub)
        sub.set_defaults(handler=lambda args, name=name: report.run_command(args, name))
