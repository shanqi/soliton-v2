"""The command that writes the MLX checkpoints of Gemma 4 E2B trained for mobile (soliton.models.gemma4.mobile)."""
import argparse
import sys

import mlx.core as mx

from . import MobileError, checkpoint, drafter


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m soliton.models.gemma4.mobile",
                                     description="Write Google's mobile Gemma 4 E2B as the MLX checkpoints that "
                                                 "`soliton convert` reads.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, write, what in (("text", checkpoint.text, "the text model"),
                              ("vision", checkpoint.vision, "the picture encoder")):
        command = commands.add_parser(name, help=f"{what}, from google/gemma-4-E2B-it-qat-mobile-ct")
        command.set_defaults(write=lambda args, write=write: write(args.source, args.output))
        command.add_argument("source", metavar="CHECKPOINT", help="the directory of the downloaded checkpoint")
    command = commands.add_parser("assistant", help="the drafter, from litert-community/gemma-4-E2B-it-litert-lm")
    command.add_argument("source", metavar="FILE", help="gemma-4-E2B-it_coreai_4k.litertlm")
    command.add_argument("--config", required=True, help="config.json of google/gemma-4-E2B-it-assistant")
    command.set_defaults(write=lambda args: drafter.assistant(args.source, args.config, args.output))
    for command in commands.choices.values():
        command.add_argument("-o", "--output", required=True, metavar="DIRECTORY", help="the new checkpoint")
    args = parser.parse_args(argv)
    try:
        with mx.stream(mx.cpu):                                   # it moves bytes: no work for the GPU
            args.write(args)
    except (MobileError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
