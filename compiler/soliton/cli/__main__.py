"""`python -m soliton.cli <command> …`: the compiler's own commands (soliton.cli.COMMANDS), as the `soliton` command
runs them, for a process that needs no harness; `soliton convert` runs each stage this way, in a process of its own."""
import argparse
import sys

from soliton import cli


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for add in cli.COMMANDS:
        add(subparsers)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
