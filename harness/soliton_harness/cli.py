"""The `soliton` command.

Subcommands come from the `soliton.commands` entry-point group: each entry point names a function that
adds its subcommand to the argparse subparsers and sets `handler`, which returns the exit status. The
compiler and the harness each register their own subcommands, so either package can be installed alone.
"""
import argparse
import sys
from importlib.metadata import entry_points


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for entry in sorted(entry_points(group="soliton.commands"), key=lambda e: e.name):
        entry.load()(subparsers)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
