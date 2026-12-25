"""The `soliton` command.

Subcommands come from the `soliton.commands` entry-point group: each entry point names a function that
adds its subcommand to the argparse subparsers and sets `handler`, which returns the exit status. The
compiler and the harness each register their own subcommands, so either package can be installed alone.

Only the subcommand being run is loaded, so a harness command never imports the compiler (and a compiler
command never the harness). Every entry point is loaded only to list the commands: `soliton --help`, no
command, or a name that is not a command.
"""
import argparse
import sys
from importlib.metadata import entry_points


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    entries = {entry.name: entry for entry in entry_points(group="soliton.commands")}
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    # `soliton` has no options of its own but -h, so the command, when there is one, is the first argument.
    for name in [argv[0]] if argv and argv[0] in entries else sorted(entries):
        entries[name].load()(subparsers)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
