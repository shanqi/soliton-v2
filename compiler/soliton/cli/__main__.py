"""`python -m soliton.cli [--peak-footprint FILE] <command> …`: the compiler's own commands (soliton.cli.COMMANDS),
as the `soliton` command runs them, for a process that needs no harness; `soliton convert` runs each stage this way,
in a process of its own. With --peak-footprint, the process writes its peak footprint (the system `footprint` tool's
phys_footprint_peak for this process, which counts the GPU buffers it owns, as a resident set does not) to FILE as
JSON as it exits, whatever its command's status."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

from soliton import cli

FOOTPRINT = "/usr/bin/footprint"


def write_peak_footprint(path):
    """This process's peak footprint into `path` ({"peak_footprint_bytes": n}), from the system's `footprint` tool;
    nothing when the tool gives none."""
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "footprint.json"
        proc = subprocess.run([FOOTPRINT, "-p", str(os.getpid()), "-f", "bytes", "-j", str(out)], capture_output=True,
                              close_fds=False, check=False)                     # posix_spawn: no fork of this process
        try:
            peak = json.loads(out.read_text())["processes"][0]["auxiliary"]["phys_footprint_peak"]
        except (OSError, ValueError, KeyError, IndexError):
            return
    if proc.returncode == 0:
        pathlib.Path(path).write_text(json.dumps({"peak_footprint_bytes": peak}) + "\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    report = None
    if argv[:1] == ["--peak-footprint"] and len(argv) > 1:
        report, argv = argv[1], argv[2:]
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for add in cli.COMMANDS:
        add(subparsers)
    try:
        args = parser.parse_args(argv)
        return args.handler(args)
    finally:
        if report is not None:
            write_peak_footprint(report)


if __name__ == "__main__":
    sys.exit(main())
