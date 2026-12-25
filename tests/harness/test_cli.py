"""soliton_harness.cli: the `soliton` command loads the subcommand it runs, and no other."""
import subprocess
import sys
from importlib.metadata import entry_points

import pytest

from soliton_harness import cli

COMMANDS = sorted(entry_points(group="soliton.commands"), key=lambda entry: entry.name)
HARNESS = [entry.name for entry in COMMANDS if entry.value.startswith("soliton_harness.")]
LOADED = """
import sys
from soliton_harness import cli
try:
    cli.main(sys.argv[1:])
except SystemExit as exit:
    assert exit.code == 0, exit.code
print(*sorted(name for name in sys.modules if name.split(".")[0] in ("soliton", "soliton_harness")))
"""


def loaded(*argv):
    """The Soliton modules a fresh interpreter holds after `soliton <argv>`."""
    proc = subprocess.run([sys.executable, "-c", LOADED, *argv], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.splitlines()[-1].split()


class Entry:
    def __init__(self, name, loads):
        self.name, self.loads = name, loads

    def load(self):
        self.loads.append(self.name)

        def add(subparsers):
            subparsers.add_parser(self.name, help=f"the {self.name} command").set_defaults(handler=lambda args: 7)

        return add


@pytest.fixture
def loads(monkeypatch):
    out = []
    monkeypatch.setattr(cli, "entry_points", lambda group: [Entry(n, out) for n in ("beta", "alpha", "gamma")])
    return out


def test_only_the_command_being_run_is_loaded(loads):
    assert cli.main(["beta"]) == 7 and loads == ["beta"]


@pytest.mark.parametrize("argv", [["--help"], [], ["delta"], ["-h", "beta"]])
def test_every_command_is_loaded_to_list_them(loads, capsys, argv):
    with pytest.raises(SystemExit) as exit:
        cli.main(argv)
    assert loads == ["alpha", "beta", "gamma"] and exit.value.code == (0 if "-h" in argv or "--help" in argv else 2)
    out = capsys.readouterr()
    if exit.value.code == 0:
        assert all(f"the {name} command" in out.out for name in loads)
    elif argv:
        assert "invalid choice: 'delta'" in out.err


def test_the_arguments_default_to_the_command_line(loads, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["soliton", "gamma"])
    assert cli.main() == 7 and loads == ["gamma"]


@pytest.mark.parametrize("command", HARNESS)
def test_a_harness_command_imports_nothing_from_the_compiler(command):
    """AGENTS.md: the harness never imports the compiler. The command once loaded every entry point of the group,
    the compiler's among them, before it parsed its arguments."""
    modules = loaded(command, "--help")
    assert "soliton_harness.cli" in modules
    assert [name for name in modules if name.split(".")[0] == "soliton"] == []


def test_help_lists_every_installed_command():
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "--help"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    listed = [line.split()[0] for line in proc.stdout.splitlines() if line.startswith("    ") and line[4] != " "]
    assert listed == [entry.name for entry in COMMANDS] and {"bench", "eval", "placement", "store"} <= set(listed)
