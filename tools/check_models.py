#!/usr/bin/env python3
"""Check every model package under compiler/soliton/models/ (standard library only).

A package needs its files (spec.py, guards.py, overrides.py, host.py and tests/), a parity test for each authoring
override and composite marker it declares, and a failing-config test for each guard. Declarations are read with
`ast`: the parity test of each `Override(...)` or `CompositeMarker(...)` call (the `parity_test` argument, a
"path::function" string) must name a test function that exists, and the name of each `Guard(...)` (and the
generic config-keys-accounted guard of a `ConfigKeys(...)`) must appear in tests/test_guards.py. Tiny-config
conformance tests (author → trace → lower → fp32 CPU run vs MLX) join these checks once those stages exist.

usage: python3 tools/check_models.py [--root DIR]
"""
import argparse
import ast
import pathlib
import re
import sys

MODELS = "compiler/soliton/models"
REQUIRED = ("__init__.py", "spec.py", "guards.py", "overrides.py", "host.py", "tests/__init__.py",
            "tests/test_guards.py")
DECLARATIONS = {"Override": 5, "CompositeMarker": None}       # call name -> positional index of parity_test
KEYS_GUARD = "config-keys-accounted"
TEST_REF = re.compile(r"^(?P<path>[\w./-]+\.py)::(?P<name>\w+)$")


def constants(tree):
    """Module-level string constants, for resolving f-strings such as f"{TESTS}/test_x.py::test_y"."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            found.update({t.id: node.value.value for t in node.targets if isinstance(t, ast.Name)})
    return found


def text_of(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id in names:
                parts.append(names[v.value.id])
            else:
                return None
        return "".join(parts)
    return None


def calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == name:
            yield node


def parity_tests(path):
    """(call name, line, parity-test reference or None) for each override and marker declared in `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = constants(tree)
    for call_name, index in DECLARATIONS.items():
        for node in calls(tree, call_name):
            arg = next((k.value for k in node.keywords if k.arg == "parity_test"), None)
            if arg is None and index is not None and len(node.args) > index:
                arg = node.args[index]
            yield call_name, node.lineno, None if arg is None else text_of(arg, names)


def guard_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [n.args[0].value for n in calls(tree, "Guard") if n.args and isinstance(n.args[0], ast.Constant)]
    return found + ([KEYS_GUARD] if any(True for _ in calls(tree, "ConfigKeys")) else [])


def has_test(root, ref):
    m = TEST_REF.match(ref or "")
    if not m or not (root / m["path"]).is_file():
        return False
    tree = ast.parse((root / m["path"]).read_text(encoding="utf-8"))
    return any(isinstance(n, ast.FunctionDef) and n.name == m["name"] for n in ast.walk(tree))


def check(root):
    errors, packages = [], 0
    models = root / MODELS
    for package in sorted(p for p in models.iterdir() if (p / "__init__.py").is_file()) if models.is_dir() else []:
        packages += 1
        rel = package.relative_to(root)
        missing = [f for f in REQUIRED if not (package / f).is_file()]
        errors += [f"{rel}: no {f}. Fix: every model package has {', '.join(REQUIRED)}" for f in missing]
        if (package / "overrides.py").is_file():
            for call_name, line, ref in parity_tests(package / "overrides.py"):
                where = f"{rel}/overrides.py:{line}: {call_name}"
                if ref is None:
                    errors.append(f"{where} declares no parity test. Fix: give it parity_test=\"path::test_name\"")
                elif not has_test(root, ref):
                    errors.append(f"{where} names parity test {ref}, which does not exist. Fix: write that test "
                                  "against the stock MLX code")
        if (package / "guards.py").is_file() and (package / "tests/test_guards.py").is_file():
            tests = (package / "tests/test_guards.py").read_text(encoding="utf-8")
            errors += [f"{rel}/guards.py: guard {name} has no failing-config test in tests/test_guards.py. Fix: add a "
                       f"config that fails it" for name in guard_names(package / "guards.py")
                       if f'"{name}"' not in tests and f"'{name}'" not in tests]
    return errors, packages


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors, packages = check(args.root.resolve())
    for e in errors:
        print(f"error: {e}")
    print(f"checked {packages} model package{'s' if packages != 1 else ''}: {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
