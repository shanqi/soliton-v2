#!/usr/bin/env python3
"""Check every model package under compiler/soliton/models/ (standard library only).

A package needs its files (spec.py, guards.py, overrides.py, host.py and tests/), a parity test for each authoring
override and composite marker it declares, and a failing-config test for each guard. Declarations are read with
`ast` from every module of the package outside tests/:
- each `Override(...)` or `CompositeMarker(...)` call's parity test (its `parity_test` argument, a "path::name"
  string) must be a top-level `def test_...` in a `test_*.py` file under the package's own tests/;
- each `Guard(...)` needs a literal name, and that name, like the config-keys-accounted guard every family has, must
  appear as a string constant in tests/test_guards.py.
The check is static: it cannot see that a test is skipped, nor tell a guard's name in a test case from the same
string anywhere else in tests/test_guards.py. Tiny-config conformance tests (author → trace → lower → fp32 CPU run vs
MLX) join these checks once those stages exist.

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
    if isinstance(node, ast.Name):
        return names.get(node.id)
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


def argument(node, keyword, index):
    found = next((k.value for k in node.keywords if k.arg == keyword), None)
    if found is None and index is not None and len(node.args) > index:
        found = node.args[index]
    return found


def modules(package):
    return sorted(p for p in package.rglob("*.py") if "tests" not in p.relative_to(package).parts)


def has_test(root, package, ref):
    """Whether `ref` names a top-level test function in a test_*.py file under the package's tests/."""
    m = TEST_REF.match(ref or "")
    if not m:
        return False
    path = (root / m["path"]).resolve()
    tests = (package / "tests").resolve()
    if tests not in path.parents or not path.name.startswith("test_") or not path.is_file():
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return m["name"].startswith("test_") and any(isinstance(n, ast.FunctionDef) and n.name == m["name"]
                                                 for n in tree.body)


def check_package(root, package):
    rel, errors = package.relative_to(root), []
    errors += [f"{rel}: no {f}. Fix: every model package has {', '.join(REQUIRED)}" for f in REQUIRED
               if not (package / f).is_file()]
    guards = [KEYS_GUARD]
    for path in modules(package):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = constants(tree)
        for call_name, index in DECLARATIONS.items():
            for node in calls(tree, call_name):
                where = f"{path.relative_to(root)}:{node.lineno}: {call_name}"
                arg = argument(node, "parity_test", index)
                ref = None if arg is None else text_of(arg, names)
                if arg is None:
                    errors.append(f"{where} declares no parity test. Fix: give it parity_test=\"path::test_name\"")
                elif ref is None:
                    errors.append(f"{where} gives its parity test as an expression this check cannot read. Fix: a "
                                  "string literal, an f-string over module-level strings, or such a module-level name")
                elif not has_test(root, package, ref):
                    errors.append(f"{where} names parity test {ref}, which is no top-level test function under "
                                  f"{rel}/tests/. Fix: write that test against the stock MLX code")
        for node in calls(tree, "Guard"):
            name = argument(node, "name", 0)
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                guards.append(name.value)
            else:
                errors.append(f"{path.relative_to(root)}:{node.lineno}: Guard without a literal name. Fix: name each "
                              "guard with a string literal, so its failing-config test can be checked")
    test_guards = package / "tests" / "test_guards.py"
    if test_guards.is_file():
        tested = {n.value for n in ast.walk(ast.parse(test_guards.read_text(encoding="utf-8")))
                  if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        errors += [f"{rel}: guard {name} has no failing-config test in tests/test_guards.py. Fix: add a config that "
                   "fails it" for name in guards if name not in tested]
    return errors


def check(root):
    models = root / MODELS
    packages = sorted(p for p in models.iterdir() if (p / "__init__.py").is_file()) if models.is_dir() else []
    return [e for package in packages for e in check_package(root, package)], len(packages)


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
