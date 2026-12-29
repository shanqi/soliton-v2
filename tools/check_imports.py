#!/usr/bin/env python3
"""Check the dependency rules between Soliton's trees and modules (standard library only).

Python imports are read with `ast`, including relative imports and literal `importlib.import_module`
calls; Swift package manifests and `import` lines are read as text. The tables below mirror the
dependency rules of the architecture documents: tree rules apply to every file, module rules to
non-test files. Changing a rule means changing this file and those documents in one reviewed change.

usage: python3 tools/check_imports.py [--root DIR]
"""
import argparse
import ast
import pathlib
import re
import sys

STDLIB = set(sys.stdlib_module_names) | {"__future__"}
SOLITON = {"soliton", "soliton_harness", "soliton_runtime"}
SKIP_DIRS = {".git", ".venv", ".venv-lock", ".build", ".swiftpm", "__pycache__", "knowledge", "work", "out"}
FIX = "remove the import, or change the rule in tools/check_imports.py and the architecture documents"

# Python trees: directory -> (package, Soliton packages it may import, third-party packages it may import).
# Processes are not imports: `soliton convert` (compiler/) runs the harness's `soliton placement` in a process of its
# own for the planned residency (ADR-050), and imports nothing of it.
TREES = {
    "compiler": ("soliton", {"soliton", "soliton_runtime"},
                 {"mlx", "mlx_lm", "mlx_vlm", "coremltools", "numpy", "safetensors", "jsonschema", "coreai"}),
    "runtime/python": ("soliton_runtime", {"soliton_runtime"}, {"numpy", "coremltools"}),
    "harness": ("soliton_harness", {"soliton_harness", "soliton_runtime"},
                {"mlx", "mlx_lm", "huggingface_hub", "coremltools", "numpy", "jsonschema", "pandas", "lm_eval",
                 "yaml"}),
    "tools": (None, set(), set()),
}

# Module rules: module -> (Soliton modules it may import besides itself, third-party packages).
# "*" allows every module of its own package. A module missing from its package's table fails, so
# new modules are placed in the architecture before they are written.
MODULES = {
    "soliton": {
        "soliton": ({"*", "soliton_runtime"}, {"*"}),
        "soliton.cli": ({"*", "soliton_runtime"}, {"*"}),
        "soliton.models": ({"soliton.authoring", "soliton.trace.markers", "soliton.trace.plan", "soliton.trace.shims",
                            "soliton.trace.capture"}, {"mlx", "mlx_lm"}),
        # Writes the checkpoints the family reads from the files Google publishes; only its drafter needs Core AI's
        # package, to read the program that holds it.
        "soliton.models.gemma4.mobile": ({"soliton.models.gemma4"}, {"mlx"}),
        "soliton.models.gemma4.mobile.drafter": ({"soliton.models.gemma4"}, {"mlx", "numpy", "coreai"}),
        "soliton.authoring": ({"soliton.ir"}, {"mlx"}),
        "soliton.trace": ({"soliton.authoring", "soliton.ir"}, {"mlx", "mlx_lm"}),
        "soliton.ir": (set(), {"numpy"}),
        "soliton.interp": ({"soliton.ir"}, {"numpy"}),
        "soliton.lower": ({"soliton.ir", "soliton.interp", "soliton.quant"}, set()),
        "soliton.quant": (set(), {"numpy", "mlx"}),
        "soliton.backends": ({"soliton.ir"}, {"coremltools", "numpy"}),
        "soliton.bundle": ({"soliton.ir"}, set()),
    },
    "soliton_harness": {
        "soliton_harness": ({"*"}, set()),
        "soliton_harness.cli": ({"*"}, set()),
        "soliton_harness.hardware": ({"*"}, {"coremltools"}),
        "soliton_harness.bench": ({"*"}, set()),
        "soliton_harness.checkpoints": ({"*"}, {"huggingface_hub"}),
        "soliton_harness.engines": ({"*", "soliton_runtime"}, {"mlx", "mlx_lm", "numpy"}),
        "soliton_harness.workloads": ({"*"}, set()),
        "soliton_harness.content_prompts": ({"*"}, set()),
        "soliton_harness.matrix": ({"*"}, {"yaml"}),
        "soliton_harness.probes": ({"*", "soliton_runtime"}, {"coremltools", "numpy"}),
        "soliton_harness.placement": ({"*", "soliton_runtime"}, {"coremltools"}),
        "soliton_harness.energy": ({"*"}, set()),
        "soliton_harness.eval": ({"*", "soliton_runtime"}, {"mlx", "mlx_lm", "numpy"}),
        "soliton_harness.speculate": ({"*", "soliton_runtime"}, set()),
        "soliton_harness.stats": ({"*"}, {"numpy"}),
        "soliton_harness.records": ({"*"}, {"numpy"}),
        "soliton_harness.schemas": ({"*"}, {"jsonschema"}),
        "soliton_harness.store": ({"*"}, {"numpy"}),
        "soliton_harness.report": ({"*"}, {"pandas"}),
    },
    "soliton_runtime": {
        "soliton_runtime": ({"*"}, {"numpy"}),
        "soliton_runtime.binding": ({"*"}, {"numpy"}),
        "soliton_runtime.bundle": ({"*"}, {"numpy"}),
        "soliton_runtime.prototype": ({"*"}, {"numpy", "coremltools"}),
        "soliton_runtime.pictures": ({"*"}, {"numpy", "coremltools"}),
    },
}

# Swift trees: directory -> (Soliton modules its sources and manifest may use, Soliton packages it may depend on).
SWIFT_MODULES = {"CSoliton", "SolitonRuntime", "SolitonKit", "SolitonBenchCore"}
SWIFT_TREES = {
    "runtime": ({"CSoliton", "SolitonRuntime", "SolitonKit"}, set()),
    "harness/driver": ({"CSoliton", "SolitonBenchCore"}, {"runtime"}),
    "app": ({"SolitonKit", "SolitonBenchCore"}, {"runtime", "harness/driver"}),
}
SWIFT_IMPORT = re.compile(r"^[ \t]*(?:@\w+(?:\([^)]*\))?\s+)*import\s+(?:(?:typealias|struct|class|enum|protocol|"
                          r"let|var|func)\s+)?([A-Za-z_]\w*)", re.M)
PACKAGE_PATH = re.compile(r"\.package\(\s*(?:name:\s*\"[^\"]*\"\s*,\s*)?path:\s*\"([^\"]+)\"")
PACKAGE_URL = re.compile(r"\.package\(\s*(?:name:\s*\"[^\"]*\"\s*,\s*)?url:")
PRODUCT = re.compile(r"\.product\(\s*name:\s*\"([^\"]+)\"\s*,\s*package:\s*\"([^\"]+)\"")


def line_at(text, pos):
    return text.count("\n", 0, pos) + 1


def walk(base, suffixes):
    if not base.is_dir():
        return
    for path in sorted(base.rglob("*")):
        rel = path.relative_to(base).parts
        if path.is_file() and path.suffix in suffixes and not any(p in SKIP_DIRS for p in rel[:-1]):
            yield path


def is_test(path):
    return path.name.startswith("test_") or path.name == "conftest.py" or "tests" in path.parts


def module_of(tree_dir, path):
    parts = list(path.relative_to(tree_dir).with_suffix("").parts)
    is_pkg = parts[-1] == "__init__"
    if is_pkg:
        parts = parts[:-1]
    return ".".join(parts), is_pkg


def imports(source, module, is_pkg, known):
    """Yield (line, module) for each import; `from X import Y` counts as X.Y when X.Y is a module."""
    package = module if is_pkg else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(parts + ([node.module] if node.module else []))
            names = [f"{base}.{a.name}" for a in node.names if a.name != "*"]
            sub = [n for n in names if n in known]
            yield from ((node.lineno, n) for n in (sub or [base]))
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and ((isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                   or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__")))):
            if not node.args[0].value.startswith("."):
                yield node.lineno, node.args[0].value


def within(name, prefix):
    return name == prefix or name.startswith(prefix + ".")


def rule_for(package, module):
    table = MODULES.get(package, {})
    # The package root's rule covers the root module only, not every module below it.
    matches = [m for m in table if within(module, m) and (m != package or module == package)]
    return (max(matches, key=len), table[max(matches, key=len)]) if matches else (None, None)


def check_python(root):
    errors, sources = [], []
    for tree, (package, _, _) in TREES.items():
        tree_dir = root / tree
        for path in walk(tree_dir, {".py"}):
            sources.append((tree, package, tree_dir, path))
    known = {module_of(d, p)[0] for _, pkg, d, p in sources if pkg}
    for tree, package, tree_dir, path in sources:
        _, soliton_ok, third_ok = TREES[tree]
        rel = path.relative_to(root)
        module, is_pkg = module_of(tree_dir, path) if package else ("", False)
        in_package = bool(package) and within(module, package)
        test = is_test(path)
        name, rule = rule_for(package, module) if in_package and not test else (None, None)
        if in_package and not test and rule is None:
            errors.append(f"{rel}: module {module} has no dependency rule. Fix: add it to MODULES in "
                          "tools/check_imports.py and to the architecture documents")
            continue
        try:
            found = list(imports(path.read_text(encoding="utf-8"), module, is_pkg, known))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: cannot parse: {exc.msg}")
            continue
        for line, imp in found:
            top = imp.split(".")[0]
            if not top or top in STDLIB:
                continue
            where = f"{rel}:{line}: imports {imp}"
            if top in SOLITON:
                if top not in soliton_ok:
                    allowed = ", ".join(sorted(soliton_ok)) or "no Soliton package"
                    errors.append(f"{where}; {tree}/ may import {allowed}. Fix: {FIX}")
                elif rule is not None and not within(imp, name):
                    internal, _ = rule
                    ok = any(within(imp, a) for a in internal if a != "*")
                    ok = ok or ("*" in internal and top == package)
                    if not ok:
                        allowed = ", ".join(sorted(a for a in internal if a != "*")) or "nothing else"
                        if "*" in internal:
                            allowed = f"its own package, {allowed}"
                        errors.append(f"{where}; {name} may import {allowed}. Fix: {FIX}")
            elif tree == "tools":
                errors.append(f"{where}; tools/ uses the standard library only. Fix: {FIX}")
            elif not test:
                allowed_third = rule[1] if rule is not None else third_ok
                if "*" in allowed_third:
                    allowed_third = third_ok
                if top not in allowed_third:
                    scope = name or f"{tree}/"
                    listed = ", ".join(sorted(allowed_third)) or "no third-party package"
                    errors.append(f"{where}; {scope} may import {listed}. Fix: {FIX}")
    return errors, len(sources)


def check_swift(root):
    errors, scanned = [], 0
    for tree, (modules_ok, packages_ok) in SWIFT_TREES.items():
        tree_dir = root / tree
        for path in walk(tree_dir, {".swift"}):
            scanned += 1
            rel, text = path.relative_to(root), path.read_text(encoding="utf-8")
            if path.name == "Package.swift":
                for m in PACKAGE_URL.finditer(text):
                    errors.append(f"{rel}:{line_at(text, m.start())}: depends on a package by URL; {tree}/ may depend "
                                  f"only on Soliton packages. Fix: {FIX}")
                for m in PACKAGE_PATH.finditer(text):
                    target = (path.parent / m.group(1)).resolve()
                    try:
                        target_rel = target.relative_to(root.resolve()).as_posix()
                    except ValueError:
                        target_rel = str(target)
                    if target_rel not in packages_ok:
                        allowed = ", ".join(sorted(packages_ok)) or "no other package"
                        errors.append(f"{rel}:{line_at(text, m.start())}: depends on {target_rel}; {tree}/ may depend "
                                      f"on {allowed}. Fix: {FIX}")
                for m in PRODUCT.finditer(text):
                    if m.group(1) in SWIFT_MODULES and m.group(1) not in modules_ok:
                        errors.append(f"{rel}:{line_at(text, m.start())}: uses product {m.group(1)}; {tree}/ may use "
                                      f"{', '.join(sorted(modules_ok))}. Fix: {FIX}")
                continue
            for m in SWIFT_IMPORT.finditer(text):
                if m.group(1) in SWIFT_MODULES and m.group(1) not in modules_ok:
                    errors.append(f"{rel}:{line_at(text, m.start())}: imports {m.group(1)}; {tree}/ may import "
                                  f"{', '.join(sorted(modules_ok))}. Fix: {FIX}")
    return errors, scanned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    args = ap.parse_args()
    root = args.root.resolve()
    py_errors, py_count = check_python(root)
    swift_errors, swift_count = check_swift(root)
    for e in py_errors + swift_errors:
        print("error:", e)
    total = len(py_errors) + len(swift_errors)
    print(f"checked {py_count} Python and {swift_count} Swift files: {total} dependency-rule violations")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
