#!/usr/bin/env python3
"""Check the interface rules: documented, public interfaces only (standard library only).

Source scan (default). Python is read with `ast`; Swift, C and Objective-C as text with comments
removed. It refuses: loading code dynamically or looking it up by string; binding to symbols by name;
underscore-prefixed members of third-party Python packages; Swift modules, framework headers and
linked frameworks that the SDK does not provide; unchecked build flags; and environment variables,
settings keys and entitlements missing from tools/interfaces-allowlist.toml.

Binary scan (--binaries PATH...). Every Mach-O product and object file under PATH may link only
libraries that have an interface stub (.tbd) in the SDK, or Soliton's own libraries, and every symbol
it imports must be exported by an SDK interface stub or defined by a scanned file.

usage:
  python3 tools/check_interfaces.py [--root DIR]
  python3 tools/check_interfaces.py --binaries runtime/.build/debug harness/driver/.build/debug
"""
import argparse
import ast
import functools
import json
import pathlib
import plistlib
import re
import subprocess
import sys
import tomllib

STDLIB = set(sys.stdlib_module_names) | {"__future__"}
SOLITON = {"soliton", "soliton_harness", "soliton_runtime"}
SKIP_DIRS = {".git", ".venv", ".venv-lock", ".build", ".swiftpm", "__pycache__", "knowledge", "work", "out"}
ALLOWLIST = "tools/interfaces-allowlist.toml"
OWN_ENV_PREFIX, OWN_SETTINGS_PREFIX = "SOLITON_", "soliton."
SYSTEM_PATHS = ("/System/", "/usr/lib/", "/Library/Apple/")
FIX_CALL = "call the framework through its headers or Swift interface instead"

# ---------------------------------------------------------------------------------------------- SDK


@functools.cache
def xcrun(*args):
    try:
        out = subprocess.run(["xcrun", "--sdk", "macosx", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return pathlib.Path(out.stdout.strip())


def sdk_path():
    return xcrun("--show-sdk-path")


def sdk_has_module(name, test_code):
    """True if the SDK (or, for test code, the platform's developer frameworks) provides module `name`."""
    sdk = sdk_path()
    candidates = [sdk / f"System/Library/Frameworks/{name}.framework", sdk / f"usr/lib/swift/{name}.swiftmodule",
                  sdk / f"usr/include/{name}"]
    if test_code and xcrun("--show-sdk-platform-path"):
        candidates.append(xcrun("--show-sdk-platform-path") / f"Developer/Library/Frameworks/{name}.framework")
    return any(c.exists() for c in candidates)


TBD_LISTS = re.compile(r"(symbols|weak-symbols|thread-local-symbols|objc-classes|objc-eh-types|objc-ivars)"
                       r":\s*\[(.*?)\]", re.S)
TBD_SECTION = re.compile(r"^([A-Za-z][\w-]*):(.*?)(?=^\S|\Z)", re.M | re.S)
CLASS = ("_OBJC_CLASS_$_", "_OBJC_METACLASS_$_")
OBJC = {"objc-classes": CLASS, "objc_class": CLASS,
        "objc-eh-types": ("_OBJC_EHTYPE_$_",), "objc_eh_type": ("_OBJC_EHTYPE_$_",),
        "objc-ivars": ("_OBJC_IVAR_$_",), "objc_ivar": ("_OBJC_IVAR_$_",)}


def tbd_exports(text):
    """Symbols exported (or re-exported) by one interface stub, TBD v4 (YAML) or v5 (JSON)."""
    out = set()

    def add(kind, names):
        for name in names:
            name = name.strip().strip("'\"")
            if name:
                out.update(p + name for p in OBJC[kind]) if kind in OBJC else out.add(name)

    if text.lstrip().startswith("{"):
        doc = json.loads(text)
        for lib in [doc.get("main_library", {}), *doc.get("libraries", [])]:
            for entry in lib.get("exported_symbols", []) + lib.get("reexported_symbols", []):
                for section in ("data", "text"):
                    for kind, names in entry.get(section, {}).items():
                        add(kind, names)
        return out
    for section in TBD_SECTION.finditer(text):
        if section.group(1) in ("exports", "reexports"):
            for lst in TBD_LISTS.finditer(section.group(2)):
                add(lst.group(1), lst.group(2).split(","))
    return out


@functools.cache
def sdk_exports():
    sdk, out = sdk_path(), set()
    for sub in ("usr/lib", "System/Library/Frameworks"):
        for stub in (sdk / sub).rglob("*.tbd"):
            out |= tbd_exports(stub.read_text(encoding="utf-8", errors="replace"))
    return out


def sdk_provides(install_name):
    sdk, path = sdk_path(), pathlib.PurePosixPath(install_name)
    rel = install_name.lstrip("/")
    stubs = [sdk / (rel + ".tbd"), sdk / str(path.with_suffix(".tbd")).lstrip("/")]
    if ".framework/" in install_name:
        framework = install_name.split(".framework/")[0] + ".framework"
        stubs.append(sdk / framework.lstrip("/") / (pathlib.PurePosixPath(framework).stem + ".tbd"))
    return any(s.exists() for s in stubs)


# ---------------------------------------------------------------------------------------------- source scan


def walk(root, suffixes):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).parts
        if path.is_file() and path.suffix in suffixes and not any(p in SKIP_DIRS for p in rel[:-1]):
            yield path


def is_underscored(name):
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def is_third_party(top):
    return top not in STDLIB and top not in SOLITON


def dotted(node, aliases):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(aliases.get(node.id, node.id))
    return ".".join(reversed(parts))


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript, ast.Starred)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def target_names(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(target_names(e) for e in node.elts)) if node.elts else set()
    if isinstance(node, ast.Starred):
        return target_names(node.value)
    return set()


def literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


STRING_LOOKUPS = {"NSClassFromString", "NSSelectorFromString", "NSProtocolFromString", "lookUpClass",
                  "objc_getClass", "objc_lookUpClass", "sel_registerName", "sel_getUid", "dlopen", "dlsym",
                  "loadBundle", "loadBundleFunctions", "loadBundleVariables"}
LOADERS = {"ctypes.CDLL", "ctypes.PyDLL", "ctypes.cdll.LoadLibrary", "ctypes.pydll.LoadLibrary"}
ENV_CALLS = {"os.getenv", "os.putenv", "os.unsetenv", "os.environ.get", "os.environ.pop", "os.environ.setdefault"}


def scan_python(path, rel, allow, errors):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        errors.append(f"{rel}:{exc.lineno}: cannot parse: {exc.msg}")
        return

    def fail(node, what, fix):
        errors.append(f"{rel}:{node.lineno}: {what}. Fix: {fix}")

    aliases, third = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                aliases[a.asname or top] = a.name if a.asname else top
                if is_third_party(top):
                    third.add(a.asname or top)
                    if any(is_underscored(p) for p in a.name.split(".")):
                        fail(node, f"imports {a.name}, an underscore-prefixed module of a third-party package",
                             "import modules and names without a leading underscore")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
                if is_third_party(top):
                    third.add(a.asname or a.name)
                    if any(is_underscored(p) for p in node.module.split(".")) or is_underscored(a.name):
                        fail(node, f"imports {a.name} from {node.module}: an underscore-prefixed member of a "
                             "third-party package", "import modules and names without a leading underscore")

    # Names bound to values derived from third-party modules (scope-insensitive, to a fixed point).
    bindings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            bindings += [(t, node.value) for t in node.targets]
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            bindings.append((node.target, node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            bindings.append((node.target, node.iter))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            bindings += [(i.optional_vars, i.context_expr) for i in node.items if i.optional_vars is not None]
    changed = True
    while changed:
        changed = False
        for target, value in bindings:
            if root_name(value) in third and not target_names(target) <= third:
                third |= target_names(target)
                changed = True

    def check_env(node, name_node):
        name = literal(name_node)
        if name is None:
            fail(node, "reads or sets an environment variable whose name is not a literal",
                 "use a literal name so it can be checked against the allowlist")
        elif not name.startswith(OWN_ENV_PREFIX) and name not in allow["environment"]:
            fail(node, f"uses environment variable {name}, which is not in {ALLOWLIST}",
                 "add it with where it is documented, or remove it")

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and is_underscored(node.attr) and root_name(node.value) in third:
            fail(node, f"accesses {node.attr}, an underscore-prefixed member of a third-party package",
                 "use members without a leading underscore")
        elif isinstance(node, ast.Subscript) and dotted(node.value, aliases) == "os.environ":
            check_env(node, node.slice)
        elif isinstance(node, ast.Call):
            name = dotted(node.func, aliases) or ""
            last = name.rpartition(".")[2]
            first = node.args[0] if node.args else None
            if last in ("getattr", "setattr", "hasattr", "delattr") and len(node.args) >= 2:
                attr = literal(node.args[1])
                if attr and is_underscored(attr) and root_name(node.args[0]) in third:
                    fail(node, f"reaches {attr}, an underscore-prefixed member of a third-party package, by name",
                         "use members without a leading underscore")
            if last in STRING_LOOKUPS:
                fail(node, f"looks up or loads code by name ({last})", FIX_CALL)
            elif name == "ctypes.util.find_library":
                fail(node, "resolves a system library by name (find_library)", FIX_CALL)
            elif name in LOADERS and first is not None:
                lib = literal(first)
                if isinstance(first, ast.Constant) and first.value is None:
                    fail(node, f"opens the process's own symbol table ({last}(None))", FIX_CALL)
                elif lib is not None and (lib.startswith(SYSTEM_PATHS) or "/" not in lib):
                    fail(node, f"loads library {lib!r} dynamically", FIX_CALL)
            elif name in ENV_CALLS and first is not None:
                check_env(node, first)
            if name == "os.environ.update" and first is not None and isinstance(first, ast.Dict):
                for key in first.keys:
                    if key is not None:
                        check_env(node, key)
            for kw in node.keywords:
                if kw.arg == "env" and isinstance(kw.value, ast.Dict):
                    for key in kw.value.keys:
                        if key is not None:
                            check_env(node, key)
        elif isinstance(node, ast.Attribute) and (dotted(node, aliases) or "").startswith(("ctypes.cdll.",
                                                                                         "ctypes.pydll.")):
            if node.attr != "LoadLibrary":
                fail(node, f"loads library {node.attr!r} by attribute name", FIX_CALL)


def strip_comments(text):
    """Blank out // and /* */ comments, keeping string literals and line numbers."""
    out, i, n = list(text), 0, len(text)
    while i < n:
        if text.startswith('"""', i):
            end = text.find('"""', i + 3)
            i = n if end < 0 else end + 3
        elif text[i] == '"':
            i += 1
            while i < n and text[i] not in '"\n':
                i += 2 if text[i] == "\\" else 1
            i += 1
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            for j in range(i, end):
                if out[j] != "\n":
                    out[j] = " "
            i = end
        else:
            i += 1
    return "".join(out)


TEXT_RULES = [
    (re.compile(r"\b(dlopen|dlsym|dlvsym)\s*\("), "loads code dynamically ({0})"),
    (re.compile(r"#\s*(?:include|import)\s*<dlfcn\.h>"), "includes the dynamic-loading header"),
    (re.compile(r"\b(NSClassFromString|NSSelectorFromString|NSProtocolFromString|objc_getClass|objc_lookUpClass|"
                r"objc_getRequiredClass|objc_getMetaClass|objc_getProtocol|sel_registerName|sel_getUid)\s*\("),
     "looks up code by string ({0})"),
    (re.compile(r"\bSelector\s*\(\s*\""), "builds a selector from a string"),
    (re.compile(r"@_silgen_name\b"), "binds a function to a symbol by name"),
    (re.compile(r"\b(?:Bundle|NSBundle|CFBundle\w*)\b[^\n;]*\"(?:/System/|/Library/Apple/|com\.apple\.)"),
     "loads a system bundle by path or identifier"),
    (re.compile(r"\bunsafeFlags\s*\("), "passes unchecked compiler or linker flags"),
]
ENV_TEXT = re.compile(r"\b(?:getenv|setenv|unsetenv)\s*\(\s*\"([^\"]*)\"|\benvironment\s*\[\s*\"([^\"]*)\"\s*\]")
ENV_DYNAMIC = re.compile(r"\b(?:getenv|setenv|unsetenv)\s*\(\s*(?!\")\S")
SETTINGS_TEXT = re.compile(r"UserDefaults\b[^\n]*?forKey:\s*\"([^\"]*)\"|UserDefaults\s*\(\s*suiteName:\s*\"([^\"]*)\""
                           r"|\bCFPreferences\w*\s*\(\s*(?:CFSTR\(\s*)?\"([^\"]*)\"")
SWIFT_IMPORT = re.compile(r"^[ \t]*(?:@\w+(?:\([^)]*\))?\s+)*import\s+(?:(?:typealias|struct|class|enum|protocol|"
                          r"let|var|func)\s+)?([A-Za-z_]\w*)", re.M)
OBJC_MODULE = re.compile(r"^[ \t]*@import\s+([A-Za-z_]\w*)", re.M)
C_INCLUDE = re.compile(r"^[ \t]*#\s*(?:include|import)\s*<([A-Za-z_][\w+-]*)/", re.M)
LINKED = re.compile(r"\blinkedFramework\s*\(\s*\"([^\"]+)\"")
TARGET = re.compile(r"\.(?:target|executableTarget|testTarget|systemLibrary|binaryTarget)\(\s*name:\s*\"([^\"]+)\"")


def scan_text(path, rel, text, allow, own_modules, errors):
    code = strip_comments(text)
    line_of = lambda pos: code.count("\n", 0, pos) + 1  # noqa: E731
    test_code = "Tests" in path.parts or "tests" in path.parts

    def fail(pos, what, fix):
        errors.append(f"{rel}:{line_of(pos)}: {what}. Fix: {fix}")

    for rule, message in TEXT_RULES:
        for m in rule.finditer(code):
            fail(m.start(), message.format(*m.groups()), FIX_CALL)
    for m in ENV_TEXT.finditer(code):
        name = m.group(1) if m.group(1) is not None else m.group(2)
        if not name.startswith(OWN_ENV_PREFIX) and name not in allow["environment"]:
            fail(m.start(), f"uses environment variable {name}, which is not in {ALLOWLIST}",
                 "add it with where it is documented, or remove it")
    for m in ENV_DYNAMIC.finditer(code):
        fail(m.start(), "reads or sets an environment variable whose name is not a literal",
             "use a literal name so it can be checked against the allowlist")
    for m in SETTINGS_TEXT.finditer(code):
        key = next(g for g in m.groups() if g is not None)
        if not key.startswith(OWN_SETTINGS_PREFIX) and key not in allow["settings"]:
            fail(m.start(), f"uses settings key or domain {key}, which is not in {ALLOWLIST}",
                 "add it with where it is documented, or remove it")
    if sdk_path() is None:
        return
    modules = [(m, m.group(1)) for m in SWIFT_IMPORT.finditer(code)] if path.suffix == ".swift" else \
        [(m, m.group(1)) for m in OBJC_MODULE.finditer(code)]
    manifest = {"PackageDescription"} if path.name == "Package.swift" else set()
    for m, name in modules:
        if name not in own_modules | manifest and not sdk_has_module(name, test_code):
            fail(m.start(), f"imports module {name}, which the SDK does not provide",
                 "use SDK frameworks and Soliton modules only")
    for m in C_INCLUDE.finditer(code):
        name = m.group(1)
        if name not in own_modules and not sdk_has_module(name, test_code):
            fail(m.start(), f"includes headers of {name}, which the SDK does not provide",
                 "use SDK headers and Soliton headers only")
    for m in LINKED.finditer(code):
        if not (sdk_path() / f"System/Library/Frameworks/{m.group(1)}.framework").exists():
            fail(m.start(), f"links framework {m.group(1)}, which the SDK does not provide",
                 "link SDK frameworks only")


def load_allowlist(root):
    path = root / ALLOWLIST
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {k: set(data.get(k, {})) for k in ("environment", "settings", "entitlements")}


def check_sources(root):
    errors, allow = [], load_allowlist(root)
    own_modules = set()
    for manifest in walk(root, {".swift"}):
        if manifest.name == "Package.swift":
            own_modules |= {t.replace("-", "_") for t in TARGET.findall(manifest.read_text(encoding="utf-8"))}
    scanned = 0
    for path in walk(root, {".py", ".swift", ".c", ".h", ".m", ".mm", ".cpp", ".entitlements"}):
        rel = path.relative_to(root)
        scanned += 1
        if path.suffix == ".py":
            scan_python(path, rel, allow, errors)
        elif path.suffix == ".entitlements":
            for key in plistlib.loads(path.read_bytes()):
                if key not in allow["entitlements"]:
                    errors.append(f"{rel}: entitlement {key} is not in {ALLOWLIST}. Fix: add it with where it is "
                                  "documented, or remove it")
        else:
            scan_text(path, rel, path.read_text(encoding="utf-8", errors="replace"), allow, own_modules, errors)
    if sdk_path() is None:
        print("note: no macOS SDK found; module, header and framework checks were skipped")
    return errors, scanned


# ---------------------------------------------------------------------------------------------- binary scan

MACHO_MAGIC = {b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
               b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


def macho_files(paths):
    seen = set()
    for base in paths:
        base = base.resolve()
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for path in files:
            parts = path.relative_to(base).parts if path != base else ()
            if any(p.endswith((".xctest", ".dSYM", "Tests.build")) or p in ("ModuleCache", "index") for p in parts):
                continue
            real = path.resolve()
            if real in seen:
                continue
            with open(real, "rb") as f:
                if f.read(4) in MACHO_MAGIC:
                    seen.add(real)
                    yield path


def tool_lines(*cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip() and not line.rstrip().endswith(":")]


# Symbols the static linker defines for every image (the image's own Mach-O header), so no stub lists them.
LINKER_DEFINED = {"___dso_handle", "__mh_execute_header", "__mh_dylib_header", "__mh_bundle_header"}


def stub_target(symbol):
    """The symbol a reference resolves to: object files call `_objc_msgSend$<selector>` stubs, which the
    linker generates from `_objc_msgSend`, so no interface stub lists them by name."""
    return "_objc_msgSend" if symbol.startswith("_objc_msgSend$") else symbol


def check_binaries(paths):
    if sdk_path() is None:
        return ["the binary scan needs Xcode's command-line tools (xcrun, otool, nm)"], 0
    files, errors = list(macho_files(paths)), []
    names = {p.name for p in files}
    defined = set()
    for path in files:
        defined |= {line.split()[-1] for line in tool_lines("nm", "-gU", str(path))}
    exports = sdk_exports()
    for path in files:
        own_id = set(tool_lines("otool", "-D", str(path)))
        for line in tool_lines("otool", "-L", str(path)):
            dep = line.split(" (compatibility")[0].strip()
            if dep in own_id:
                continue
            if dep.startswith(("@rpath/", "@loader_path/", "@executable_path/")):
                if pathlib.PurePosixPath(dep).name not in names:
                    errors.append(f"{path}: links {dep}, which is not among the scanned Soliton libraries. "
                                  "Fix: link only SDK libraries and Soliton targets")
            elif not sdk_provides(dep):
                errors.append(f"{path}: links {dep}, which has no interface stub in the SDK. "
                              "Fix: link only SDK libraries and Soliton targets")
        missing = sorted(s for s in tool_lines("nm", "-u", str(path)) if stub_target(s) not in exports
                         and s not in defined and s not in LINKER_DEFINED)
        if missing:
            shown = ", ".join(missing[:10]) + (f", … ({len(missing)} in all)" if len(missing) > 10 else "")
            errors.append(f"{path}: imports symbols that no SDK interface stub exports and no scanned file defines: "
                          f"{shown}. Fix: {FIX_CALL}")
    return errors, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    ap.add_argument("--binaries", nargs="+", type=pathlib.Path, help="Mach-O files or directories to scan")
    args = ap.parse_args()
    if args.binaries:
        errors, count = check_binaries([p if p.is_absolute() else args.root / p for p in args.binaries])
        what = "Mach-O files"
    else:
        errors, count = check_sources(args.root.resolve())
        what = "source files"
    for e in errors:
        print("error:", e)
    print(f"checked {count} {what}: {len(errors)} interface-rule violations")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
