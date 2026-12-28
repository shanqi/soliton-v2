"""tools/build_release.py: the runtime library's release files and the checks they must pass. The Swift build is stood
in for by a `swift` that compiles a small C library with the header's functions, so these tests take seconds; the
release workflow runs the tool on the real one."""
import ast
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
VERSION = "0.1.0"
ARCHIVE = f"soliton-runtime-{VERSION}-macos-arm64.tar.gz"
SYMBOLS = f"soliton-runtime-{VERSION}-macos-arm64-symbols.tar.gz"
LINK = ("-arch", "arm64", "-mmacosx-version-min=15.0", "-install_name", "@rpath/libsoliton.dylib", "-rpath",
        "@loader_path")

# `swift build` as the tool calls it. Like SwiftPM it adds search paths of the build machine, and like Xcode 27's a
# version of its own after the linker flags it is given.
SWIFT = """#!{python}
import pathlib
import subprocess
import sys

args = sys.argv[1:]
if args == ["--version"]:
    print("swift-driver version: 1 Apple Swift version 0.0 (a stand-in)")
    sys.exit()
products = pathlib.Path(args[args.index("--scratch-path") + 1]) / "products"
if "--show-bin-path" in args:
    print(products)
    sys.exit()
products.mkdir(parents=True)
flags = [a for flag, value in zip(args, args[1:]) if flag == "-Xlinker" for a in (flag, value)]
source = pathlib.Path(args[args.index("--package-path") + 1]) / "library.c"
subprocess.run(["clang", "-g", "-dynamiclib", *{link}, "-rpath", "/usr/lib/swift", "-rpath", products, *flags,
                "-current_version", "1", "-compatibility_version", "1", "-o", products / "libsoliton.dylib", source],
               check=True)
"""


@pytest.fixture(scope="module")
def release():
    """The tool as a module, to call one check at a time."""
    spec = importlib.util.spec_from_file_location("build_release", REPO / "tools" / "build_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def functions(release):
    return sorted(release.header_functions((REPO / release.HEADER).read_text(encoding="utf-8")))


def library_source(release):
    return "static __attribute__((noinline)) int local_helper(int n) { return n * 3; }\n" + "".join(
        f"int {name}(int n) {{ return local_helper(n) + {i}; }}\n" for i, name in enumerate(functions(release)))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """The environment the tool runs in: the stand-in `swift` first on the PATH, and git with no settings of its own."""
    bin_dir = tmp_path_factory.mktemp("bin")
    (bin_dir / "swift").write_text(SWIFT.format(python=sys.executable, link=LINK))
    (bin_dir / "swift").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CONFIG_SYSTEM": os.devnull}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):  # set when the tests run from a hook
        env.pop(name, None)
    for role in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{role}_NAME": "a", f"GIT_{role}_EMAIL": "1+a@users.noreply.github.com"}
    return env


@pytest.fixture(scope="module")
def working_copy(release, env, tmp_path_factory):
    """working_copy() makes a git working copy with what the tool reads, its library in C."""

    def make():
        root = tmp_path_factory.mktemp("copy") / "repo"
        for path in (release.HEADER, "runtime/Sources/SolitonRuntime/Bundle.swift", *release.LICENSES,
                     "compiler/soliton/bundle/__init__.py", "compiler/soliton/models/qwen3_5/__init__.py"):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / path, root / path)
        (root / "runtime" / "library.c").write_text(library_source(release))
        (root / ".gitignore").write_text("/out/\n")
        for argv in (["init", "--quiet"], ["add", "--all"], ["commit", "--quiet", "-m", "a commit"]):
            subprocess.run(["git", *argv], cwd=root, check=True, env=env)
        return root

    return make


@pytest.fixture(scope="module")
def build(env):
    """build(root) runs the tool on a working copy; returns (exit code, combined output)."""

    def run(root, *args, version=VERSION):
        proc = subprocess.run([sys.executable, str(REPO / "tools" / "build_release.py"), "--root", str(root),
                               "--version", version, *map(str, args)], capture_output=True, text=True, env=env)
        return proc.returncode, proc.stdout + proc.stderr

    return run


@pytest.fixture(scope="module")
def built(working_copy, build):
    """(a working copy, the release files the tool made in it)."""
    root = working_copy()
    code, out = build(root)
    assert code == 0, out
    return root, root / "out" / "release" / VERSION


@pytest.fixture
def files(built, tmp_path):
    """The release files, copied for a test to change."""
    return pathlib.Path(shutil.copytree(built[1], tmp_path / "files"))


@pytest.fixture
def unpacked(built, tmp_path):
    """The archive's contents, unpacked for a test to change."""
    with tarfile.open(built[1] / ARCHIVE) as tar:
        tar.extractall(tmp_path / "unpacked", filter="data")
    return tmp_path / "unpacked"


@pytest.fixture
def compiled(release, tmp_path):
    """compiled(*flags) compiles the C library with these flags after the usual ones, which they override."""

    def cc(*flags, extra="", source=None, name="libsoliton.dylib", link=LINK):
        path = tmp_path / f"{name}.c"
        path.write_text((library_source(release) if source is None else source) + extra)
        subprocess.run(["clang", "-dynamiclib", *link, "-current_version", VERSION, "-compatibility_version", VERSION,
                        *map(str, flags), "-o", str(tmp_path / name), str(path)], check=True, capture_output=True)
        return tmp_path / name

    return cc


# ---------------------------------------------------------------------------------------------- the files it makes


def test_the_release_files(release, built):
    root, folder = built
    assert sorted(p.name for p in folder.iterdir()) == sorted([ARCHIVE, SYMBOLS, "SHA256SUMS", "release-notes.md"])
    assert (folder / "SHA256SUMS").read_text() == "".join(f"{release.sha256(folder / n)}  {n}\n"
                                                          for n in (ARCHIVE, SYMBOLS))
    subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=folder, check=True, capture_output=True)
    assert not (root / release.SCRATCH).exists() and [p.name for p in (root / release.RELEASES).iterdir()] == [VERSION]


def test_the_archives_contents_are_the_sources_and_what_built_it(release, built, unpacked, env):
    root, _ = built
    for name, source in {"include/soliton.h": release.HEADER, **{n: n for n in release.LICENSES}}.items():
        assert (unpacked / name).read_bytes() == (root / source).read_bytes(), name
    facts = json.loads((unpacked / "release.json").read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, env=env, check=True, capture_output=True, text=True)
    assert facts.pop("xcode", "absent") != "absent"            # None with the Command Line Tools
    assert facts == {"version": VERSION, "commit": commit.stdout.strip(), "abi": release.header_abi(
        (root / release.HEADER).read_text()), "bundle_format": release.bundle_format(root), "min_macos": "15.0",
        "swift": "0.0 (a stand-in)", "library_sha256": release.sha256(unpacked / "lib/libsoliton.dylib")}


def test_the_library_is_stamped_cleaned_and_signed(release, unpacked):
    """The stand-in `swift` links version 1 and two search paths more, and leaves a local symbol: none is left."""
    library = unpacked / "lib/libsoliton.dylib"
    (own,) = [fields for name, fields in release.load_commands(library) if name == "LC_ID_DYLIB"]
    assert own["current version"] == own["compatibility version"] == VERSION
    assert release.search_paths(release.load_commands(library)) == ["@loader_path"]
    assert "local_helper" not in release.run("nm", library)
    release.run("codesign", "--verify", "--strict", library)


@pytest.mark.parametrize("version", ["1.0.0", "0.10.3", "65535.255.254"])
def test_the_stamp_is_what_the_linker_writes_for_the_version(release, compiled, version):
    linked = release.load_commands(compiled("-current_version", version, "-compatibility_version", version))
    library = compiled()
    assert release.load_commands(library) != linked
    release.stamp(library, version)
    own, want = ([f for name, f in c if name == "LC_ID_DYLIB"] for c in (release.load_commands(library), linked))
    assert own == want and own[0]["current version"] == own[0]["compatibility version"] == version


def test_a_file_that_is_no_library_is_not_stamped(release, tmp_path):
    (tmp_path / "text").write_text("not a Mach-O file, though long enough to have a header")
    with pytest.raises(release.ReleaseError, match="not a 64-bit dynamic library"):
        release.stamp(tmp_path / "text", VERSION)


def test_a_second_build_gives_the_same_files(built, build):
    root, folder = built
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    code, out = build(root)
    assert code == 0, out
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def constant(path, name):
    """The value a Python module of the repository gives a name, read and not imported."""
    for node in ast.parse((REPO / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Tuple):
                pairs = zip(target.elts, value.elts, strict=True)
            else:
                pairs = [(target, value)]
            for t, v in pairs:
                if getattr(t, "id", None) == name:
                    return ast.literal_eval(v)
    raise AssertionError(f"{path} gives {name} no value")


def test_the_numbers_are_the_ones_the_python_side_names(release):
    """The ABI, the bundle format and a bundle's minimum macOS are read from the sources as text: the values must be
    those the binding, the Python bundle reader and the bundle writer hold."""
    header = (REPO / release.HEADER).read_text(encoding="utf-8")
    assert release.header_abi(header) == constant("runtime/python/soliton_runtime/binding.py", "ABI_VERSION")
    assert release.bundle_format(REPO) == constant("runtime/python/soliton_runtime/bundle.py", "VERSION")
    assert release.bundle_macos(REPO) == constant("compiler/soliton/bundle/__init__.py", "MIN_OS")["macOS"]
    assert "qwen3_5" in release.model_families(REPO)
    assert f".macOS(.v{release.MIN_MACOS.split('.')[0]})" in (REPO / "runtime/Package.swift").read_text()


def test_a_number_that_is_not_where_it_was_is_an_error(release, tree):
    root = tree({"runtime/Sources/SolitonRuntime/Bundle.swift": "// moved\n"})
    with pytest.raises(release.ReleaseError, match="no bundle format version found there"):
        release.bundle_format(root)


def test_the_headers_functions_are_read_without_its_comments_and_types(release):
    text = ("/* soliton_old(x) */\n#define soliton_macro(x) x\ntypedef struct soliton_bundle soliton_bundle;\n"
            "uint32_t soliton_abi_version(void); // soliton_older(y)\nvoid soliton_close(soliton_bundle* b);\n")
    assert release.header_functions(text) == {"soliton_abi_version", "soliton_close"}
    assert len(functions(release)) >= 15


def test_the_notes_say_what_the_library_needs_and_how_to_check_it(release, built):
    text = (built[1] / "release-notes.md").read_text(encoding="utf-8")
    flat = " ".join(text.split())
    for part in ("pre-release", "no Neural Engine", "loads on macOS 15.0 or later",
                 f"need macOS {release.bundle_macos(REPO)} or later", "bundle format 1", "`qwen3_5`",
                 "a picture's pixels", "shasum -a 256 -c SHA256SUMS", f"gh attestation verify {ARCHIVE}",
                 "--source-ref refs/tags/v0.1.0"):
        assert part in flat, part
    assert f"C ABI {release.header_abi((REPO / release.HEADER).read_text())}" in flat


# ---------------------------------------------------------------------------------------------- what it refuses


@pytest.mark.parametrize("version", ["", "v0.1.0", "0.1", "0.1.0-rc1", "0.01.0", "0.1.0\n", "0.256.0", "65536.0.0"])
def test_a_version_that_is_not_three_numbers_is_refused(tool, tmp_path, version):
    code, out = tool("build_release.py", "--root", tmp_path, "--version", version)
    assert code == 2 and "is not a version" in out


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_uncommitted_changes_are_refused(working_copy, build, change):
    root = working_copy()
    path = root / ("runtime/library.c" if change == "modified" else "runtime/another.c")
    with open(path, "a") as f:
        f.write("int another(void) { return 1; }\n")
    code, out = build(root)
    assert code == 1 and "these are not as committed" in out and path.name in out
    assert not (root / "out").exists()


def test_an_archive_that_fails_a_check_is_not_kept(working_copy, build, env):
    """Nor does it replace the files of an earlier build."""
    root = working_copy()
    kept = root / "out" / "release" / VERSION / "of an earlier build"
    kept.parent.mkdir(parents=True)
    kept.write_text("")
    with open(root / "runtime" / "library.c", "a") as f:
        f.write("int undeclared(void) { return 1; }\n")
    subprocess.run(["git", "commit", "--quiet", "--all", "-m", "another"], cwd=root, check=True, env=env)
    code, out = build(root)
    assert code == 1 and "fails its checks, and is not kept" in out
    assert "the library exports undeclared, which soliton.h does not declare" in out
    assert [p.name for p in (root / "out" / "release").iterdir()] == [VERSION] and kept.exists()


def test_a_build_that_fails_is_reported(working_copy, build, env):
    root = working_copy()
    (root / "runtime" / "library.c").write_text("this is not C\n")
    subprocess.run(["git", "commit", "--quiet", "--all", "-m", "another"], cwd=root, check=True, env=env)
    code, out = build(root)
    assert code == 1 and "the Swift build failed" in out
    assert not (root / "out" / "release-build").exists() and not list((root / "out" / "release").iterdir())


def test_check_reads_the_files_of_a_folder_and_builds_nothing(build, built):
    root, folder = built
    code, out = build(root, "--check", folder)
    assert code == 0 and "passes every check" in out, out
    code, out = build(root, "--check", folder, version="0.2.0")
    assert code == 1 and "has no soliton-runtime-0.2.0-macos-arm64.tar.gz" in out


# ---------------------------------------------------------------------------------------------- a case for each check


def repack(release, folder, change):
    """The archive written again with `change(members)` applied, and SHA256SUMS to match."""
    with tarfile.open(folder / ARCHIVE) as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    change(members)
    release.write_archive(folder / ARCHIVE, members, 0)
    (folder / "SHA256SUMS").write_text("".join(f"{release.sha256(folder / n)}  {n}\n" for n in (ARCHIVE, SYMBOLS)))


def test_the_files_pass_as_made(release, files):
    assert release.check_files(files, VERSION) == []


@pytest.mark.parametrize("name", [ARCHIVE, SYMBOLS, "SHA256SUMS"])
def test_a_missing_file_fails(release, files, name):
    (files / name).unlink()
    assert release.check_files(files, VERSION) == [f"{files} has no {name}"]


def test_a_wrong_sum_fails(release, files):
    with open(files / SYMBOLS, "ab") as f:
        f.write(b"\0")
    assert release.check_files(files, VERSION) == [f"SHA256SUMS does not hold the SHA-256 of {ARCHIVE} and {SYMBOLS}"]


@pytest.mark.parametrize("change", [lambda m: m.update({"notes.txt": b""}), lambda m: m.pop("NOTICE")],
                         ids=["one-more", "one-fewer"])
def test_other_contents_fail(release, files, change):
    repack(release, files, change)
    (problem,) = release.check_files(files, VERSION)
    assert problem.startswith(f"{ARCHIVE} holds ") and "not LICENSE, NOTICE, THIRD_PARTY_NOTICES.md" in problem


def test_an_owners_name_and_a_link_fail(release, files):
    """As `tar` writes an archive: with the owner on the build machine."""
    with tarfile.open(files / ARCHIVE) as tar:
        names = tar.getnames()
    with tarfile.open(files / ARCHIVE, "w:gz") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            if name == "NOTICE":
                info.type, info.linkname = tarfile.SYMTYPE, "LICENSE"
            elif name == "LICENSE":
                info.uname = "someone"
            tar.addfile(info)
    problems = release.check_files(files, VERSION)
    assert "LICENSE carries its owner on the build machine" in problems and "NOTICE is not a regular file" in problems


def test_a_library_as_it_should_be_passes(release, compiled):
    library = compiled()
    assert release.check_library(library, VERSION) == [] and release.check_signature(library) == []
    assert release.check_exports(library, REPO / release.HEADER) == []


@pytest.mark.parametrize("flags, expected", [
    (("-arch", "x86_64"), "the library is for x86_64, arm64, not arm64 alone"),
    (("-mmacosx-version-min=14.0",), "the library's oldest system is 14.0 (platform 1), not macOS 15.0"),
    (("-install_name", "/opt/lib/libsoliton.dylib"),
     "the library's install name is /opt/lib/libsoliton.dylib, not @rpath/libsoliton.dylib"),
    (("-current_version", "0.2.0"), "the library's current version is 0.2.0, not 0.1.0"),
    (("-compatibility_version", "1"), "the library's compatibility version is 1.0.0, not 0.1.0"),
    (("-rpath", "/usr/lib/swift"), "the library searches @loader_path, /usr/lib/swift, not @loader_path alone"),
], ids=["architecture", "oldest-macos", "install-name", "current-version", "compatibility-version", "search-path"])
def test_a_library_built_otherwise_fails(release, compiled, flags, expected):
    assert expected in release.check_library(compiled(*flags), VERSION)


def test_a_library_that_links_another_fails(release, compiled):
    link = tuple("@rpath/libother.dylib" if a.startswith("@rpath/") else a for a in LINK)
    other = compiled(source="int other(void) { return 1; }\n", name="libother.dylib", link=link)
    library = compiled(other, extra="int other(void);\nint soliton_uses_other(void) { return other(); }\n")
    assert release.check_library(library, VERSION) == [
        "the library links @rpath/libother.dylib, which is not a system library"]


def test_a_path_of_the_build_machine_fails(release, unpacked, tmp_path):
    assert release.check_paths(unpacked, tmp_path) == []
    with open(unpacked / "lib/libsoliton.dylib", "ab") as f:
        f.write(b"\0/Users/someone/soliton/runtime/Sources/a.swift\0")
    (unpacked / "NOTICE").write_text("built in /srv/soliton\n")
    assert release.check_paths(unpacked, pathlib.Path("/srv/soliton")) == [
        "NOTICE holds paths of the build machine: /srv/soliton",
        "lib/libsoliton.dylib holds paths of the build machine: /Users/someone/soliton/runtime/Sources/a.swift"]


@pytest.mark.parametrize("change", ["unsigned", "changed"])
def test_a_signature_that_is_not_valid_fails(release, compiled, change):
    library = compiled(extra='const char* soliton_text(void) { return "as it was signed"; }\n')
    if change == "unsigned":
        release.run("codesign", "--remove-signature", library)
    else:
        library.write_bytes(library.read_bytes().replace(b"as it was signed", b"as it was edited"))
    (problem,) = release.check_signature(library)
    assert problem.startswith("the library's signature is not valid: ")


def test_exports_other_than_the_headers_fail(release, compiled):
    """One function more and one fewer; a Swift symbol is not a part of the interface."""
    missing = functions(release)[0]
    source = library_source(release).replace(f"int {missing}(", "int undeclared(")
    library = compiled(source=source, extra='int swift_one(void) __asm__("_$s4Test");\nint swift_one(void) '
                                            '{ return 1; }\n')
    assert release.check_exports(library, REPO / release.HEADER) == [
        f"the library does not export {missing}, which soliton.h declares",
        "the library exports undeclared, which soliton.h does not declare"]


def test_the_interface_check_is_run_on_the_library(release, compiled):
    library = compiled("-undefined", "dynamic_lookup", extra="int soliton_fixture_missing(void);\n"
                       "int soliton_calls_it(void) { return soliton_fixture_missing(); }\n")
    (problem,) = release.check_interfaces(library)
    assert "tools/check_interfaces.py --binaries fails" in problem and "_soliton_fixture_missing" in problem


@pytest.mark.parametrize("change, expected", [
    ({"version": "0.2.0"}, "release.json says version '0.2.0', and the archive's is '0.1.0'"),
    ({"abi": 99}, "release.json says abi 99, and the archive's is "),
    ({"min_macos": "14.0"}, "release.json says min_macos '14.0', and the archive's is '15.0'"),
    ({"library_sha256": "0" * 64}, "release.json says library_sha256 '000"),
    ({"commit": "main"}, "release.json names no commit"),
    ({"swift": None}, "release.json has no swift"),
], ids=["version", "abi", "macos", "library", "commit", "swift"])
def test_facts_that_are_not_the_archives_fail(release, unpacked, change, expected):
    assert release.check_facts(unpacked, VERSION) == []
    path = unpacked / "release.json"
    facts = json.loads(path.read_text()) | change
    path.write_text(json.dumps({k: v for k, v in facts.items() if v is not None or k == "xcode"}))
    (problem,) = release.check_facts(unpacked, VERSION)
    assert problem.startswith(expected)


def test_facts_that_are_not_json_fail(release, unpacked):
    (unpacked / "release.json").write_text("{")
    (problem,) = release.check_facts(unpacked, VERSION)
    assert problem.startswith("release.json is not JSON")


def test_symbols_of_another_build_fail(release, built, unpacked, compiled, tmp_path):
    with tarfile.open(built[1] / SYMBOLS) as tar:
        tar.extractall(tmp_path / "symbols", filter="data")
    assert release.check_symbols(unpacked / "lib/libsoliton.dylib", tmp_path / "symbols") == []
    another = compiled(extra="int soliton_another(void) { return 1; }\n")
    assert release.check_symbols(another, tmp_path / "symbols") == [
        "the debug symbols are another build's: their build ID differs"]
    assert release.check_symbols(another, tmp_path) == ["the debug symbols hold no libsoliton.dylib.dSYM"]


def test_a_library_no_tool_can_read_is_a_problem_and_not_a_crash(release, files):
    repack(release, files, lambda members: members.update({"lib/libsoliton.dylib": b"not a library"}))
    problems = release.check(files, VERSION, REPO)
    assert any("lipo" in p for p in problems) and any("signature" in p for p in problems)
    assert any("library_sha256" in p for p in problems)
