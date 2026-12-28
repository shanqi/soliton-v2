#!/usr/bin/env python3
"""Build the runtime library's release files and check them (standard library only).

It writes out/release/<version>/:
- soliton-runtime-<version>-macos-arm64.tar.gz: lib/libsoliton.dylib, include/soliton.h, LICENSE, NOTICE,
  THIRD_PARTY_NOTICES.md and release.json (the version, the commit, the C ABI, the bundle format, the oldest macOS,
  the Swift and Xcode that built it, and the library's SHA-256);
- soliton-runtime-<version>-macos-arm64-symbols.tar.gz: the library's debug symbols, to read a crash report with.
  They name the source files by their paths on the machine that built them;
- SHA256SUMS of the two archives, for `shasum -a 256 -c SHA256SUMS`;
- release-notes.md: the notes of the GitHub release, their numbers read from the sources.

The library is built from an empty build folder, always the same one, and linked with ld's `-reproducible`, so a
second build of a commit in the same working copy, with the same tools, gives the same files to the byte. In another
folder the code is the same and the build ID (LC_UUID) differs. A build with uncommitted changes in what goes into the
archive is refused: release.json names a commit.

The files appear in out/release/ only when the finished archive passes every check, which `--check` runs again on a
folder that holds them:
- the archive holds the files above and nothing else, with no owner's name, and SHA256SUMS is right;
- the library is arm64 alone, for macOS 15.0 or later, and carries the version given;
- it links system libraries only, and @loader_path is the only path it searches;
- no file in the archive holds a path of the build machine;
- its signature is valid (ad hoc: whoever ships the library inside an app signs it with an identity of their own);
- the C functions it exports are exactly those soliton.h declares. The Swift symbols it exports as well are not a part
  of the interface;
- tools/check_interfaces.py --binaries passes on it;
- release.json says what the archive holds, and the debug symbols are this library's.

usage:
  python3 tools/build_release.py --version 0.1.0
  python3 tools/build_release.py --version 0.1.0 --check DIR
"""
import argparse
import gzip
import hashlib
import io
import json
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile

REPOSITORY = "shanqi/soliton-v2"
MIN_MACOS = "15.0"                       # the platform runtime/Package.swift names
HEADER = "runtime/Sources/CSoliton/include/soliton.h"
LICENSES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
LIBRARY, INCLUDE, FACTS = "lib/libsoliton.dylib", "include/soliton.h", "release.json"
CONTENTS = {LIBRARY, INCLUDE, FACTS, *LICENSES}
INSTALL_NAME = "@rpath/libsoliton.dylib"
DSYM = "libsoliton.dylib.dSYM"
SUMS, NOTES = "SHA256SUMS", "release-notes.md"
RELEASES, SCRATCH = "out/release", "out/release-build"
SOURCES = ("runtime", *LICENSES, "tools/build_release.py")   # what makes the archive: its changes must be committed
VERSION = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
SYSTEM = ("/usr/lib/", "/System/Library/")
MACHINE_PATH = re.compile(rb"/(?:Users|home|private|tmp|var|Volumes|opt|Applications|Library/Developer)/"
                          rb"[\x21-\x7e]*")
FIELD = re.compile(r"\s*(name|path|minos|platform|uuid|current version|compatibility version)\s+(.*?)"
                   r"(?: \(offset \d+\))?")


class ReleaseError(RuntimeError):
    """A release that cannot be built, or files that cannot be read."""


def run(*argv, cwd=None):
    """A command's output; its error output is the message when it fails."""
    argv = [str(a) for a in argv]
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    except OSError as exc:
        raise ReleaseError(f"{argv[0]}: {exc}") from exc
    if proc.returncode != 0:
        raise ReleaseError(f"{' '.join(argv)}: {(proc.stderr or proc.stdout).strip() or proc.returncode}")
    return proc.stdout


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def names(version):
    """(the archive's name, the debug symbols')."""
    stem = f"soliton-runtime-{version}-macos-arm64"
    return f"{stem}.tar.gz", f"{stem}-symbols.tar.gz"


# ---------------------------------------------------------------------------------------------- what the sources say


def found(root, path, pattern, what):
    match = re.search(pattern, (root / path).read_text(encoding="utf-8"), re.M)
    if match is None:
        raise ReleaseError(f"{path}: no {what} found there")
    return match.group(1)


def header_abi(text):
    match = re.search(r"^#define SOLITON_ABI_VERSION (\d+)u$", text, re.M)
    return int(match.group(1)) if match else None


def header_functions(text):
    """The functions a C header declares, by name."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    text = re.sub(r"^[ \t]*#.*$", "", text, flags=re.M)
    return set(re.findall(r"\b(soliton_\w+)\s*\(", text))


def bundle_format(root):
    return int(found(root, "runtime/Sources/SolitonRuntime/Bundle.swift", r"^    public static let version = (\d+)$",
                     "bundle format version"))


def bundle_macos(root):
    """The oldest macOS of the bundles this commit's compiler writes."""
    return found(root, "compiler/soliton/bundle/__init__.py", r'^MIN_OS = \{"macOS": "([\d.]+)"\}',
                 "minimum macOS of a bundle")


def model_families(root):
    return sorted(p.parent.name for p in (root / "compiler/soliton/models").glob("*/__init__.py"))


def committed(root):
    """(the commit, its time) of the working copy, whose sources of the archive have no uncommitted change."""
    changed = run("git", "status", "--porcelain", "--untracked-files=all", "--", *SOURCES, cwd=root).splitlines()
    if changed:
        raise ReleaseError("release.json names a commit, and these are not as committed:\n  " + "\n  ".join(changed))
    commit, time = run("git", "show", "--no-patch", "--format=%H %ct", "HEAD", cwd=root).split()
    return commit, int(time)


def toolchain():
    """(Swift's version, Xcode's or None with the Command Line Tools)."""
    match = re.search(r"Swift version (.+)", run("swift", "--version"))
    if match is None:
        raise ReleaseError("swift --version does not name its version")
    try:
        lines = run("xcodebuild", "-version").splitlines()
    except ReleaseError:
        return match.group(1), None
    return match.group(1), f"{lines[0].removeprefix('Xcode ')} ({lines[1].removeprefix('Build version ')})"


# ---------------------------------------------------------------------------------------------- build


def build(root):
    """The folder of the finished build: the library as linked, and its debug symbols."""
    scratch = root / SCRATCH
    if scratch.exists():
        shutil.rmtree(scratch)
    command = ["swift", "build", "--package-path", root / "runtime", "--scratch-path", scratch, "-c", "release",
               "--product", "soliton", "-Xlinker", "-reproducible"]
    if subprocess.run([str(a) for a in command], stdout=sys.stderr).returncode != 0:
        raise ReleaseError("the Swift build failed")
    return pathlib.Path(run(*command, "--show-bin-path").strip())


def stamp(library, version):
    """The version, as the library's current and compatibility versions: two fields of its LC_ID_DYLIB load command,
    as <mach-o/loader.h> lays them out. The linker's flags for them do not hold in every Swift: the build system of
    Xcode 27's SwiftPM puts a version of its own, 1, after the flags it is given, and the last one counts."""
    data = bytearray(library.read_bytes())
    magic, _, _, _, count = struct.unpack_from("<5I", data)
    major, minor, patch = (int(n) for n in version.split("."))
    packed, offset = major << 16 | minor << 8 | patch, 32                  # past mach_header_64
    for _ in range(count if magic == 0xFEEDFACF else 0):
        command, size = struct.unpack_from("<2I", data, offset)
        if command == 0xD:                                                 # LC_ID_DYLIB
            struct.pack_into("<2I", data, offset + 16, packed, packed)
            library.write_bytes(data)
            return
        offset += size
    raise ReleaseError(f"{library} is not a 64-bit dynamic library")


def finish(library, version):
    """The version stamped, @loader_path left as the only search path, the local symbols stripped, and an ad hoc
    signature on the result."""
    stamp(library, version)
    for path in search_paths(load_commands(library)):
        if path != "@loader_path":
            run("install_name_tool", "-delete_rpath", path, library)
    run("strip", "-x", library)
    run("codesign", "--force", "--sign", "-", "--identifier", "libsoliton", library)


def write_archive(path, files, time):
    """A .tar.gz that depends on the files, their names and `time` alone. `files`: name -> a path, or bytes."""
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed, \
            tarfile.open(fileobj=packed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, source in sorted(files.items()):
            data = source if isinstance(source, bytes) else source.read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), time, 0o755 if name == LIBRARY else 0o644
            tar.addfile(info, io.BytesIO(data))


def notes(version, facts, macos, families):
    """The release's notes: what it holds and needs, and how to check a download."""
    archive, symbols = names(version)
    listed = ", ".join(f"`{f}`" for f in families)
    return f"""The Soliton runtime library {version} for Apple silicon: `libsoliton.dylib`, its C header and the
licenses. It holds no compiler, no harness and no converted model.

**This is a pre-release.** It was built and tested on a virtual machine that has no Neural Engine, and has not yet
been run on a Mac that has one.

- The library loads on macOS {facts["min_macos"]} or later. The bundles written by this version's compiler need
  macOS {macos} or later.
- C ABI {facts["abi"]}, bundle format {facts["bundle_format"]}.
- Model families the compiler converts: {listed}. The interface takes and returns token ids, and takes a picture's
  pixels for a bundle with a picture encoder; the tokenizer and the reading of picture files stay with the caller.
- The library's signature is ad hoc. Sign it with your own identity when you ship it inside an app.

To check a download, in the folder that holds the files:

```sh
shasum -a 256 -c SHA256SUMS
gh attestation verify {archive} --repo {REPOSITORY} \\
  --signer-workflow {REPOSITORY}/.github/workflows/release.yml --source-ref refs/tags/v{version}
```

`{symbols}` holds the debug symbols, to read a crash report with.
"""


def release(root, version):
    """Build, check, and only then put the files in out/release/<version>/; returns that folder."""
    commit, time = committed(root)
    header = root / HEADER
    facts = {"version": version, "commit": commit, "abi": header_abi(header.read_text(encoding="utf-8")),
             "bundle_format": bundle_format(root), "min_macos": MIN_MACOS}
    facts["swift"], facts["xcode"] = toolchain()
    text = notes(version, facts, bundle_macos(root), model_families(root))
    (root / RELEASES).mkdir(parents=True, exist_ok=True)
    try:
        products = build(root)
        with tempfile.TemporaryDirectory(dir=root / RELEASES, prefix="unchecked-") as made:
            made = pathlib.Path(made) / version
            made.mkdir()
            library, dsym = products / "libsoliton.dylib", products / DSYM
            finish(library, version)
            facts["library_sha256"] = sha256(library)
            archive, symbols = names(version)
            write_archive(made / archive, {LIBRARY: library, INCLUDE: header, **{f: root / f for f in LICENSES},
                                           FACTS: (json.dumps(facts, indent=2) + "\n").encode()}, time)
            write_archive(made / symbols, {f"{DSYM}/{p.relative_to(dsym).as_posix()}": p
                                           for p in dsym.rglob("*") if p.is_file()}, time)
            (made / SUMS).write_text("".join(f"{sha256(made / n)}  {n}\n" for n in (archive, symbols)))
            (made / NOTES).write_text(text, encoding="utf-8")
            problems = check(made, version, root)
            if problems:
                raise ReleaseError("the archive fails its checks, and is not kept:\n  " + "\n  ".join(problems))
            final = root / RELEASES / version
            if final.exists():
                shutil.rmtree(final)
            made.rename(final)
    finally:
        shutil.rmtree(root / SCRATCH, ignore_errors=True)
    return final


# ---------------------------------------------------------------------------------------------- checks


def load_commands(library):
    """[(load command, {field: value})] of a Mach-O file."""
    out = []
    for line in run("otool", "-l", library).splitlines():
        words, field = line.split(), FIELD.fullmatch(line)
        if len(words) == 2 and words[0] == "cmd":
            out.append((words[1], {}))
        elif field and out:
            out[-1][1][field.group(1)] = field.group(2)
    return out


def search_paths(commands):
    return [fields["path"] for name, fields in commands if name == "LC_RPATH"]


def check_files(folder, version):
    """SHA256SUMS against the two archives, and the archive's members."""
    archive, symbols = names(version)
    missing = [n for n in (archive, symbols, SUMS) if not (folder / n).is_file()]
    if missing:
        return [f"{folder} has no {' and no '.join(missing)}"]
    problems = []
    want = "".join(f"{sha256(folder / n)}  {n}\n" for n in (archive, symbols))
    if (folder / SUMS).read_text(encoding="utf-8") != want:
        problems.append(f"{SUMS} does not hold the SHA-256 of {archive} and {symbols}")
    with tarfile.open(folder / archive) as tar:
        members = tar.getmembers()
    held = sorted(m.name for m in members)
    if held != sorted(CONTENTS):
        problems.append(f"{archive} holds {', '.join(held)}, not {', '.join(sorted(CONTENTS))}")
    problems += [f"{m.name} is not a regular file" for m in members if not m.isreg()]
    problems += [f"{m.name} carries its owner on the build machine" for m in members
                 if m.uid or m.gid or m.uname or m.gname]
    return problems


def check_library(library, version):
    """The architecture, the oldest macOS, the version, what it links and where it looks for it."""
    problems = []
    archs = run("lipo", "-archs", library).split()
    if archs != ["arm64"]:
        problems.append(f"the library is for {', '.join(archs)}, not arm64 alone")
    commands = load_commands(library)
    builds = [f for name, f in commands if name == "LC_BUILD_VERSION"]
    if [(f.get("platform"), f.get("minos")) for f in builds] not in ([("1", MIN_MACOS)], [("MACOS", MIN_MACOS)]):
        problems.append("the library's oldest system is "
                        + (", ".join(f"{f.get('minos')} (platform {f.get('platform')})" for f in builds) or "not named")
                        + f", not macOS {MIN_MACOS}")
    own = [f for name, f in commands if name == "LC_ID_DYLIB"]
    if [f["name"] for f in own] != [INSTALL_NAME]:
        problems.append(f"the library's install name is {', '.join(f['name'] for f in own) or 'missing'}, "
                        f"not {INSTALL_NAME}")
    for field in ("current version", "compatibility version"):
        if [f[field] for f in own] != [version]:
            problems.append(f"the library's {field} is {', '.join(f[field] for f in own) or 'missing'}, not {version}")
    linked = [f["name"] for name, f in commands if name.endswith("_DYLIB") and name != "LC_ID_DYLIB"]
    problems += [f"the library links {name}, which is not a system library" for name in linked
                 if not name.startswith(SYSTEM)]
    searched = search_paths(commands)
    if searched != ["@loader_path"]:
        problems.append(f"the library searches {', '.join(searched) or 'no path'}, not @loader_path alone")
    return problems


def check_paths(folder, root):
    """No file under `folder` holds a path of the machine that built it."""
    problems = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        data = path.read_bytes()
        held = {m.group().decode() for m in MACHINE_PATH.finditer(data)}
        if str(root).encode() in data:
            held.add(str(root))
        if held:
            problems.append(f"{path.relative_to(folder)} holds paths of the build machine: "
                            + ", ".join(sorted(held)[:3]) + (f" and {len(held) - 3} more" if len(held) > 3 else ""))
    return problems


def check_signature(library):
    try:
        run("codesign", "--verify", "--strict", library)
    except ReleaseError as exc:
        return [f"the library's signature is not valid: {str(exc).splitlines()[0]}"]
    return []


def check_exports(library, header):
    """The exported symbols that are not Swift's own (`_$s…`) are the header's functions, no more and no fewer."""
    exported = {s.removeprefix("_") for s in run("nm", "-gUj", library).split() if not s.startswith("_$s")}
    declared = header_functions(header.read_text(encoding="utf-8"))
    problems = [f"the library does not export {n}, which soliton.h declares" for n in sorted(declared - exported)]
    problems += [f"the library exports {n}, which soliton.h does not declare" for n in sorted(exported - declared)]
    return problems if declared else ["soliton.h declares no function"]


def check_interfaces(library):
    tool = pathlib.Path(__file__).resolve().with_name("check_interfaces.py")
    proc = subprocess.run([sys.executable, str(tool), "--binaries", str(library)], capture_output=True, text=True)
    if proc.returncode == 0:
        return []
    return ["tools/check_interfaces.py --binaries fails: " + (proc.stdout + proc.stderr).strip()]


def check_facts(folder, version):
    """release.json against the archive it is in."""
    try:
        facts = json.loads((folder / FACTS).read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{FACTS} is not JSON: {exc}"]
    header = (folder / INCLUDE).read_text(encoding="utf-8")
    want = {"version": version, "abi": header_abi(header), "min_macos": MIN_MACOS,
            "library_sha256": sha256(folder / LIBRARY)}
    problems = [f"{FACTS} says {key} {facts.get(key)!r}, and the archive's is {value!r}" for key, value in want.items()
                if facts.get(key) != value]
    if not re.fullmatch(r"[0-9a-f]{40}", str(facts.get("commit"))):
        problems.append(f"{FACTS} names no commit")
    problems += [f"{FACTS} has no {key}" for key in ("bundle_format", "swift", "xcode") if key not in facts]
    return problems


def check_symbols(library, symbols):
    """The debug symbols carry the library's build ID, by which a crash report is matched to them."""
    dwarf = symbols / DSYM / "Contents/Resources/DWARF/libsoliton.dylib"
    if not dwarf.is_file():
        return [f"the debug symbols hold no {DSYM}"]
    ids = [[f["uuid"] for name, f in load_commands(path) if name == "LC_UUID"] for path in (library, dwarf)]
    return [] if ids[0] and ids[0] == ids[1] else ["the debug symbols are another build's: their build ID differs"]


def check(folder, version, root):
    """Everything wrong with the release files in `folder`, as messages; none when they pass."""
    problems = check_files(folder, version)
    if problems:
        return problems
    archive, symbols = names(version)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        for name, into in ((archive, "archive"), (symbols, "symbols")):
            with tarfile.open(folder / name) as tar:
                tar.extractall(scratch / into, filter="data")
        held, library = scratch / "archive", scratch / "archive" / LIBRARY
        for part in (lambda: check_library(library, version), lambda: check_paths(held, root),
                     lambda: check_signature(library), lambda: check_exports(library, held / INCLUDE),
                     lambda: check_interfaces(library), lambda: check_facts(held, version),
                     lambda: check_symbols(library, scratch / "symbols")):
            try:
                problems += part()
            except ReleaseError as exc:
                problems.append(str(exc))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    ap.add_argument("--version", required=True, help="the release's version: three numbers, as 0.1.0")
    ap.add_argument("--check", metavar="DIR", type=pathlib.Path, help="check the release files in DIR; build nothing")
    args = ap.parse_args()
    root, match = args.root.resolve(), VERSION.fullmatch(args.version)
    # The linker keeps a version in 32 bits: 16 for the first number, 8 for each of the others.
    if match is None or any(int(n) > most for n, most in zip(match.groups(), (65535, 255, 255), strict=True)):
        print(f"build_release: {args.version!r} is not a version: three numbers, as 0.1.0, the first at most 65535 "
              "and the others at most 255", file=sys.stderr)
        return 2
    try:
        if args.check:
            problems, folder = check(args.check, args.version, root), args.check
        else:
            problems, folder = [], release(root, args.version)
    except (ReleaseError, OSError, tarfile.TarError) as exc:
        problems = [str(exc)]
    for problem in problems:
        print(f"build_release: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"build_release: {folder} passes every check")
    print((folder / SUMS).read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
