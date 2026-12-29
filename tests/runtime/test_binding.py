"""The Swift runtime (step 1.9) through its C ABI and the ctypes binding, on the prototype's tiny bundles on Core ML's
CPU: its greedy tokens and every logit are the prototype runtime's, bit for bit (Core ML's CPU is deterministic), by
the chunked prefill and by decode steps alone; it loads each entry point's functions as the prototype does; a reset
or a second session repeats a run; and the C ABI refuses what it refuses with the status its header names. Nothing
runs on the Neural Engine here. The library is the newest build (`make build`) or $SOLITON_RUNTIME_LIB."""
import ctypes
import os
import re

import numpy as np
import pytest
from swift_fixtures import drawn
from test_prototype import (  # noqa: F401 - fixtures
    PICTURE_SIZES,
    PROMPT,
    borrowing,
    drafted,
    gemma4,
    joined,
    picture_prompt,
    pictured,
    pictured_joined,
    speculating,
    speculating_in_fours,
    speculating_two_part,
    tiny,
    two_segments,
    verifying,
)

from soliton_runtime import binding, prototype
from soliton_runtime.pictures import PictureEncoder


@pytest.fixture(scope="module")
def lib():
    try:
        return binding.library()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"no runtime library here: {exc}")


def test_the_binding_declares_every_function_of_the_header(lib):
    """Each function soliton.h declares has its argument types declared here: a call the binding does not know would
    be made with ctypes' guesses."""
    header = (binding.RUNTIME / "Sources" / "CSoliton" / "include" / "soliton.h").read_text()
    declared = sorted(set(re.findall(r"^[a-z_0-9* ]+?\b(soliton_[a-z_]+)\(", header, re.MULTILINE)))
    assert {"soliton_abi_version", "soliton_speculate", "soliton_stop_tokens"} <= set(declared)
    assert [name for name in declared if getattr(lib, name).argtypes is None] == []


class StepsOfTwo:
    """The calls of a session's `generate`, in place of the library: each speculative step emits the next two tokens
    of 1, 2, 3, ..."""

    def __init__(self):
        self.calls, self.next = [], 1

    def soliton_prefill(self, handle, tokens, n):
        self.calls.append(("prefill", n))
        return 0

    def soliton_stop_tokens(self, handle, tokens, n):
        self.calls.append(("stop_tokens", [tokens[i] for i in range(n)]))
        return 0

    def soliton_speculate(self, handle, token, drafts, n_drafts, out, max_tokens, out_n):
        n = min(2, max_tokens)
        for i in range(n):
            out[i] = self.next + i
        self.next += n
        out_n._obj.value = n
        self.calls.append(("speculate", token))
        return 0


def test_generate_gives_a_speculative_session_its_stop_tokens():
    """A speculative session's `generate` hands `stop` to the runtime before its prefill, so that the step that emits
    one of them ends at it; none clears the tokens of an earlier call."""
    calls = StepsOfTwo()
    session = binding.Session(calls, None, "speculative")
    assert session.generate([9, 8], 8, stop={4, 30}, keep_logits=False) == ([1, 2, 3, 4], [])
    assert calls.calls == [("stop_tokens", [4, 30]), ("prefill", 1), ("speculate", 8), ("speculate", 2)]
    calls.calls = []
    assert session.generate([9, 8], 3, keep_logits=False) == ([5, 6, 7], [])
    assert calls.calls[0] == ("stop_tokens", [])


def prototype_run(path, prompt, n, prefill=True):
    session = prototype.Session(prototype.Runtime(path, "cpu_only"))
    if not prefill:
        session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
    return session.generate(prompt, n)


def swift_run(session, prompt, n, prefill=True):
    if prefill:
        return session.generate(prompt, n)
    for token in prompt[:-1]:
        session.decode(token)
    return session.generate(prompt[-1:], n)


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("prefill", [True, False])
def test_the_swift_runtime_gives_the_prototypes_tokens_and_logits(lib, tiny, prefill):  # noqa: F811
    """79 tokens prefilled in chunks of 64 and 15 (or decoded one by one), then 6 decode steps: the same greedy tokens
    and the same logits, bit for bit."""
    path, _, _ = tiny
    want_tokens, want_logits = prototype_run(path, PROMPT, 6, prefill)
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        tokens, logits = swift_run(session, PROMPT, 6, prefill)
        stats = session.stats()
    assert tokens == want_tokens and same(logits, want_logits)
    assert stats["position"] == len(PROMPT) + 5 and stats["decode_steps"] == (6 if prefill else len(PROMPT) + 5)
    assert stats["prefill_tokens"] == (len(PROMPT) - 1 if prefill else 0)


def test_a_bundle_with_verify_programs_runs_as_before(lib, verifying):  # noqa: F811
    """ABI 1 on a bundle that also holds verify, its `states` variant and the head at eight rows (ADR-042), which no
    ABI 1 call runs: the prototype's tokens and logits, bit for bit, through the chunked prefill and decode."""
    path, _ = verifying
    want_tokens, want_logits = prototype_run(path, PROMPT, 6)
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        tokens, logits = session.generate(PROMPT, 6)
    assert tokens == want_tokens and same(logits, want_logits)


def test_a_bundle_with_a_drafter_runs_as_before(lib, drafted):  # noqa: F811
    """ABI 1 on a bundle that also holds the MTP drafter's component (ADR-045), which no ABI 1 pipeline runs: the
    reader accepts its programs, and the prototype's tokens and logits come back, bit for bit."""
    path, _ = drafted
    want_tokens, want_logits = prototype_run(path, PROMPT, 6)
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        tokens, logits = session.generate(PROMPT, 6)
    assert tokens == want_tokens and same(logits, want_logits)


@pytest.mark.parametrize("kv_buffers", ["surface", "host"])
def test_kv_caches_on_iosurfaces_or_host_memory_give_the_prototypes_logits(lib, tiny, kv_buffers):  # noqa: F811
    """The KV caches on IOSurface-backed buffers (the default) or on page-aligned host memory: the prototype's tokens
    and logits, bit for bit, through the chunked prefill and decode."""
    path, _, _ = tiny
    want_tokens, want_logits = prototype_run(path, PROMPT, 6)
    with binding.open(path, units="cpu_only", kv_buffers=kv_buffers) as bundle, bundle.session() as session:
        tokens, logits = session.generate(PROMPT, 6)
        handovers = session.stats()["kv_handovers"]
    assert tokens == want_tokens and same(logits, want_logits)
    # each of segment 0's 8 calls (2 prefill chunks, 6 decode steps) hands both of its caches to Core ML, or none
    assert handovers == (2 * 8 if kv_buffers == "surface" else 0), handovers
    with pytest.raises(KeyError):
        binding.open(path, units="cpu_only", kv_buffers="gpu")


def test_a_staged_prefill_through_two_segments_gives_the_prototypes_logits(lib, two_segments):  # noqa: F811
    """A 150-token prefill (chunks of 64, 64 and 22) through two segments, stage by stage, then 4 decode steps: the
    prototype's tokens and logits; each prefill function loaded once, then the decode set (two segments, four head
    shards)."""
    ids = [int(t) for t in np.random.default_rng(1).integers(2, 1024, 151)]
    want_tokens, want_logits = prototype_run(two_segments, ids, 4)
    with binding.open(two_segments, units="cpu_only") as bundle, bundle.session() as session:
        tokens, logits = session.generate(ids, 4)
        stats = session.stats()
    assert tokens == want_tokens and same(logits, want_logits)
    assert stats["loads"] == 2 + 6 and stats["predictions"] == 3 * 2 + 4 * 6


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("family", ["gemma4", "joined"])
def test_shared_and_windowed_kv_give_the_prototypes_logits(lib, request, family, prefill):
    """The gemma4 bundle (two tables of token rows, KV caches of two shapes, windows of them, blocks that share the
    caches of a segment before theirs): the prototype's tokens and logits, bit for bit, then again after a reset; a
    prompt's chunks go through a segment before the next, so each prefill function loads once, and those of the two
    segments that own no cache, whose hidden rows no step reads, not at all. The same where a call's windows and new
    rows are joined."""
    path = request.getfixturevalue(family)[0]
    want_tokens, want_logits = prototype_run(path, PROMPT, 6, prefill)
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        for _ in range(2):
            tokens, logits = swift_run(session, PROMPT, 6, prefill)
            assert tokens == want_tokens and same(logits, want_logits)
            loads = session.stats()["loads"]
            session.reset()
    assert loads == 2 + 8 if prefill else loads == 0


@pytest.mark.parametrize("size", PICTURE_SIZES, ids=str)
def test_a_pictures_rows_and_answer_are_the_prototypes(lib, pictured, size):  # noqa: F811
    """The C ABI's encoder gives the prototype's rows for a picture, its rows with gaps or without, and a prompt that
    holds them the prototype's logits; it says beforehand how many rows there will be, and refuses less room."""
    path, picture = pictured[0], drawn(*size)
    want = PictureEncoder(path, units="cpu_only").encode(picture)
    prompt = picture_prompt(len(want))
    session = prototype.Session(prototype.Runtime(path, units="cpu_only"))
    session.prefill(prompt[:-1], rows=want)
    logits = np.asarray(session.decode(prompt[-1])[0], np.float32).reshape(-1)
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as swift:
        assert bundle.picture_rows(*size) == want.shape
        np.testing.assert_array_equal(bundle.encode_picture(picture), want)
        swift.prefill(prompt[:-1], rows=bundle.encode_picture(picture))
        np.testing.assert_array_equal(swift.decode(prompt[-1])[0], logits)
        out, n = np.empty(want.shape, np.float32), ctypes.c_size_t()
        gaps = np.pad(picture, ((0, 0), (0, 9), (0, 0)), constant_values=99)
        for room, status in ((len(want), 0), (len(want) - 1, 1)):
            assert status == lib.soliton_encode_picture(
                bundle.handle, gaps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), size[1], size[0], gaps.strides[0],
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), room, ctypes.byref(n))
            assert n.value == (0 if status else len(want))
        np.testing.assert_array_equal(out, want)
        assert b"room for" in lib.soliton_last_error()
        with pytest.raises(binding.SolitonError, match="SOLITON_E_INVALID"):
            bundle.picture_rows(0, 5)


def near(got, want):
    """Whether logits are as near as the prefill program's row of a token is to the decode program's: the tiny models'
    fp16 rounds the two up to 8% of the largest logit apart."""
    return float(np.abs(got - want).max()) < 0.12 * float(np.abs(want).max())


@pytest.mark.parametrize("resident", ["all", "verify"])
@pytest.mark.parametrize("family", ["tiny", "gemma4", "two_segments"])
def test_a_prompt_in_one_call_gives_what_its_calls_do(lib, request, family, resident):
    """`prompt` against `prefill` of all but the last token and `decode` of that one, for prompts that fill chunks and
    end inside them, and for a second one that goes on from the first: the same position, a token that is its logits'
    largest, and logits as near as the two programs' rows of one token are, there and in the steps after it. With every
    function held, a last token that shares a chunk takes fewer calls; without, the calls are the same ones and give
    the same bits."""
    path = request.getfixturevalue(family)
    path = path if family == "two_segments" else path[0]
    ids = [int(t) for t in np.random.default_rng(6).integers(2, 1024, 240)]
    with binding.open(path, units="cpu_only", resident=resident) as bundle, bundle.session() as plain, \
            bundle.session() as session:
        for n, m in ((79, 5), (65, 1), (64, 40), (1, 2), (2, 66)):
            for s in (plain, session):
                s.reset()
            for part in (ids[:n], ids[n:n + m]):
                before = [s.stats()["predictions"] for s in (plain, session)]
                plain.prefill(part[:-1])
                want, _ = plain.decode(part[-1])
                token = session.prompt(part)
                got, calls = session.logits(), [s.stats()["predictions"] - b
                                                for s, b in zip((plain, session), before, strict=True)]
                assert token == session.sample() == int(np.argmax(got)) and session.position == plain.position
                shorter = resident == "all" and (len(part) - 1) % 64 != 0
                assert calls[1] < calls[0] if shorter else calls[1] == calls[0], (n, m, calls)
                assert near(got, want) if shorter else resident == "all" or np.array_equal(got, want), (n, m)
            for token in ids[-3:]:
                assert near(session.decode(token)[0], plain.decode(token)[0]), (n, m)
        with pytest.raises(binding.SolitonError, match="SOLITON_E_INVALID"):
            session.prompt([])
        with pytest.raises(ValueError, match="rows of shape"):
            session.prompt([3], rows=np.zeros(4, np.float32))


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_pictures_prompt_in_one_call_gives_what_its_calls_do(lib, pictured, resident):  # noqa: F811
    """`prompt` of a picture's rows and the text around them against `prefill` and `decode`; one that ends in a
    placeholder, or gives other rows than its placeholders take, is refused with the session as it was."""
    path, picture = pictured[0], drawn(*PICTURE_SIZES[0])
    with binding.open(path, units="cpu_only", resident=resident) as bundle, bundle.session() as plain, \
            bundle.session() as session:
        for s in (plain, session):
            s.prepare()
        rows = bundle.encode_picture(picture)
        ids = picture_prompt(len(rows))
        plain.prefill(ids[:-1], rows=rows)
        want, token = plain.decode(ids[-1])
        last = next(i for i in reversed(range(len(ids))) if ids[i] == max(ids, key=ids.count))
        for bad, given in ((ids[:last + 1], rows), (ids, rows[1:]), (ids, rows[:, 1:])):
            with pytest.raises(binding.SolitonError, match="SOLITON_E_INVALID"):
                session.prompt(bad, rows=given)
            assert session.position == 0
        assert session.prompt(ids, rows=rows) == token and near(session.logits(), want)


@pytest.mark.parametrize("family", ["two_segments", "gemma4"])
def test_a_runtime_that_holds_all_it_loads_loads_each_function_once(lib, request, family):
    """`resident="all"`, on a bundle whose functions share conv and recurrent states and on one of KV caches alone: the
    prototype's tokens and logits, bit for bit, for a prompt, for the same after a reset and in a second session; only
    the first loads anything."""
    path = request.getfixturevalue(family)
    path = path if family == "two_segments" else path[0]
    want_tokens, want_logits = prototype_run(path, PROMPT, 6)
    with binding.open(path, units="cpu_only", resident="all") as bundle, bundle.session() as session, \
            bundle.session() as other:
        loads = []
        for s in (session, session, other):
            s.reset()
            tokens, logits = swift_run(s, PROMPT, 6)
            assert tokens == want_tokens and same(logits, want_logits)
            loads.append(session.stats()["loads"] + other.stats()["loads"])
    assert loads[0] > 0 and loads[1:] == [0, 0], loads


@pytest.mark.parametrize("loading, window, threads", [("on_call", 0, 0), ("ahead", 0, 0), ("ahead", 1, 4),
                                                       ("ahead", 3, 1)])
def test_functions_loaded_ahead_give_the_prototypes_logits(lib, two_segments, loading, window, threads):  # noqa: F811
    """The functions loaded as a run calls them (ADR-038) or ahead of its calls on background threads (ADR-041), one
    to three on-demand functions held at once and one to four loads at once: the prototype's tokens and logits, each
    function loaded once per prompt; a run made on call waits for all of its loads."""
    ids = [int(t) for t in np.random.default_rng(2).integers(2, 1024, 151)]
    want_tokens, want_logits = prototype_run(two_segments, ids, 4)
    with binding.open(two_segments, units="cpu_only", loading=loading, load_window=window,
                      load_threads=threads) as bundle, bundle.session() as session:
        tokens, logits = session.generate(ids, 4)
        stats = session.stats()
    assert tokens == want_tokens and same(logits, want_logits)
    assert stats["loads"] == 2 + 6 and 0 < stats["load_wait_ns"]
    if loading == "on_call":
        assert stats["load_wait_ns"] == stats["load_ns"]
    with pytest.raises(KeyError):
        binding.open(two_segments, units="cpu_only", loading="eager")


@pytest.mark.parametrize("route", [None, "program", "decode", "auto"])
def test_each_prefill_route_gives_the_prototypes_logits_by_that_route(lib, tiny, route):  # noqa: F811
    """A prompt prefilled by the prefill program (the default), or by decode steps (ADR-041): the prototype's tokens
    and logits by the same route, bit for bit, the decode route's tokens counted in the stats. A session's first
    prompt on a new runtime has no measured costs, so "auto" takes the prefill program."""
    path, _, _ = tiny
    want_tokens, want_logits = prototype_run(path, PROMPT, 6, prefill=route != "decode")
    with binding.open(path, units="cpu_only") as bundle, \
            (bundle.session() if route is None else bundle.session(prefill=route)) as session:
        tokens, logits = session.generate(PROMPT, 6)
        stats = session.stats()
    assert tokens == want_tokens and same(logits, want_logits)
    assert stats["prefill_tokens"] == len(PROMPT) - 1
    assert stats["prefill_decode_tokens"] == (len(PROMPT) - 1 if route == "decode" else 0)
    with pytest.raises(KeyError), binding.open(path, units="cpu_only") as bundle:
        bundle.session(prefill="chunks")


def test_a_reset_or_a_second_session_repeats_a_run(lib, tiny):  # noqa: F811
    """Two prompts on one session, the second after decoding the first (at position 82, in the cache's second half),
    then a reset and both again, then a session on the bundle opened again: bitwise the same logits each time, the
    decode set (a segment and four head shards) loaded again after each prefill, and prepare loading it before the
    first decode step."""
    path, _, _ = tiny
    runs = []
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        for _ in range(2):
            logits = session.generate(PROMPT, 3)[1]
            session.prefill(PROMPT[5:40])
            logits += [session.decode(t)[0] for t in (11, 12)]
            assert session.stats()["loads"] == 2 * (1 + 5)
            runs.append(logits)
            session.reset()
            assert session.stats()["loads"] == 0                 # the counts start again at a reset
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        session.prepare()
        assert session.stats()["loads"] == 5
        runs.append(session.generate(PROMPT, 3)[1])
        assert session.stats()["loads"] == 5 + 1 + 5
    assert same(runs[0], runs[1]) and same(runs[0][:3], runs[2])


def test_the_kv_capacity_and_bad_calls_are_refused_with_their_status(lib, tiny, tmp_path):  # noqa: F811
    """A prefill or a decode step past the KV capacity (SOLITON_E_CAPACITY) changes nothing; logits before a decode
    step and a token outside the vocabulary are SOLITON_E_INVALID; a missing bundle SOLITON_E_IO."""
    path, _, _ = tiny
    with binding.open(path, units="cpu_only") as bundle, bundle.session() as session:
        with pytest.raises(binding.SolitonError, match="no decode step yet") as e:
            session.logits()
        assert e.value.status == 1
        with pytest.raises(binding.SolitonError, match="would overflow") as e:
            session.prefill(list(range(2, 131)))
        assert e.value.status == 7 and session.position == 0
        session.prefill((PROMPT * 2)[:127])
        session.decode(5)
        with pytest.raises(binding.SolitonError, match="would overflow") as e:
            session.decode(5)
        assert e.value.status == 7 and session.position == 128
        with bundle.session() as other, pytest.raises(binding.SolitonError, match="outside the embedding table") as e:
            other.decode(5000)
        assert e.value.status == 1
    with pytest.raises(binding.SolitonError, match="no readable manifest") as e:
        binding.open(tmp_path / "none.soliton", units="cpu_only")
    assert e.value.status == 2


def test_sampling_is_seeded_and_greedy_params_take_the_argmax(lib, tiny):  # noqa: F811
    path, _, _ = tiny
    params = binding.sampling(temperature=1.0, top_p=0.95, top_k=20, seed=3)
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session(sampling_params=params) as session:
            first = session.generate(PROMPT, 8)[0]
            session.reset()
            assert session.generate(PROMPT, 8)[0] == first
            logits = session.logits()
            assert session.sample(binding.sampling()) == int(np.argmax(logits))
        with bundle.session() as greedy:
            assert greedy.generate(PROMPT, 8)[0] != first


def test_the_newest_library_build_is_used(tmp_path, monkeypatch):
    monkeypatch.delenv("SOLITON_RUNTIME_LIB", raising=False)
    monkeypatch.setattr(binding, "RUNTIME", tmp_path)
    release, debug = (tmp_path / ".build" / c / "libsoliton.dylib" for c in ("release", "debug"))
    with pytest.raises(FileNotFoundError):
        binding.library_path()
    for p in (release, debug):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"")
    os.utime(release, (1, 1))
    assert binding.library_path() == debug
    monkeypatch.setenv("SOLITON_RUNTIME_LIB", str(release))
    assert binding.library_path() == release


def test_the_stats_hold_only_the_fields_the_library_wrote():
    """A library of the same ABI but older writes fewer stats fields and returns the size it wrote; the binding
    reports only those."""
    out = binding.StepStats(ctypes.sizeof(binding.StepStats))
    out.loads, out.kv_handovers, out.load_wait_ns = 3, 4, 5
    assert binding.written(out)["load_wait_ns"] == 5 and len(binding.written(out)) == 21
    out.size = binding.StepStats.load_wait_ns.offset              # as the library at 851c668 writes it
    fields = binding.written(out)
    assert fields["loads"] == 3 and fields["kv_handovers"] == 4
    assert "load_wait_ns" not in fields and "prefill_decode_tokens" not in fields
    out.size = binding.StepStats.speculative_steps.offset         # an ABI 2 library before its speculative fields
    assert "prefill_decode_tokens" in binding.written(out) and "speculative_steps" not in binding.written(out)


def test_verifying_a_bundle_holds_a_chunk_at_a_time_not_the_bundle(lib, tiny, tmp_path):  # noqa: F811
    """Opened with its content hash checked, through ctypes as the harness opens it, a bundle holding a 256 MB file
    peaks at far less than that: each chunk the hash reads is released as it goes, though a C ABI caller drains no
    autorelease pool during the call. Before, a 15 GB bundle's check held 15 GB and swapped (2026-11-04)."""
    import json
    import shutil
    import subprocess
    import sys

    from soliton_runtime import bundle as bundles

    path, _, _ = tiny
    copy = tmp_path / "big.soliton"
    shutil.copytree(path, copy, symlinks=True)
    (copy / "host" / "padding.bin").write_bytes(os.urandom(1 << 20) * 256)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["content_hash"] = bundles.content_hash(copy)
    (copy / "manifest.json").write_text(json.dumps(manifest))
    library = str(binding.library_path())
    code = ("import resource, sys; from soliton_runtime import binding; "
            f"b = binding.open({str(copy)!r}, units='cpu_only', verify_hash=True, lib={library!r}); "
            "b.close(); print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert int(out.stdout.split()[-1]) < 160 * 2**20, out.stdout     # bytes on macOS; the file alone is 256 MB


# ------------------------------------------------------------------------------- the speculative driver (ABI 2)

@pytest.mark.parametrize("family", ["speculating", "speculating_in_fours", "borrowing", "joined"])
def test_every_token_a_speculative_session_emits_is_its_verifiers_greedy_choice(lib, request, family):
    """With the bundle's drafter (an MTP head, or one that reads the text's KV caches), with plain decode's own
    continuation as the caller's drafts, and with none: each step emits the drafts the verifier accepted and its token
    after them, each the argmax of the logits row it was chosen from; the bundle's drafter drafts nothing beside a
    prompt's last token (ADR-047), and the caller's drafts go beside it; offered plain decode's own continuation,
    every step that does not part from it accepts every draft; the stats count them; a reset, or a second session,
    repeats the stream bit for bit."""
    path = request.getfixturevalue(family)[0]
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session() as session:
            plain, _ = session.generate(PROMPT, 40)
        for drafter, drafts in (("bundle", None), ("caller", lambda t: plain[len(t):len(t) + 3]),
                                ("caller", lambda t: [])):
            with bundle.session(driver="speculative", drafter=drafter) as session:
                runs = []
                for _ in range(2):
                    session.prefill(PROMPT[:-1])
                    token, tokens, rows, steps = PROMPT[-1], [], [], 0
                    while len(tokens) < 24:
                        given = drafts(tokens) if drafts else None
                        drafted = session.stats()["drafted_tokens"]
                        emitted, logits = session.speculate(token, given, logits=True)
                        if given is not None:
                            assert emitted[:-1] == given[:len(emitted) - 1]
                        k = len(tokens)
                        if k == 0 and not given:                       # the prompt's last token: one live row
                            assert len(emitted) == 1 and session.stats()["drafted_tokens"] == drafted
                        elif given and tokens == plain[:k] and emitted == plain[k:k + len(emitted)]:
                            assert len(emitted) == 4, (k, emitted)     # every one of the 3 drafts accepted
                        assert [int(np.argmax(r)) for r in logits] == emitted
                        tokens, rows, token, steps = tokens + emitted, rows + list(logits), emitted[-1], steps + 1
                    stats = session.stats()
                    assert stats["speculative_steps"] == steps and stats["emitted_tokens"] == len(tokens)
                    assert stats["accepted_tokens"] == len(tokens) - steps
                    assert stats["position"] == len(PROMPT) - 1 + len(tokens)
                    runs.append((tokens, rows))
                    session.reset()
                assert runs[0][0] == runs[1][0] and same(runs[0][1], runs[1][1])
            with bundle.session(driver="speculative", drafter=drafter) as other:
                assert other.generate(PROMPT, 24, drafts=drafts)[0] == runs[0][0][:24]


@pytest.mark.parametrize("resident", ["all", "verify", "verify_decode"])
@pytest.mark.parametrize("family", ["speculating", "borrowing", "joined"])
@pytest.mark.parametrize("drafter", ["bundle", "caller"])
def test_a_speculative_prompt_in_one_call_gives_what_its_calls_do(lib, request, family, drafter, resident):
    """`prompt` of a speculative session against `prefill` and a first step: the same token with the logits row it is
    chosen from, the same tokens after it, drafts as good (the bundle's drafter has the prompt's last row either way),
    and the same again after a reset."""
    path = request.getfixturevalue(family)[0]
    with binding.open(path, units="cpu_only", resident=resident) as bundle:
        streams = []
        for whole in (False, True, True):
            with bundle.session(driver="speculative", drafter=drafter) as session:
                for _ in range(2):
                    session.reset()
                    session.prepare()
                    if whole:
                        tokens = [session.prompt(PROMPT)]
                        assert int(np.argmax(session.logits())) == tokens[0]
                    else:
                        session.prefill(PROMPT[:-1])
                        tokens = list(session.speculate(PROMPT[-1]))
                    assert len(tokens) == 1 and session.position == len(PROMPT)
                    while len(tokens) < 24:
                        tokens += session.speculate(tokens[-1])
                    stats = session.stats()
                    streams.append((tokens[:24], stats["emitted_tokens"], stats["accepted_tokens"]))
        assert all(s == streams[0] for s in streams), streams


def right_drafts(session, ids, n):
    """The `n` tokens after `ids` that `session`'s verify rows choose, each after those before it. A row's logits do not
    depend on the drafts after it, so these are right as drafts, bit for bit, where a stream of steps that groups its
    rows otherwise may part from them: the tiny models' two largest logits are at times nearer than rounding."""
    tokens = []
    while len(tokens) < n:
        session.reset()
        tokens = session.prompt_drafts(ids, [*tokens, 0], max_tokens=len(tokens) + 2)[:len(tokens) + 1]
    return tokens


@pytest.mark.parametrize("resident", ["all", "verify", "verify_decode"])
@pytest.mark.parametrize("family", ["speculating", "borrowing", "joined"])
def test_a_prompts_drafts_leave_what_a_prefill_of_those_accepted_does(lib, request, family, resident):
    """`prompt_drafts`, on a session with the bundle's drafter and on one with the caller's, for drafts that are right,
    right up to one, wrong from the first, more than fit, and none: it emits the right ones and a token after them, each
    the largest of its row of logits, and counts the drafts and the accepted. The states are then bit for bit those of
    the calls it stands for: a prefill of the prompt and the accepted drafts where the prefill program reads its last
    token, with no call more than without drafts, and a prefill and a step with the drafts elsewhere. A step and a
    second prompt after it show it, by their logits."""
    path, ids = request.getfixturevalue(family)[0], PROMPT
    most, ahead = 3 if family == "joined" else 7, resident == "all" and family != "speculating"
    with binding.open(path, units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative", drafter="caller", depth=most) as by_calls, \
            bundle.session(driver="speculative", drafter="caller") as caller, \
            bundle.session(driver="speculative", drafter="bundle") as drafter:
        for s in (by_calls, caller, drafter):
            s.prepare()
        right = right_drafts(by_calls, ids, most + 1)
        by_calls.reset()
        first = by_calls.prompt(ids)
        calls, prefilled = (by_calls.stats()[k] for k in ("predictions", "prefill_tokens"))
        wrong = [(t + 1) % 1024 for t in right]
        for drafts, a in ((right[:3], 3), ([right[0], wrong[1], right[2]], 1), (wrong[:3], 0),
                          ([*right[:most], 5, 6, 7], most), ([], 0)):
            by_calls.reset()
            if ahead and drafts:
                by_calls.prefill(ids + right[:a])
            else:
                by_calls.prefill(ids[:-1])
                by_calls.speculate(ids[-1], drafts)
            second = by_calls.speculate(right[a], [11, 12], logits=True)[1][0]
            by_calls.reset()
            for s in (caller, drafter):
                s.reset()
                tokens = s.prompt_drafts(ids, drafts)
                rows, stats = s.logits().reshape(len(tokens), -1), s.stats()
                assert tokens == (right[:a + 1] if drafts else [first])
                assert [int(np.argmax(r)) for r in rows] == tokens and s.sample() == tokens[-1]
                assert s.position == stats["position"] == len(ids) + a
                assert stats["drafted_tokens"] == min(len(drafts), most) and stats["accepted_tokens"] == a
                assert stats["emitted_tokens"] == a + 1 and stats["speculative_steps"] == 1
                assert not ahead or (stats["predictions"], stats["prefill_tokens"]) == (calls, prefilled)
                emitted, rows = s.speculate(right[a], [11, 12] if s is caller else None, logits=True)
                assert (np.array_equal(rows[0], second) if drafts else near(rows[0], second)) and len(emitted) >= 1
                assert s.stats()["drafted_tokens"] > stats["drafted_tokens"]        # the drafter goes on from there
            if drafts:
                lasts = []
                for s in (by_calls, caller):
                    s.reset()
                    if s is caller:
                        s.prompt_drafts(ids, drafts)
                    elif ahead:
                        s.prefill(ids + right[:a])
                    else:
                        s.prefill(ids[:-1])
                        s.speculate(ids[-1], drafts)
                    lasts.append((s.prompt([right[a], *ids[:9]]), s.logits()))
                assert lasts[0][0] == lasts[1][0] and np.array_equal(lasts[0][1], lasts[1][1])


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_wrong_draft_beside_a_prompts_last_token_leaves_nothing_behind(lib, joined, resident):  # noqa: F811
    """The step after a prompt whose second draft was wrong is bit for bit the same whatever that draft was."""
    with binding.open(joined[0], units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative", drafter="caller") as session:
        session.prepare()
        right, runs = right_drafts(session, PROMPT, 2), []
        for wrong in (1, 513):
            session.reset()
            assert session.prompt_drafts(PROMPT, [right[0], (right[1] + wrong) % 1024, 5]) == right
            runs.append((session.logits(), *session.speculate(right[1], [11, 12], logits=True)))
    assert runs[0][1] == runs[1][1] and all(np.array_equal(runs[0][i], runs[1][i]) for i in (0, 2))


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_prompts_drafts_take_the_rows_its_last_chunk_has_left(lib, borrowing, resident):  # noqa: F811
    """Where the prefill reads the prompt's last token, the drafts past its chunk are left out and add no call; a last
    token that begins a chunk of its own, or that verify reads, has verify's rows beside it."""
    with binding.open(borrowing[0], units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative") as session:
        session.prepare()
        session.prompt(PROMPT[:2])                                      # loads the prefill's functions too
        for n, room in ((60, 4), (63, 1), (64, 0), (65, 7), (66, 7)):
            session.reset()
            session.prompt(PROMPT[:n])
            calls = session.stats()["predictions"]
            session.reset()
            tokens, stats = session.prompt_drafts(PROMPT[:n], [3] * 9), session.stats()
            assert stats["drafted_tokens"] == (room if resident == "all" else 7) and stats["predictions"] == calls, n
            assert session.position == n + len(tokens) - 1 and tokens[:-1] == [3] * stats["accepted_tokens"], n


@pytest.mark.parametrize("resident", ["all", "verify"])
@pytest.mark.parametrize("family", ["speculating", "joined"])
def test_a_prompts_drafts_end_at_a_stop_token_the_room_asked_for_and_the_capacity(lib, request, family, resident):
    """A draft that is a stop token is emitted last, right ones after it dropped, and what follows is bit for bit what
    follows a wrong draft there; `max_tokens` bounds what the call emits; and no draft is read past the KV capacity."""
    path, capacity = request.getfixturevalue(family)[0], 128
    with binding.open(path, units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative", drafter="caller") as session:
        session.prepare()
        ids = next(ids for ids in ([(t + k) % 1024 for t in PROMPT] for k in range(20))
                   if len(set(right_drafts(session, ids, 2))) == 2)
        right, after = right_drafts(session, ids, 3), []
        for stop, second in (([right[1]], right[1]), ([], (right[1] + 1) % 1024)):
            session.reset()
            session.stop_tokens(stop)
            assert session.prompt_drafts(ids, [right[0], second, right[2]]) == right[:2]
            assert session.position == len(ids) + 1 and session.stats()["accepted_tokens"] == 1
            after.append(session.speculate(right[1], [11, 12], logits=True)[1][0])
        assert np.array_equal(*after)
        for room in (1, 2):
            session.reset()
            tokens = session.prompt_drafts(ids, right, max_tokens=room)
            assert len(tokens) == room and session.position == len(ids) + room - 1
            assert session.stats()["drafted_tokens"] == room - 1 and tokens[:-1] == right[:room - 1]
        ids = (ids * 2)[:capacity - 2]
        right = right_drafts(session, ids, 3)
        session.reset()
        assert session.prompt_drafts(ids, [*right, 5, 6]) == right and session.position == capacity
        assert session.stats()["drafted_tokens"] == 2
        with pytest.raises(binding.SolitonError, match="SOLITON_E_CAPACITY"):
            session.prompt_drafts([5], [6])


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_pictures_prompt_takes_drafts_beside_its_last_token(lib, pictured_joined, resident):  # noqa: F811
    """After a picture's rows as after text, on a session with the bundle's drafter: right drafts and wrong ones; and a
    placeholder among them ends them, as it stands for no text."""
    path, picture = pictured_joined[0], drawn(*PICTURE_SIZES[0])
    with binding.open(path, units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative") as session:
        rows = bundle.encode_picture(picture)
        ids = picture_prompt(len(rows))
        placeholder, right, after = max(ids, key=ids.count), [], {}
        session.prepare()
        while len(right) < 4:
            session.reset()
            right = session.prompt_drafts(ids, [*right, 0], rows=rows, max_tokens=len(right) + 2)[:len(right) + 1]
        for drafts, taken, a in ((right[:3], 3, 3), ([right[0], (right[1] + 1) % 1024, 5], 3, 1),
                                 ([right[0], placeholder, 5], 1, 1)):
            session.reset()
            tokens, stats = session.prompt_drafts(ids, drafts, rows=rows), session.stats()
            assert tokens == right[:a + 1] and session.position == len(ids) + a
            assert stats["drafted_tokens"] == taken and stats["accepted_tokens"] == a
            row = session.speculate(tokens[-1], logits=True)[1][0]
            assert np.array_equal(after.setdefault(a, row), row)


def test_a_prompts_drafts_are_refused_where_nothing_verifies_them(lib, joined):  # noqa: F811
    """An autoregressive session refuses drafts, with nothing changed, and without any gives what `prompt` does; a call
    that fails past its checks leaves the session part-way, as a step does, until a reset."""
    with binding.open(joined[0], units="cpu_only", resident="all") as bundle:
        with bundle.session() as session:
            session.prepare()
            with pytest.raises(binding.SolitonError, match="autoregressive") as e:
                session.prompt_drafts(PROMPT, [5])
            assert e.value.status == 1 and session.position == 0
            tokens = session.prompt_drafts(PROMPT, [])
            session.reset()
            assert [session.prompt(PROMPT)] == tokens
        with bundle.session(driver="speculative") as session:
            session.prepare()
            for ids, room in (([], 4), (PROMPT, 0)):
                with pytest.raises(binding.SolitonError, match="SOLITON_E_INVALID"):
                    session.prompt_drafts(ids, [5], max_tokens=room)
                assert session.position == 0
            with pytest.raises(binding.SolitonError):
                session.prompt_drafts(PROMPT, [1 << 24])
            with pytest.raises(binding.SolitonError, match="reset the session"):
                session.prompt_drafts(PROMPT, [])
            session.reset()
            assert session.prompt_drafts(PROMPT, []) == tokens


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_session_that_goes_back_goes_on_as_one_that_read_no_more(lib, gemma4, resident):  # noqa: F811
    """`rewind` of a session without drafts, to a place inside its prompt and to one inside its answer: a second prompt
    and the steps after it then give, bit for bit, the tokens and logits of a session that read the tokens before that
    place in the same calls and no more; going back to where it is changes nothing, and going back to 0 begins again."""
    other = [int(t) for t in np.random.default_rng(9).integers(2, 1024, 12)]
    with binding.open(gemma4[0], units="cpu_only", resident=resident) as bundle, bundle.session() as session, \
            bundle.session() as fresh:
        assert session.can_rewind()
        for s in (session, fresh):                                      # each function loaded, so the same calls run
            s.prompt(PROMPT[:3])
            s.reset()
        for kept, answered in ((0, 0), (37, 0), (64, 0), (70, 0), (80, 4), (83, 4)):
            for s in (session, fresh):
                s.reset()
            answer = [session.prompt(PROMPT)]
            for _ in range(6):
                answer.append(session.decode(answer[-1])[1])
            last = session.logits()
            session.rewind(session.position)
            assert np.array_equal(session.logits(), last) and session.sample() == answer[-1]
            session.rewind(kept)
            assert session.position == session.stats()["position"] == kept
            with pytest.raises(binding.SolitonError, match="no decode step yet"):
                session.logits()
            if answered:
                assert fresh.prompt(PROMPT) == answer[0]
                for token in answer[:kept - len(PROMPT)]:
                    fresh.decode(token)
            elif kept:
                fresh.prefill(PROMPT[:kept])
            assert fresh.position == kept
            for _ in range(2):                                          # the second prompt, and a third after steps
                tokens = [s.prompt(other) for s in (session, fresh)]
                assert tokens[0] == tokens[1] and np.array_equal(session.logits(), fresh.logits()), kept
                for _ in range(3):
                    a, b = session.decode(tokens[0]), fresh.decode(tokens[0])
                    assert a[1] == b[1] and np.array_equal(a[0], b[0]), kept


@pytest.mark.parametrize("family, how", [("gemma4", {}), ("borrowing", {"driver": "speculative", "drafter": "bundle"}),
                                         ("joined", {"driver": "speculative", "drafter": "bundle"})])
def test_a_prompt_read_again_from_a_chunks_start_is_a_fresh_read(lib, request, family, how):
    """A second prompt that begins as the first one did, read from the last whole chunk (64 tokens) the two share: its
    token, its logits and the step after it are, bit for bit, those of a session that reads all of it."""
    second = PROMPT[:70] + [int(t) for t in np.random.default_rng(9).integers(2, 1024, 12)]
    path = request.getfixturevalue(family)[0]
    with binding.open(path, units="cpu_only", resident="all") as bundle, bundle.session(**how) as session, \
            bundle.session(**how) as fresh:
        for s in (session, fresh):                                      # each function loaded, so the same calls run
            s.prepare()
            s.prompt(PROMPT[:3])
            s.reset()
        session.prompt(PROMPT)
        session.rewind(64)
        token = session.prompt(second[64:])
        assert token == fresh.prompt(second) and session.position == fresh.position == len(second)
        assert np.array_equal(session.logits(), fresh.logits())
        if how:
            assert list(session.speculate(token)) == list(fresh.speculate(token))
        else:
            assert session.decode(token)[1] == fresh.decode(token)[1]
        assert np.array_equal(session.logits(), fresh.logits())


@pytest.mark.parametrize("resident", ["all", "verify"])
@pytest.mark.parametrize("family", ["borrowing", "joined"])
def test_a_speculative_session_that_goes_back_takes_its_drafter_along(lib, request, family, resident):
    """`rewind` of an answer written with drafts, to each place inside a step's tokens: what follows is bit for bit what
    follows a step whose draft there was wrong, with the caller's drafts and with the bundle's drafter, which goes on at
    once from the row kept; from a place before the last call's rows it drafts nothing in the step after, and then goes
    on, and the steps are those of a session that prefilled as much."""
    path = request.getfixturevalue(family)[0]
    with binding.open(path, units="cpu_only", resident=resident) as bundle, \
            bundle.session(driver="speculative", drafter="caller") as caller:
        caller.prepare()
        caller.prompt(PROMPT[:3])                                       # loads the prefill's functions too
        right = right_drafts(caller, PROMPT, 4)
        n = len(PROMPT)

        def after(session, token, drafts):
            """Three steps from `token`: their tokens and logits, and the drafts the stats count at each."""
            steps, counts = [], []
            for _ in range(3):
                tokens, rows = session.speculate(token, drafts, logits=True)
                steps.append((tokens, rows))
                counts.append(session.stats()["drafted_tokens"])
                token = tokens[-1]
            return steps, [b - a for a, b in zip(counts, counts[1:], strict=False)], counts[0]

        def alike(a, b):
            return all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))

        for drafter, given in (("caller", [11, 12]), ("bundle", None)):
            with bundle.session(driver="speculative", drafter=drafter) as session, \
                    bundle.session(driver="speculative", drafter=drafter) as fresh:
                assert session.can_rewind()
                session.prepare()
                for kept in (1, 2, 3):                                  # the prompt, and kept - 1 of its drafts
                    for s in (session, fresh):
                        s.reset()
                    assert session.prompt_drafts(PROMPT, right[:3]) == right
                    session.rewind(n + kept - 1)
                    with pytest.raises(binding.SolitonError, match="no speculative step yet"):
                        session.logits()
                    drafts = [*right[:kept - 1], (right[kept - 1] + 1) % 1024]
                    assert fresh.prompt_drafts(PROMPT, drafts) == right[:kept]
                    drafted = session.stats()["drafted_tokens"], fresh.stats()["drafted_tokens"]
                    a, b = (after(s, right[kept - 1], given) for s in (session, fresh))
                    assert alike(a[0], b[0]) and a[1] == b[1], (drafter, kept)
                    if drafter == "bundle":                             # it drafts from the first step on
                        assert a[2] - drafted[0] == b[2] - drafted[1] > 0
                for kept in (30, n - 1):
                    for s in (session, fresh):
                        s.reset()
                    tokens = session.prompt_drafts(PROMPT, right[:3])
                    session.speculate(tokens[-1], given)
                    drafted = session.stats()["drafted_tokens"]
                    session.rewind(kept)
                    fresh.prefill(PROMPT[:kept])
                    a, b = after(session, 7, given), after(fresh, 7, given)
                    assert alike(a[0], b[0]) and a[1] == b[1], (drafter, kept)
                    own = 0 if drafter == "bundle" else 2               # the drafter's: none in the first step
                    assert a[2] - drafted == b[2] == own


@pytest.mark.parametrize("resident", ["all", "verify"])
def test_a_second_question_about_a_picture_reads_neither_again(lib, pictured_joined, resident):  # noqa: F811
    """Back to the end of a picture's rows, and to a place inside them: the rest of the prompt then gives what it gives
    a session that read as much of the first and no more, with the bundle's drafter and without drafts."""
    path, picture = pictured_joined[0], drawn(*PICTURE_SIZES[0])
    with binding.open(path, units="cpu_only", resident=resident) as bundle:
        rows = bundle.encode_picture(picture)
        ids = picture_prompt(len(rows))
        placeholder = max(ids, key=ids.count)
        begin, end = ids.index(placeholder), len(ids) - ids[::-1].index(placeholder)
        question = [11, 12, 13, 14, 15]
        for driver in ("speculative", "autoregressive"):
            with bundle.session(driver=driver) as session, bundle.session(driver=driver) as fresh:
                step = (lambda s, t: s.speculate(t, logits=True)) if driver == "speculative" else \
                    (lambda s, t: s.decode(t)[::-1])
                for s in (session, fresh):
                    s.prepare()
                    s.prompt([5, 6, 7])
                for kept in (end, begin + (end - begin) // 2):
                    for s in (session, fresh):
                        s.reset()
                    token = session.prompt(ids, rows=rows)
                    step(session, token)
                    session.rewind(kept)
                    seen = kept - begin
                    fresh.prefill(ids[:kept], rows=rows[:seen])
                    rest, left = [*ids[kept:end], *question], rows[seen:] if kept < end else None
                    token = session.prompt(rest, rows=left)
                    assert token == fresh.prompt(rest, rows=left) and session.position == fresh.position
                    assert np.array_equal(session.logits(), fresh.logits()), (driver, kept)
                    for _ in range(3):
                        (a, x), (b, y) = step(session, token), step(fresh, token)
                        assert a == b and np.array_equal(x, y), (driver, kept)
                        token = a[-1] if driver == "speculative" else a


def test_a_session_goes_back_only_where_its_states_do(lib, tiny, speculating, joined):  # noqa: F811
    """A component with recurrent and conv states refuses every position and says so beforehand, with nothing changed;
    one of KV caches refuses a position past its own; and one a failed call left part-way, any until a reset."""
    for path, options in ((tiny[0], {}), (speculating[0], {"driver": "speculative"})):
        with binding.open(path, units="cpu_only") as bundle, bundle.session(**options) as session:
            assert session.can_rewind() is False
            session.prefill(PROMPT[:9])
            for position in (0, 5, 9, 10):
                with pytest.raises(binding.SolitonError, match="state other than a KV cache") as e:
                    session.rewind(position)
                assert e.value.status == 1 and session.position == 9
    with binding.open(joined[0], units="cpu_only") as bundle, bundle.session(driver="speculative") as session:
        assert session.can_rewind() is True
        tokens = session.prompt_drafts(PROMPT[:9], [])
        for position in (10, 1 << 40):
            with pytest.raises(binding.SolitonError, match="does not go back to") as e:
                session.rewind(position)
            assert e.value.status == 1 and session.position == 9 and len(session.logits()) == 1024
        with pytest.raises(binding.SolitonError):
            session.speculate(1 << 24)
        with pytest.raises(binding.SolitonError, match="reset the session"):
            session.rewind(5)
        assert session.can_rewind() is True
        session.reset()
        session.rewind(0)
        assert session.prompt_drafts(PROMPT[:9], []) == tokens


def test_a_drafter_that_reads_the_texts_caches_drafts_four_a_step(lib, borrowing):  # noqa: F811
    """Four drafts unless the caller asks for another number, counted over a stream that rejects some; with nothing but
    KV caches to roll back, no snapshot is taken and no row replayed."""
    with binding.open(borrowing[0], units="cpu_only") as bundle:
        for depth, most in ((0, 4), (2, 2), (7, 7)):
            with bundle.session(driver="speculative", depth=depth) as session:
                session.prefill(PROMPT[:-1])
                token = session.speculate(PROMPT[-1])[-1]
                for step in range(1, 6):
                    token = session.speculate(token)[-1]
                    assert session.stats()["drafted_tokens"] == step * most
                stats = session.stats()
                assert stats["snapshots"] == stats["restores"] == stats["replayed_rows"] == 0


def test_a_step_drafts_no_more_than_a_verify_call_takes(lib, speculating_in_fours, joined):  # noqa: F811
    """Four rows are a token and three drafts: the most a session may ask for, and what the drafter that drafts four of
    its own accord drafts there."""
    for path, *_ in (speculating_in_fours, joined):
        with binding.open(path, units="cpu_only") as bundle:
            with pytest.raises(binding.SolitonError, match="at most 3 drafts"):
                bundle.session(driver="speculative", depth=4)
            for depth in (0, 3):
                with bundle.session(driver="speculative", depth=depth) as session:
                    session.prefill(PROMPT[:-1])
                    token = session.speculate(PROMPT[-1])[-1]
                    session.speculate(token)
                    assert session.stats()["drafted_tokens"] == 3


def test_generate_without_logits_copies_none_out(lib, speculating, monkeypatch):  # noqa: F811
    """`generate(keep_logits=False)` gives the tokens `generate` gives and no logits, for plain decode and for
    speculative sessions with either drafter, and never copies a row of logits out of the runtime."""
    path, _ = speculating
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session() as session:
            plain, _ = session.generate(PROMPT, 24)

        def offered(tokens):
            return plain[len(tokens):len(tokens) + 3]
        with bundle.session(driver="speculative", drafter="bundle") as session:
            mtp, _ = session.generate(PROMPT, 24)
        with bundle.session(driver="speculative", drafter="caller") as session:
            caller, _ = session.generate(PROMPT, 24, drafts=offered)

        def refuse(self):
            raise AssertionError("a row of logits copied out")
        monkeypatch.setattr(binding.Session, "logits", refuse)
        with bundle.session() as session:
            assert session.generate(PROMPT, 24, keep_logits=False) == (plain, [])
        with bundle.session(driver="speculative", drafter="bundle") as session:
            assert session.generate(PROMPT, 24, keep_logits=False) == (mtp, [])
        with bundle.session(driver="speculative", drafter="caller") as session:
            assert session.generate(PROMPT, 24, drafts=offered, keep_logits=False) == (caller, [])


def test_rows_a_step_rejected_leave_nothing_behind(lib, speculating):  # noqa: F811
    """Rollback (iii) with the KV masks: a step whose last draft is rejected leaves the next step, which replays the
    accepted rows from the snapshot, bit for bit the same whatever the rejected token was. The rejected rows' KV
    columns lie past that step's position, and its DeltaNet states come back from the snapshot."""
    rejected_rows_leave_nothing(speculating[0])


def test_a_two_part_bundle_rolls_both_halves_back(lib, speculating_two_part):  # noqa: F811
    """ADR-052 under rollback (iii): the snapshot holds each recurrent state's low half as it holds the high half, so
    the step after a rejected draft is bit for bit the same whatever the rejected token was, as for one fp16 half."""
    import json

    path, _ = speculating_two_part
    states = json.loads((path / "manifest.json").read_text())["components"][0]["states"]
    recurrent = next(s for s in states if s["kind"] == "recurrent")
    assert recurrent["decay"] == "two_part" and recurrent["names"] == ["recurrent", "recurrent_lo"]
    rejected_rows_leave_nothing(path)


def rejected_rows_leave_nothing(path):
    prompt = PROMPT[:30]
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session(driver="speculative", drafter="caller") as probe:
            probe.prefill(prompt[:-1])
            head = probe.speculate(prompt[-1])                   # the prompt's last token, alone
            seen = probe.speculate(head[-1], [7])                # the verifier's token after 7 (or instead of it)
        runs = []
        for wrong in ((seen[-1] + 1) % 1024, (seen[-1] + 513) % 1024):
            with bundle.session(driver="speculative", drafter="caller") as session:
                session.prefill(prompt[:-1])
                assert session.speculate(prompt[-1]) == head
                first = session.speculate(head[-1], [7, wrong])
                stats = session.stats()
                assert stats["accepted_tokens"] < 2 and stats["snapshots"] == 1
                second, logits = session.speculate(first[-1], [11, 12], logits=True)
                assert session.stats()["restores"] == 1 and session.stats()["replayed_rows"] == len(first)
                runs.append((first, second, logits))
    assert runs[0][0] == runs[1][0] == seen and runs[0][1] == runs[1][1]
    assert np.array_equal(runs[0][2], runs[1][2])


def test_a_speculative_session_stops_at_the_kv_capacity_where_plain_decoding_does(lib, speculating):  # noqa: F811
    """At capacity 128 a prompt of 100 tokens leaves room for 29 tokens: the drafts a step verifies shrink to fit, and
    the step after the 29th is SOLITON_E_CAPACITY."""
    path, _ = speculating
    prompt = (PROMPT * 2)[:100]
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session(driver="speculative", drafter="caller", depth=7) as session:
            session.prefill(prompt[:-1])
            token, tokens = prompt[-1], []
            while True:
                try:
                    emitted = session.speculate(token, [token] * 7)
                except binding.SolitonError as e:
                    assert e.status == 7 and "overflow" in str(e)
                    break
                tokens, token = tokens + emitted, emitted[-1]
            assert len(tokens) == 29 and session.position == 128


def test_the_c_abi_refuses_a_driver_what_it_cannot_run(lib, speculating, verifying, drafted, tiny):  # noqa: F811
    """speculate on an autoregressive session, decode on a speculative one, the caller's drafts to the bundle's drafter
    and a sampling speculative session are SOLITON_E_INVALID; so are a bundle drafter where no speculative pipeline
    names one and a component without a verify program. A bundle with verify and no drafter speculates on the
    caller's drafts."""
    path, _ = speculating
    with binding.open(path, units="cpu_only") as bundle:
        with bundle.session() as plain, pytest.raises(binding.SolitonError, match="driver is autoregressive") as e:
            plain.speculate(5, [6])
        assert e.value.status == 1
        with bundle.session(driver="speculative") as session:
            with pytest.raises(binding.SolitonError, match="steps by soliton_speculate") as e:
                session.decode(5)
            with pytest.raises(binding.SolitonError, match="drafts are its drafter's"):
                session.speculate(5, [6])
            with pytest.raises(binding.SolitonError, match="no speculative step yet"):
                session.logits()
        with pytest.raises(binding.SolitonError, match="greedy sessions only") as e:
            bundle.session(driver="speculative", sampling_params=binding.sampling(temperature=1.0))
        assert e.value.status == 1
        with pytest.raises(binding.SolitonError, match="prefills by the prefill program"):
            bundle.session(driver="speculative", prefill="auto")
    with binding.open(verifying[0], units="cpu_only") as bundle:
        with pytest.raises(binding.SolitonError, match="no speculative pipeline"):
            bundle.session(driver="speculative")
        with bundle.session(driver="speculative", drafter="caller") as session:
            assert len(session.generate(PROMPT, 5, drafts=lambda t: [3, 4])[0]) == 5
    for path in (drafted[0], tiny[0]):
        with binding.open(path, units="cpu_only") as bundle, pytest.raises(binding.SolitonError, match="no verify"):
            bundle.session(driver="speculative", drafter="caller")


def test_with_the_decode_program_resident_a_prompts_last_token_goes_through_decode(lib, speculating):  # noqa: F811
    """`resident="verify_decode"`: a speculative session's first step after a prefill is plain decode's own step
    (its logits bit for bit, no draft verified) unless the caller gives drafts, which go beside the token through
    verify, as in every later step."""
    path, _ = speculating
    with binding.open(path, units="cpu_only", resident="verify_decode") as bundle:
        with bundle.session() as session:
            plain, rows = session.generate(PROMPT, 8)
        with bundle.session(driver="speculative", drafter="caller") as session:
            session.prefill(PROMPT[:-1])
            first, logits = session.speculate(PROMPT[-1], logits=True)
            assert first == plain[:1] and np.array_equal(logits[0], rows[0])
            assert session.stats()["drafted_tokens"] == 0
            more = session.speculate(first[-1], plain[1:4])
            assert session.stats()["drafted_tokens"] == 3 and len(more) >= 1
            session.reset()
            session.prefill(PROMPT[:-1])
            beside, logits = session.speculate(PROMPT[-1], plain[:3], logits=True)
            assert session.stats()["drafted_tokens"] == 3 and beside[:-1] == plain[:len(beside) - 1]
            assert [int(np.argmax(r)) for r in logits] == beside
        with bundle.session(driver="speculative") as session:
            assert len(session.generate(PROMPT, 8)[0]) == 8
