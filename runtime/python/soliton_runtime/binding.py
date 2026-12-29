"""The Swift runtime's C ABI (`runtime/Sources/CSoliton/include/soliton.h`) through ctypes, for the harness and its
checks (11-runtime.md): `open` a bundle, then its sessions prefill and decode token ids; a speculative session (ABI 2,
ADR-048) steps by `speculate`, which emits the drafts it accepts and the token after them.

The library is $SOLITON_RUNTIME_LIB, else the most recently built of runtime/.build's release and debug
`libsoliton.dylib` (`swift build --package-path runtime --product soliton [-c release]`).

    with open(bundle) as b, b.session() as s:
        tokens, logits = s.generate(prompt, max_tokens=32)
    with open(bundle) as b, b.session(driver="speculative") as s:
        tokens = s.generate(prompt, max_tokens=32)[0]"""
import ctypes
import os
import pathlib

import numpy as np

ABI_VERSION = 6
STATUS = {1: "SOLITON_E_INVALID", 2: "SOLITON_E_IO", 3: "SOLITON_E_FORMAT", 4: "SOLITON_E_UNSUPPORTED_OS",
          5: "SOLITON_E_RESIDENCY", 6: "SOLITON_E_RUNTIME", 7: "SOLITON_E_CAPACITY", 8: "SOLITON_E_MEMORY"}
UNITS = {"cpu_and_ne": 0, "cpu_only": 1}
KV_BUFFERS = {"surface": 0, "host": 1}
LOADING = {"ahead": 0, "on_call": 1}
PREFILL = {"program": 0, "auto": 1, "decode": 2}
DRIVERS = {"autoregressive": 0, "speculative": 1}
DRAFTERS = {"bundle": 0, "caller": 1}
RESIDENT = {"verify": 0, "verify_decode": 1, "all": 2}
RUNTIME = pathlib.Path(__file__).resolve().parents[2]


class SolitonError(RuntimeError):
    """A status other than SOLITON_OK, with the runtime's message."""

    def __init__(self, status, message):
        super().__init__(f"{STATUS.get(status, status)}: {message}")
        self.status = status


class OpenOpts(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("compute_units", ctypes.c_uint32),
                ("verify_content_hash", ctypes.c_uint32), ("kv_buffers", ctypes.c_uint32),
                ("component", ctypes.c_char_p), ("loading", ctypes.c_uint32), ("load_window", ctypes.c_uint32),
                ("load_threads", ctypes.c_uint32), ("reserved", ctypes.c_uint32), ("resident", ctypes.c_uint32)]


class Sampling(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("temperature", ctypes.c_float), ("top_p", ctypes.c_float),
                ("top_k", ctypes.c_uint32), ("seed", ctypes.c_uint64)]


class SessionOpts(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("capacity", ctypes.c_uint32), ("sampling", ctypes.POINTER(Sampling)),
                ("prefill", ctypes.c_uint32), ("reserved", ctypes.c_uint32), ("driver", ctypes.c_uint32),
                ("drafter", ctypes.c_uint32), ("depth", ctypes.c_uint32)]


class StepStats(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("reserved", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("position", "decode_steps", "prefill_tokens", "predictions", "loads",
                                             "load_ns", "last_decode_ns", "last_decode_predict_ns",
                                             "last_prefill_ns", "kv_handovers", "load_wait_ns",
                                             "prefill_decode_tokens", "speculative_steps", "drafted_tokens",
                                             "accepted_tokens", "emitted_tokens", "snapshots", "restores",
                                             "replayed_rows", "last_speculate_ns", "draft_ns")]


def written(stats):
    """A StepStats' fields that the library wrote: those that end within the `size` it returned."""
    return {name: getattr(stats, name) for name, _ in StepStats._fields_ if name not in ("size", "reserved")
            and getattr(StepStats, name).offset + getattr(StepStats, name).size <= stats.size}


def library_path():
    """$SOLITON_RUNTIME_LIB, else the most recently built libsoliton.dylib under runtime/.build."""
    configured = os.environ.get("SOLITON_RUNTIME_LIB")
    if configured:
        return pathlib.Path(configured)
    built = [p for p in (RUNTIME / ".build" / c / "libsoliton.dylib" for c in ("release", "debug")) if p.exists()]
    if not built:
        raise FileNotFoundError("no libsoliton.dylib: build it with `swift build --package-path runtime --product "
                                "soliton`, or set SOLITON_RUNTIME_LIB")
    return max(built, key=lambda p: p.stat().st_mtime)


_libraries = {}


def library(path=None):
    """The C ABI loaded from `path` (default `library_path()`), its signatures declared and its version checked."""
    path = pathlib.Path(path or library_path()).resolve()
    if path in _libraries:
        return _libraries[path]
    lib = ctypes.CDLL(str(path))
    handle, status, u32, i32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int32
    signatures = {
        "soliton_abi_version": (u32, []),
        "soliton_last_error": (ctypes.c_char_p, []),
        "soliton_bundle_open": (status, [ctypes.c_char_p, ctypes.POINTER(OpenOpts), ctypes.POINTER(handle)]),
        "soliton_bundle_close": (None, [handle]),
        "soliton_session_create": (status, [handle, ctypes.POINTER(SessionOpts), ctypes.POINTER(handle)]),
        "soliton_session_destroy": (None, [handle]),
        "soliton_prepare": (status, [handle]),
        "soliton_prefill": (status, [handle, ctypes.POINTER(i32), ctypes.c_size_t]),
        "soliton_prefill_rows": (status, [handle, ctypes.POINTER(i32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float),
                                          ctypes.c_size_t, ctypes.c_size_t]),
        "soliton_prompt": (status, [handle, ctypes.POINTER(i32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float),
                                    ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(i32)]),
        "soliton_prompt_drafts": (status, [handle, ctypes.POINTER(i32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float),
                                           ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(i32), ctypes.c_size_t,
                                           ctypes.POINTER(i32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]),
        "soliton_rewind": (status, [handle, ctypes.c_size_t]),
        "soliton_can_rewind": (status, [handle, ctypes.POINTER(ctypes.c_uint32)]),
        "soliton_picture_rows": (status, [handle, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.POINTER(ctypes.c_size_t)]),
        "soliton_encode_picture": (status, [handle, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_size_t,
                                            ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                                            ctypes.POINTER(ctypes.c_size_t)]),
        "soliton_decode": (status, [handle, i32]),
        "soliton_speculate": (status, [handle, i32, ctypes.POINTER(i32), ctypes.c_size_t, ctypes.POINTER(i32),
                                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]),
        "soliton_stop_tokens": (status, [handle, ctypes.POINTER(i32), ctypes.c_size_t]),
        "soliton_logits": (status, [handle, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                                    ctypes.POINTER(ctypes.c_size_t)]),
        "soliton_sample": (status, [handle, ctypes.POINTER(Sampling), ctypes.POINTER(i32)]),
        "soliton_reset": (status, [handle]),
        "soliton_stats": (status, [handle, ctypes.POINTER(StepStats)]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    if lib.soliton_abi_version() != ABI_VERSION:
        raise SolitonError(1, f"{path} implements C ABI {lib.soliton_abi_version()}, not {ABI_VERSION}")
    _libraries[path] = lib
    return lib


def _check(lib, status):
    if status:
        raise SolitonError(status, (lib.soliton_last_error() or b"").decode())


def sampling(temperature=0.0, top_p=1.0, top_k=0, seed=0):
    return Sampling(ctypes.sizeof(Sampling), temperature, top_p, top_k, seed)


class Bundle:
    """An open bundle; close it, or use it as a context manager."""

    def __init__(self, lib, handle, path):
        self.lib, self.handle, self.path = lib, handle, path

    def session(self, capacity=None, sampling_params=None, prefill="program", driver="autoregressive",
                drafter="bundle", depth=0):
        """A session at KV capacity `capacity` (the largest bucket by default), its programs sampling with
        `sampling_params` (a `sampling(...)`; greedy by default), prefilling by the prefill program ("program", the
        default), by decode steps ("decode") or by whichever the runtime's measured costs make faster for the prompt
        ("auto": faster for short prompts, but the route and so the logits depend on what the runtime measured
        before). `driver` is asked for by name: "autoregressive" (the default, one token a `decode`) or "speculative"
        (ABI 2: greedy steps by `speculate`, with the bundle's drafter or, `drafter="caller"`, the caller's drafts, at
        most `depth` a step, 0 for the runtime's default: 4 with a drafter that reads the text's KV caches, else
        3)."""
        params = sampling_params
        opts = SessionOpts(ctypes.sizeof(SessionOpts), capacity or 0,
                           ctypes.pointer(params) if params is not None else None, PREFILL[prefill], 0,
                           DRIVERS[driver], DRAFTERS[drafter], depth)
        handle = ctypes.c_void_p()
        _check(self.lib, self.lib.soliton_session_create(self.handle, ctypes.byref(opts), ctypes.byref(handle)))
        return Session(self.lib, handle, driver)

    def picture_rows(self, height, width):
        """The (rows, values a row) that a picture of `height` by `width` pixels takes in a prompt (ABI 4)."""
        n, d = ctypes.c_size_t(), ctypes.c_size_t()
        _check(self.lib, self.lib.soliton_picture_rows(self.handle, width, height, ctypes.byref(n), ctypes.byref(d)))
        return n.value, d.value

    def encode_picture(self, picture):
        """The rows (n, D), float32, of a picture (H, W, 3) of 8-bit red, green and blue, by the bundle's picture
        encoder, for `Session.prefill` (ABI 4). The first call loads the encoder."""
        picture = np.ascontiguousarray(picture)
        if picture.ndim != 3 or picture.shape[2] != 3 or picture.dtype != np.uint8:
            raise ValueError(f"a picture (H, W, 3) of uint8, not {picture.shape} of {picture.dtype}")
        height, width = picture.shape[:2]
        rows, n = np.empty(self.picture_rows(height, width), np.float32), ctypes.c_size_t()
        _check(self.lib, self.lib.soliton_encode_picture(
            self.handle, picture.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), width, height, 0,
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(rows), ctypes.byref(n)))
        return rows[:n.value]

    def close(self):
        if self.handle:
            self.lib.soliton_bundle_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Session:
    """A session on an open bundle, as the prototype's `Session`: `prefill`, `decode` (or, speculative, `speculate`),
    `generate`."""

    def __init__(self, lib, handle, driver="autoregressive"):
        self.lib, self.handle, self.driver = lib, handle, driver

    def prepare(self):
        _check(self.lib, self.lib.soliton_prepare(self.handle))

    def prefill(self, ids, rows=None):
        """The tokens `ids` into the states; `rows` (n, D) are the rows of its placeholder tokens, in order (ABI 4)."""
        ids = np.ascontiguousarray(ids, np.int32)
        tokens = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if rows is None:
            _check(self.lib, self.lib.soliton_prefill(self.handle, tokens, len(ids)))
            return
        rows = np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2:
            raise ValueError(f"rows of shape {rows.shape}, not (n, D)")
        given = rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _check(self.lib, self.lib.soliton_prefill_rows(self.handle, tokens, len(ids), given, *rows.shape))

    def prompt(self, ids, rows=None):
        """The whole prompt `ids` into the states: the token after it, whose step `logits` and `sample` then describe
        (ABI 5). `rows` as in `prefill`."""
        ids, out = np.ascontiguousarray(ids, np.int32), ctypes.c_int32()
        rows = np.zeros((0, 0), np.float32) if rows is None else np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2:
            raise ValueError(f"rows of shape {rows.shape}, not (n, D)")
        tokens = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        given = rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(rows) else None
        _check(self.lib, self.lib.soliton_prompt(self.handle, tokens, len(ids), given, *rows.shape, ctypes.byref(out)))
        return out.value

    def prompt_drafts(self, ids, drafts, rows=None, max_tokens=64):
        """`prompt` with the caller's `drafts` of the first tokens after `ids`, for a speculative session with either
        drafter (ABI 6): the drafts the verifier accepted and its token after them, at most `max_tokens` tokens. Those
        that do not fit beside the prompt's last token are left out."""
        ids, drafts = np.ascontiguousarray(ids, np.int32), np.ascontiguousarray(drafts, np.int32)
        out, n, p32 = np.zeros(max(1, int(max_tokens)), np.int32), ctypes.c_size_t(), ctypes.POINTER(ctypes.c_int32)
        rows = np.zeros((0, 0), np.float32) if rows is None else np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2:
            raise ValueError(f"rows of shape {rows.shape}, not (n, D)")
        given = rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(rows) else None
        _check(self.lib, self.lib.soliton_prompt_drafts(
            self.handle, ids.ctypes.data_as(p32), len(ids), given, *rows.shape,
            drafts.ctypes.data_as(p32) if len(drafts) else None, len(drafts), out.ctypes.data_as(p32), int(max_tokens),
            ctypes.byref(n)))
        return [int(t) for t in out[:n.value]]

    def decode(self, token):
        """One decode step of `token`: (logits (V,) float32, a copy; the next token)."""
        _check(self.lib, self.lib.soliton_decode(self.handle, int(token)))
        return self.logits(), self.sample()

    def speculate(self, token, drafts=None, logits=False, max_tokens=64):
        """One speculative step from `token`, the token at the session's position, with `drafts` (the caller's, for a
        session whose drafter is the caller's; None with the bundle's drafter): the drafts the verifier accepted and
        its token after them, at most `max_tokens` tokens (the step verifies at most `max_tokens` - 1 drafts); with
        `logits`, also the rows (n, V) float32 they were chosen from, a copy."""
        given = np.ascontiguousarray(drafts if drafts is not None else [], np.int32)
        out = np.zeros(max(1, int(max_tokens)), np.int32)
        n = ctypes.c_size_t()
        p32 = ctypes.POINTER(ctypes.c_int32)
        _check(self.lib, self.lib.soliton_speculate(self.handle, int(token),
                                                    given.ctypes.data_as(p32) if len(given) else None, len(given),
                                                    out.ctypes.data_as(p32), int(max_tokens), ctypes.byref(n)))
        tokens = [int(t) for t in out[:n.value]]
        return (tokens, self.logits().reshape(len(tokens), -1)) if logits else tokens

    def stop_tokens(self, ids):
        """The tokens a speculative session's steps end at from now on (none by default), in place of any set before:
        a step emits one last, and the drafts after it are rolled back, so the states are plain decode's to it."""
        ids = np.ascontiguousarray(sorted(ids), np.int32)
        _check(self.lib, self.lib.soliton_stop_tokens(
            self.handle, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(ids) else None, len(ids)))

    def logits(self):
        """The last step's logits, a copy: (V,) after a decode step, the speculative rows one after another after a
        speculative step."""
        pointer, n = ctypes.POINTER(ctypes.c_float)(), ctypes.c_size_t()
        _check(self.lib, self.lib.soliton_logits(self.handle, ctypes.byref(pointer), ctypes.byref(n)))
        return np.ctypeslib.as_array(pointer, (n.value,)).copy()

    def sample(self, params=None):
        """The program's sampled token (`params` None), or a draw from the last logits with `params`."""
        token = ctypes.c_int32()
        _check(self.lib, self.lib.soliton_sample(self.handle, ctypes.byref(params) if params is not None else None,
                                                 ctypes.byref(token)))
        return token.value

    def reset(self):
        _check(self.lib, self.lib.soliton_reset(self.handle))

    def rewind(self, position):
        """Forget every token from `position` on: the session goes on from its first `position` tokens (ABI 6)."""
        _check(self.lib, self.lib.soliton_rewind(self.handle, position))

    def can_rewind(self):
        """Whether `rewind` takes this session back: where its states, and its drafter's, are such as go back."""
        out = ctypes.c_uint32()
        _check(self.lib, self.lib.soliton_can_rewind(self.handle, ctypes.byref(out)))
        return bool(out.value)

    def stats(self):
        """The session's diagnostics: the fields the library wrote (an older library of the same ABI writes fewer)."""
        out = StepStats(ctypes.sizeof(StepStats))
        _check(self.lib, self.lib.soliton_stats(self.handle, ctypes.byref(out)))
        return written(out)

    @property
    def position(self):
        return self.stats()["position"]

    def generate(self, prompt, max_tokens, stop=(), drafts=None, keep_logits=True):
        """The prompt prefilled but its last token, which decode (or, speculative, each step) takes and continues
        from: ([tokens], [logits]), up to `max_tokens` tokens or a token of `stop`, kept last; without `keep_logits`
        the logits are not copied out (an empty list). A speculative session's drafts are its bundle drafter's or, for a
        caller's drafter, `drafts(tokens so far)`'s, and no step emits past `max_tokens`; `stop` becomes its stop
        tokens (`stop_tokens`), so the step that emits one ends at it and the states hold nothing past it."""
        if not prompt:
            raise SolitonError(1, "an empty prompt")
        if self.driver == "speculative":
            self.stop_tokens(stop)
        self.prefill(list(prompt[:-1]))
        token, tokens, logits = prompt[-1], [], []
        while len(tokens) < max_tokens:
            if self.driver == "speculative":
                out = self.speculate(token, drafts(tokens) if drafts else None, logits=keep_logits,
                                     max_tokens=max_tokens - len(tokens))
                emitted, rows = out if keep_logits else (out, [None] * len(out))
            elif keep_logits:
                row, emitted = self.decode(token)
                emitted, rows = [emitted], [row]
            else:
                _check(self.lib, self.lib.soliton_decode(self.handle, int(token)))
                emitted, rows = [self.sample()], [None]
            for t, row in zip(emitted, rows, strict=True):
                tokens.append(t)
                if keep_logits:
                    logits.append(row)
                if t in stop or len(tokens) == max_tokens:
                    return tokens, logits
            token = emitted[-1]
        return tokens, logits

    def close(self):
        if self.handle:
            self.lib.soliton_session_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open(path, units="cpu_and_ne", verify_hash=False, component="text", kv_buffers="surface",  # noqa: A001
         loading="ahead", load_window=0, load_threads=0, resident="verify", lib=None):
    """The bundle at `path` on `units` ("cpu_and_ne" or "cpu_only"), its sessions' KV caches on IOSurface-backed
    buffers ("surface", the default) or page-aligned host memory ("host"), its functions loaded ahead of a run's calls
    on background threads ("ahead", the default: at most `load_window` on-demand functions held at once and
    `load_threads` loads in flight, 0 for the library's defaults of 2 and 4) or as a run calls them ("on_call"); its
    speculative sessions holding the verify program's functions and their drafter's between steps ("verify", the
    default) or the decode program's too ("verify_decode", a prompt's last token then going through decode unless the
    caller's drafts go beside it), or every session holding each function it has loaded until the bundle closes
    ("all"). A library older than an option ignores it (the C ABI's appended fields), and one older than "all" refuses
    that."""
    lib = library(lib)
    opts = OpenOpts(ctypes.sizeof(OpenOpts), UNITS[units], int(verify_hash), KV_BUFFERS[kv_buffers], component.encode(),
                    LOADING[loading], load_window, load_threads, 0, RESIDENT[resident])
    handle = ctypes.c_void_p()
    _check(lib, lib.soliton_bundle_open(str(path).encode(), ctypes.byref(opts), ctypes.byref(handle)))
    return Bundle(lib, handle, path)
