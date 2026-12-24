"""A bundle under evaluation, run through a runtime: its sessions prefill and decode token ids.

- `swift` (the default): the Swift runtime through its C ABI (soliton_runtime.binding), the runtime that ships.
- `prototype`: the Python prototype runtime (soliton_runtime.prototype), which alone can hand back the hidden states
  that leave each segment of a decode step (`capture`). Both run the bundle's own functions and step programs, and
  their logits are the same bit for bit (tests/runtime/test_binding.py; EXP-0043 and EXP-0045 on the 27B).

A run never forks a timed path: every tool the memory guard reads is spawned by posix_spawn (hardware.py). The guard
(EXP-0036's, as `soliton bench` keeps it) is read after each prefill and at most once a second while decoding, and
stops the evaluation at critical memory pressure three readings in a row, at more than 6 GB of swap growth, or at
more than 22.5 GB wired.
"""
import dataclasses
import json
import pathlib
import time

import numpy as np

from .. import bench, hardware
from . import gates

RUNTIMES = ("swift", "prototype")
UNITS = ("cpu_and_ne", "cpu_only")


class RunError(RuntimeError):
    """A bundle that could not be run as asked."""


class GuardStop(RunError):
    """The memory guard stopped the evaluation."""


def fidelity_mode(manifest):
    """A bundle's fidelity mode, which picks its gates (gates.py): the manifest must name one that has gates. A missing
    mode is not taken for `exact`, and an unknown one is not judged at all (RunError)."""
    mode = manifest.get("fidelity", {}).get("mode")
    if mode is None:
        raise RunError("the bundle's manifest names no fidelity mode (fidelity.mode), so no gates apply to it")
    if mode not in gates.MODES:
        raise RunError(f"the bundle's fidelity mode {mode!r} has no gates (the modes that have: "
                       f"{', '.join(sorted(gates.MODES))})")
    return mode


@dataclasses.dataclass
class Bundle:
    """What the evaluation reads from a bundle's manifest."""
    path: pathlib.Path
    manifest: dict
    component: dict
    _tokenizer: object = None

    @classmethod
    def read(cls, path):
        from soliton_runtime import bundle as bundles

        try:
            found = bundles.Bundle(path)
            component = found.component("text")
        except bundles.BundleError as exc:
            raise RunError(str(exc)) from None
        fidelity_mode(found.manifest)     # a bundle whose mode has no gates is refused before anything is built or run
        return cls(pathlib.Path(path), found.manifest, component)

    @property
    def content_hash(self):
        return self.manifest["content_hash"]

    @property
    def mode(self):
        return fidelity_mode(self.manifest)

    @property
    def buckets(self):
        return sorted({b for s in self.component["states"] if s["kind"] == "kv" for b in s.get("buckets", [])})

    @property
    def capacity(self):
        return self.buckets[-1] if self.buckets else None

    @property
    def vocab(self):
        return int(self.component["dims"]["vocab"])

    def tokenizer(self):
        """The bundle's tokenizer (its `tokenizer/` folder), through mlx-lm."""
        if self._tokenizer is None:
            from mlx_lm.tokenizer_utils import load

            self._tokenizer = load(self.path / "tokenizer")
        return self._tokenizer

    def stop_ids(self):
        """The ids generation stops at: the manifest's end-of-text ids and the tokenizer's."""
        return set(self.manifest.get("eos_token_ids", [])) | set(getattr(self.tokenizer(), "eos_token_ids", ()) or ())


class Guard:
    """EXP-0036's memory guard (bench.MemoryGuard) read in this process: after loads and prefills always, otherwise
    at most once every `interval_s`."""

    def __init__(self, readings=hardware, interval_s=1.0, clock=time.monotonic):
        self.guard, self.interval_s, self.clock, self.last = bench.MemoryGuard(readings), interval_s, clock, None
        self.peak_wired = self.guard.baseline()

    def check(self, where, force=False):
        now = self.clock()
        if not force and self.last is not None and now - self.last < self.interval_s:
            return
        self.last = now
        reason = self.guard.check()
        self.peak_wired = self.guard.run_peak
        if reason:
            raise GuardStop(f"{reason} ({where}); the evaluation stopped")


def runtime_errors():
    """The errors a runtime raises for a bundle it cannot run as asked: the C ABI's statuses, the prototype's
    refusals, and Core ML's failures as coremltools raises them."""
    from soliton_runtime import binding
    from soliton_runtime import bundle as bundles

    return binding.SolitonError, bundles.BundleError, RuntimeError


class Session:
    """One session on a runner: `prefill(ids)`, `decode(token)` -> (logits (V,) float32, the program's next token),
    `reset()`; with the prototype, `capture` turns on the hidden states of each decode step (`taken()`). A runtime's
    refusal (a full KV cache, a failed call) is a RunError. Each decode step whose logits hold a NaN or Inf is counted
    on the runner (`nonfinite`). The Swift runtime resets a session in place (`soliton_reset`); the prototype has no
    reset, so its `reset()` opens a new session, which cannot show a reset that keeps state."""

    def __init__(self, runner, prefill="program", sampling=None):
        self.runner, self.route, self.sampling = runner, prefill, sampling
        self.native, self.position = self.call(runner.open_session, prefill, sampling), 0
        self.capture = False

    def call(self, function, *args):
        try:
            return function(*args)
        except runtime_errors() as exc:
            raise RunError(f"the {self.runner.runtime} runtime: {exc}") from None

    def prefill(self, ids):
        ids = [int(t) for t in ids]
        if ids:
            self.call(self.native.prefill, ids)
            self.position += len(ids)
            self.runner.check(f"a prefill to position {self.position}", force=True)

    def decode(self, token):
        logits, token_out = self.call(self.native.decode, int(token))
        logits = np.asarray(logits, np.float32).reshape(-1)
        self.position += 1
        if not np.isfinite(logits).all():
            self.runner.nonfinite = getattr(self.runner, "nonfinite", 0) + 1
        self.runner.check(f"a decode step at position {self.position}")
        return logits, int(token_out)

    def prefilled_by_decode(self):
        """How many prompt tokens the Swift runtime prefilled by decode steps in this session (its `stats`), or None
        where the runtime does not count them (the prototype, whose decode route has no prefill program at all)."""
        if self.runner.runtime != "swift":
            return None
        return self.call(self.native.stats).get("prefill_decode_tokens")

    def taken(self):
        """The hidden states the segments handed on since the last call: (steps, segments, D) float32."""
        if not hasattr(self.native, "hidden"):
            raise RunError("only the prototype runtime hands back hidden states")
        hidden, self.native.hidden = self.native.hidden, []
        return np.asarray(hidden, np.float32)

    @property
    def capture(self):
        return getattr(self.native, "capture", False)

    @capture.setter
    def capture(self, on):
        if hasattr(self.native, "capture"):
            self.native.capture = on
        elif on:
            raise RunError("only the prototype runtime hands back hidden states")

    def reset(self):
        """The session as a new one (and its sampler's stream from its seed)."""
        if self.runner.runtime == "swift":
            self.call(self.native.reset)
        else:
            self.native = self.call(self.runner.open_session, self.route, self.sampling)
        self.position = 0

    def close(self):
        close = getattr(self.native, "close", None)
        if close:
            close()


def _prototype_session_class():
    from soliton_runtime import prototype

    class Tapped(prototype.Session):
        """A prototype session that keeps, while `capture` is on, each decode step's outputs of role `hidden_out`."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.capture, self.hidden, self.step = False, [], []

        def predict(self, step, bindings):
            out = super().predict(step, bindings)
            if self.capture:
                roles = {o["name"]: o.get("role") for o in self.runtime.functions[step["function"]]["outputs"]}
                for port, b in step["out"].items():
                    if roles.get(port) == "hidden_out":
                        self.step.append(np.asarray(out[b], np.float32).reshape(-1))
            return out

        def decode(self, token):
            self.step = []
            result = super().decode(token)
            if self.capture:
                self.hidden.append(np.stack(self.step))
            return result

    return Tapped


class Runner:
    """A bundle opened through `runtime` on `units`; `session()` makes sessions. Close it, or use it as a context
    manager."""

    def __init__(self, bundle, runtime="swift", units="cpu_and_ne", guard=None, verify_hash=True):
        if runtime not in RUNTIMES or units not in UNITS:
            raise RunError(f"runtime {runtime} on {units}: not one of {RUNTIMES} on {UNITS}")
        self.bundle, self.runtime, self.units, self.guard, self.nonfinite = bundle, runtime, units, guard, 0
        if runtime == "swift":
            from soliton_runtime import binding

            try:
                self.handle = binding.open(bundle.path, units=units, verify_hash=verify_hash)
            except (binding.SolitonError, OSError) as exc:
                raise RunError(f"the Swift runtime cannot open {bundle.path}: {exc}") from None
        else:
            from soliton_runtime import bundle as bundles
            from soliton_runtime import prototype

            if verify_hash and bundles.content_hash(bundle.path) != bundle.content_hash:
                raise RunError(f"{bundle.path}: its files do not match its content hash")
            try:
                self.handle = prototype.Runtime(bundle.path, units)
            except bundles.BundleError as exc:
                raise RunError(str(exc)) from None
            self.session_class = _prototype_session_class()
        try:
            self.check("the bundle opened", force=True)
        except GuardStop:
            self.close()                       # a stop at the open lets go of the bundle at once
            raise

    def check(self, where, force=False):
        if self.guard is not None:
            self.guard.check(where, force)

    def open_session(self, prefill="program", sampling=None):
        """The runtime's own session, prefilling by the prefill program ("program") or by decode steps ("decode");
        `sampling` is None (greedy) or (temperature, top_p, top_k, seed)."""
        if self.runtime == "swift":
            from soliton_runtime import binding

            params = binding.sampling(*sampling) if sampling else None
            return self.handle.session(sampling_params=params, prefill=prefill)
        from soliton_runtime import prototype

        sampler = prototype.sampler(*sampling) if sampling else prototype.greedy
        session = self.session_class(self.handle, sampler=sampler)
        if prefill == "decode":
            session.programs = {k: v for k, v in session.programs.items() if not k.startswith("prefill")}
        return session

    def session(self, prefill="program", sampling=None):
        return Session(self, prefill, sampling)

    def close(self):
        if self.runtime == "swift" and self.handle is not None:
            self.handle.close()
        self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def teacher_forced(session, tokens, ranges, on_position, on_hidden=None, hidden_positions=0):
    """Text `tokens` through `session` from its start: the tokens before each range [start, end) prefilled, the
    range's positions decoded teacher-forced; `on_position(p, logits)` for each evaluated position p, whose logits
    predict token p + 1. With `on_hidden`, the first `hidden_positions` evaluated positions are decoded with `capture`
    on and `on_hidden(positions, hidden (n, segments, D))` follows. Returns the token the last step drew."""
    at, count, kept, drawn = 0, 0, [], None
    for start, end in ranges:
        session.capture = False
        session.prefill(tokens[at:start])
        for p in range(start, end):
            capture = on_hidden is not None and count < hidden_positions
            session.capture = capture
            logits, drawn = session.decode(tokens[p])
            if capture:
                kept.append(p)
            on_position(p, logits)
            count += 1
        at = end
    session.capture = False
    if on_hidden is not None and kept:
        on_hidden(kept, session.taken())
    return drawn


def generate(session, prompt, count, stop=(), keep_logits=False):
    """A greedy (or the session's sampled) continuation of `prompt`: the prompt prefilled but its last token, which
    decode takes and continues from, for `count` tokens or until a stop id; returns (tokens, logits or None)."""
    session.prefill(prompt[:-1])
    token, out, rows = prompt[-1], [], []
    for _ in range(count):
        logits, token = session.decode(token)
        out.append(token)
        if keep_logits:
            rows.append(logits)
        if token in stop:
            break
    return out, (rows if keep_logits else None)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
