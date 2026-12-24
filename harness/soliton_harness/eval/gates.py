"""The gates `soliton eval` judges a bundle by: the initial values of 15-evaluation.md, kb/evaluation/
numerical-parity.md and kb/evaluation/generation-oracles.md, all [H]. They are calibrated on the M1 ladder and then
frozen into task contracts by a decision record; implementers never change them (tools/check_trust_policy.py).

A bundle's gates follow its fidelity mode (its manifest's `fidelity.mode`):
- same weights (`exact`, `fp16`): mean KL ≤ 1e-3 and top-1 ≥ 99% with near-tie disagreements exempt, against the
  same checkpoint in reference mode; every boundary's worst-position cosine ≥ 0.9995 and PSNR ≥ 40 dB (the
  numerical-parity page's budget for a Neural Engine function against MLX in fp16); in every long-context band the
  same logit gates; every oracle passes.
- native encodings (`lut4-g8`, `lut4-g16`, `lut4-g32`, `int8-pc`, `mixed`; M2): mean KL ≤ 0.05 against the
  same-weights model; top-1 reported; the oracles that compare token for token with the same-weights model (greedy
  pins, teacher-forced top-1) reported, not gated.
- every mode: no NaN or Inf in any logits or boundary.

The modes are named one by one: a mode that is neither a same-weights nor a native one here has no gates, and judging
it is an error (UnknownMode), never the native gates by default. A gate the mode requires that was not evaluated (the
boundary gates of a run with --boundary-positions 0) is still listed, marked `evaluated: false`, and never passes.
"""
SAME_WEIGHTS = frozenset({"exact", "fp16"})
NATIVE = frozenset({"lut4-g8", "lut4-g16", "lut4-g32", "int8-pc", "mixed"})   # what lowering and packaging make
MODES = SAME_WEIGHTS | NATIVE

KL_MEAN = {"same": 1e-3, "native": 0.05}
TOP1 = 0.99                    # same weights; near-ties (reference margin < metrics.NEAR_TIE) exempt
BOUNDARY_COSINE = 0.9995       # same weights; the worst position of every boundary
BOUNDARY_PSNR_DB = 40.0        # same weights; the worst position of every boundary

# Oracles (generation-oracles.md)
PINS_EXACT = 0.9               # share of pins identical over their 32 tokens
PINS_EARLIEST = 8              # every other pin's first divergence at this token index or later
SENTINEL_ECHO = 0.9            # share of sentinels echoed exactly
KNOWN_ANSWERS = 0.75           # share of known answers given
SEAM_KL = 1e-2                 # KL between two routes' next-token distributions at a seam (the fp16 budget)


class UnknownMode(ValueError):
    """A fidelity mode that has no gates."""


def kind(mode):
    """`same` or `native`: which gates fidelity mode `mode` is judged by; a mode that is neither is an error."""
    if mode in SAME_WEIGHTS:
        return "same"
    if mode in NATIVE:
        return "native"
    raise UnknownMode(f"fidelity mode {mode!r} has no gates (the modes that have: {', '.join(sorted(MODES))})")


def not_evaluated(name, op, threshold):
    """The report entry of a gate the bundle's mode requires that was not evaluated: it has no value, says so
    (`evaluated: false`) and does not pass, so a report that skipped it cannot say passed."""
    return {"name": name, "op": op, "threshold": threshold, "value": None, "passed": False, "evaluated": False}


def gate(name, op, threshold, value):
    """A gate's report entry; a missing value (None) fails."""
    if value is None:
        passed = False
    elif op == "<=":
        passed = value <= threshold
    elif op == ">=":
        passed = value >= threshold
    else:
        passed = value == threshold
    return {"name": name, "op": op, "threshold": threshold, "value": value, "passed": bool(passed)}


def logits(mode, summary, prefix=""):
    """The logit gates of a parity or band summary (metrics.summary)."""
    out = [gate(f"{prefix}logits.nonfinite", "==", 0, summary["nonfinite"]),
           gate(f"{prefix}logits.kl.mean", "<=", KL_MEAN[kind(mode)], summary["kl"]["mean"])]
    if kind(mode) == "same":
        out.append(gate(f"{prefix}logits.top1", ">=", TOP1, summary["top1_exempt"]))
    return out


def boundaries(mode, entries):
    """The boundary gates: every boundary finite, and for same weights the worst cosine and PSNR over all
    boundaries. Without entries (no boundary was measured) the mode's boundary gates are listed as not evaluated."""
    same = kind(mode) == "same"
    if not entries:
        out = [not_evaluated("boundaries.nonfinite", "==", 0)]
        if same:
            out += [not_evaluated("boundaries.cosine.min", ">=", BOUNDARY_COSINE),
                    not_evaluated("boundaries.psnr_db.min", ">=", BOUNDARY_PSNR_DB)]
        return out
    out = [gate("boundaries.nonfinite", "==", 0, sum(not e["finite"] for e in entries))]
    if same:
        out.append(gate("boundaries.cosine.min", ">=", BOUNDARY_COSINE, min(e["cosine"] for e in entries)))
        out.append(gate("boundaries.psnr_db.min", ">=", BOUNDARY_PSNR_DB, min(e["psnr_db"] for e in entries)))
    return out


def oracle_gated(mode, name):
    """Whether oracle `name` counts toward a bundle's verdict in its fidelity mode."""
    return kind(mode) == "same" or name not in ("greedy_pins", "teacher_forced_top1")
