"""Parity metrics (kb/evaluation/numerical-parity.md): per teacher-forced position against the reference's
log-probabilities, and per boundary tensor against the reference's hidden states, computed in float64.

A position's reference distribution is its stored fp16 log-probabilities, renormalized. KL is KL(P_ref || P_bundle)
[S:llamacpp-perplexity]. The reference's top-1 and runner-up, and the margin between them, come from its fp32
log-probabilities where the entry stores them (`top2`), since fp16 resolves log-probabilities only to about 1e-3 near
-1 and 2e-3 near -3; an entry without them (M0's) gives them from the fp16 values. Top-1 agrees when the argmaxes are
equal; a disagreement is a near-tie, logged and not failed, only when the bundle picks the reference's runner-up and
the reference's margin is under NEAR_TIE. Δp is p_ref(t) − p_bundle(t) for the token t that follows the position in
the text (the reference's top-1 at a text's last position); the report carries its mean and largest magnitudes. PSNR
is 10·log10(max|b|² / MSE(a, b)) with b the reference, PSNR_CAP when the error is zero and -PSNR_CAP when b is all
zero but a is not. Logits with a NaN
or Inf never pass: their positions count as disagreements and their routes as failed.
"""
import math

import numpy as np

NEAR_TIE = 1e-3
TOP_K = 5
PSNR_CAP = 999.0


def log_softmax(logits):
    z = np.asarray(logits, np.float64).reshape(-1)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def top(values, k):
    """The indices of the k largest values (in no order); all of them when there are no more than k."""
    k = min(k, values.size)
    return np.argpartition(-values, k - 1)[:k]


def top_two(values):
    """The indices of the largest and second-largest values, and the gap between them."""
    first = int(np.argmax(values))
    rest = np.asarray(values, np.float64).copy()
    rest[first] = -np.inf
    second = int(np.argmax(rest))
    return first, second, float(values[first] - values[second])


def position(logits, ref16, correct=None, ref_top=None):
    """One position's metrics: the bundle's logits (V,) against the reference's fp16 log-probabilities (V,); `correct`
    is the text's next token (None: the reference's top-1); `ref_top` the reference's (top-1, runner-up, margin) from
    its fp32 log-probabilities, if the entry has them."""
    finite = bool(np.isfinite(logits).all())
    p = np.exp(np.asarray(ref16, np.float64))
    p /= p.sum()
    lr = np.log(np.maximum(p, 1e-300))
    first, second, margin = ref_top if ref_top is not None else top_two(lr)
    if not finite:
        return {"kl": None, "top1_ref": int(first), "top1": None, "margin": float(margin), "near_tie": False,
                "top5": 0.0, "delta_p": None, "finite": False}
    lp = log_softmax(logits)
    chosen = int(np.argmax(lp))
    t = int(first) if correct is None else int(correct)
    overlap = len(set(top(lr, TOP_K).tolist()) & set(top(lp, TOP_K).tolist())) / TOP_K
    return {"kl": max(float(np.sum(p * (lr - lp))), 0.0), "top1_ref": int(first), "top1": chosen,
            "margin": float(margin), "near_tie": chosen != first and chosen == second and margin < NEAR_TIE,
            "top5": overlap, "delta_p": float(p[t] - np.exp(lp[t])), "finite": True}


def routes(a, b):
    """Two routes' logits for one position compared: KL(P_a || P_b), whether their argmaxes agree, and a's margin
    between its top two log-probabilities. A route with a NaN or Inf has no KL (None) and is not `finite`."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"kl": None, "agree": False, "margin": None, "finite": False}
    la, lb = log_softmax(a), log_softmax(b)
    first, _, margin = top_two(la)
    return {"kl": max(float(np.sum(np.exp(la) * (la - lb))), 0.0), "agree": first == int(np.argmax(lb)),
            "margin": margin, "finite": True}


def divergence(a, b):
    """The first index at which token streams a and b differ (None if they are identical)."""
    found = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    return found if found is not None or len(a) == len(b) else min(len(a), len(b))


def distribution(values):
    v = np.asarray(values, np.float64)
    return {"mean": float(v.mean()), "p50": float(np.quantile(v, 0.5)), "p90": float(np.quantile(v, 0.9)),
            "p99": float(np.quantile(v, 0.99)), "p99_9": float(np.quantile(v, 0.999))}


def summary(rows):
    """The logit metrics over positions (rows from `position`): the KL distribution, raw top-1 agreement, top-1 with
    near-tie disagreements exempt, near-tie disagreements, top-5 overlap, |Δp| mean and largest, non-finite
    positions. A non-finite position counts as a top-1 disagreement and is left out of the KL distribution."""
    if not rows:
        raise ValueError("no positions")
    finite = [r for r in rows if r["finite"]]
    misses = [r for r in rows if r["top1"] != r["top1_ref"]]
    near = [r for r in misses if r["near_tie"]]
    dp = np.abs([r["delta_p"] for r in finite]) if finite else np.zeros(1)
    return {"positions": len(rows), "kl": distribution([r["kl"] for r in finite] or [0.0]),
            "kl_max": max((r["kl"] for r in finite), default=0.0),
            "top1": 1 - len(misses) / len(rows), "top1_exempt": 1 - (len(misses) - len(near)) / len(rows),
            "near_ties": len(near), "top5_overlap": float(np.mean([r["top5"] for r in rows])),
            "delta_p": {"mean": float(dp.mean()), "max": float(dp.max())}, "nonfinite": len(rows) - len(finite)}


def tensor(a, b):
    """Per-position metrics of the bundle's tensor `a` against the reference's `b`, both (positions, D): cosine,
    PSNR in dB and largest absolute error, each an array over positions."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        dot = (a * b).sum(-1)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.where(norms > 0, dot / np.where(norms > 0, norms, 1), np.where((a == b).all(-1), 1.0, 0.0))
    mse = ((a - b) ** 2).mean(-1)
    peak = np.abs(b).max(-1) ** 2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):    # a non-finite a: -inf, clipped below
        ratio = np.where((mse > 0) & (peak > 0), peak / np.where(mse > 0, mse, 1), 1.0)
        psnr = np.where(mse > 0, np.where(peak > 0, 10 * np.log10(ratio), -PSNR_CAP), PSNR_CAP)
    return {"cosine": cosine, "psnr_db": np.clip(psnr, -PSNR_CAP, PSNR_CAP), "max_abs_error": np.abs(a - b).max(-1)}


def boundary(name, a, b):
    """A boundary's report entry over its positions: the worst position's cosine and PSNR, the largest error."""
    m = tensor(a, b)
    if not (np.isfinite(a).all() and np.isfinite(m["cosine"]).all()):
        return {"name": name, "cosine": -1.0, "psnr_db": -PSNR_CAP, "max_abs_error": PSNR_CAP, "finite": False}
    return {"name": name, "cosine": float(np.clip(m["cosine"].min(), -1, 1)), "psnr_db": float(m["psnr_db"].min()),
            "max_abs_error": float(m["max_abs_error"].max()), "finite": True}


def json_safe(value):
    """`value` with every NaN or Inf replaced by None and NumPy scalars by Python's, so that it serializes as JSON."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
