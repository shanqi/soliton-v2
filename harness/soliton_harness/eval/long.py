"""`soliton eval long`: teacher-forced KL and top-1 in position bands up to the largest bucket (15-evaluation.md).

The bands double from FIRST_BAND up to `--max-position` (by default the bundle's largest KV bucket): [0, 512),
[512, 1024), [1024, 2048), … Each document of the dataset (long-v1) goes once through a fresh session: the tokens up
to each band's evaluated positions prefilled, the last `--positions` / documents positions of the band decoded
teacher-forced, then on to the next band. DeltaNet error accumulates over the whole sequence, so error that is
invisible at 512 tokens can grow later (07-linear-attention.md): the logit gates must hold in every band.
"""
from . import gates, metrics, parity, refs

DATASET = "long-v1"
POSITIONS = 512
FIRST_BAND = 512


def bands(max_position):
    """The position bands up to `max_position`: [0, 512), [512, 1024), … and a last band ending at max_position."""
    edges, end = [], FIRST_BAND
    while end < max_position:
        edges.append(end)
        end *= 2
    edges.append(max_position)
    return [(edges[k - 1] if k else 0, edges[k]) for k in range(len(edges))]


def reference_job(bundle, dataset_name=DATASET, positions=None, max_position=None):
    """The dataset and protocol of the bundle's long-context reference."""
    capacity = bundle.capacity
    max_position = capacity if max_position is None else max_position
    if not max_position or max_position < 1:
        raise refs.RefsError("name the largest position with --max-position (at least 1; a bundle without a KV bucket "
                             "has no default)")
    if capacity and max_position > capacity:
        raise refs.RefsError(f"--max-position {max_position} passes the bundle's largest KV bucket {capacity}")
    data = refs.document_dataset(dataset_name)
    each = parity.per_text(data, POSITIONS if positions is None else positions)
    found = bands(max_position)
    if each > min(e - s for s, e in found):
        raise refs.RefsError(f"{each} positions per document do not fit the narrowest band of {found}")
    return data, refs.band_protocol(found, each)


def measure(bundle, entries, run, options, log=print):
    """The long section (KL and top-1 per band), each band's logit gates and the samples."""
    (entry,) = entries
    rows = parity.logit_rows(entry, run, log, label="long")   # every decode step is an evaluated position
    out, gate_list, summaries = [], [], []
    for start, end in entry.meta["protocol"]["teacher_forced"]["bands"]:
        summary = metrics.summary([r for r in rows if start <= r["position"] < end])
        summaries.append({"start": start, "end": end, **summary})
        out.append({"start": start, "end": end, "positions": summary["positions"], "kl_mean": summary["kl"]["mean"],
                    "top1": summary["top1"]})
        gate_list += gates.logits(bundle.mode, summary, prefix=f"band_{start}_{end}.")
        log(f"  band [{start}, {end}): mean KL {summary['kl']['mean']:.3g} (p99.9 {summary['kl']['p99_9']:.3g}), "
            f"top-1 {summary['top1']:.4f}, near-ties {summary['near_ties']}")
    first, last = out[0]["kl_mean"], out[-1]["kl_mean"]
    growth = last / first if first > 0 else None
    log(f"  error growth: last band's mean KL / first band's = {growth:.3g}" if growth is not None else
        "  error growth: the first band's mean KL is 0")
    return {"bands": out}, gate_list, {"bands": summaries, "positions": rows, "kl_growth": growth}
