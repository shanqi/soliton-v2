"""`soliton eval parity`: a bundle's teacher-forced logits and boundary activations against its reference.

Logits: each text of the dataset (by default parity-v1's eight documents, 2,048 positions: 256 after each document's
own prefill) goes through a fresh session of the runtime (the Swift runtime by default). The tokens before the
evaluated positions are prefilled by the bundle's prefill program; the evaluated positions are decoded
teacher-forced, and each position's logits are measured against the reference's log-probabilities
(metrics.position). Boundaries: the first `--boundary-positions` evaluated positions of each text are decoded again
through the prototype runtime, and the hidden state each segment hands on is measured against the reference's hidden
state leaving the same layer.

`--positions` counts positions over the whole dataset, spread evenly over its texts; on a prompt set (v1) the
positions are each prompt's last, as M0's references hold them: `--dataset v1 --positions 256 --boundary-positions 0`
reads M0's entry (boundaries make another protocol, so another entry).
"""
import numpy as np

from . import documents, gates, metrics, refs, runner

DATASET = "parity-v1"
POSITIONS = 2048
BOUNDARY_POSITIONS = 64
M0_POSITIONS = 32


def default_positions(data):
    return POSITIONS if data.name in documents.DOCUMENT_SETS else M0_POSITIONS * len(data.items)


def per_text(data, positions):
    if positions < 1 or positions % len(data.items):
        raise refs.RefsError(f"{positions} positions do not spread evenly over the {len(data.items)} texts of "
                             f"{data.name}")
    return positions // len(data.items)


def reference_job(bundle, dataset_name=DATASET, positions=None, boundary_positions=BOUNDARY_POSITIONS):
    """The dataset and protocol of the bundle's parity reference: a document set with prefill lengths, or a prompt
    set of raw texts."""
    data = refs.dataset(dataset_name)
    documents_spec = documents.DOCUMENT_SETS.get(data.name)
    if documents_spec is not None and "prefill" not in documents_spec:
        raise refs.RefsError(f"{data.name} is not a parity set: it has no prefill lengths (it is for `soliton eval "
                             "long`)")
    if documents_spec is None and not all(isinstance(item, str) for item in data.items):
        raise refs.RefsError(f"{data.name} is not a parity set: its prompts are not all raw text")
    each = per_text(data, default_positions(data) if positions is None else positions)
    layers = refs.boundary_layers(bundle.component) if boundary_positions else None
    if boundary_positions and not layers:
        raise refs.RefsError("the bundle's segments cannot be placed at layers; run with --boundary-positions 0")
    spec = refs.boundary_spec(layers, min(boundary_positions, each)) if layers else None
    if data.name in documents.DOCUMENT_SETS:
        return data, refs.document_protocol(documents.DOCUMENT_SETS[data.name]["prefill"], each, spec)
    if spec is None:
        return data, refs.protocol(each)                    # M0's protocol, so M0's entries are read again
    return data, refs.protocol(each) | {"boundaries": spec, "top2": "float32"}


def logit_rows(entry, run, log=print, label="parity", continuations=None):
    """Every evaluated position of the entry's texts, each text through a fresh session of `run`: per-position
    metrics, with the text and position. With a list `continuations` and an entry whose texts carry the reference's
    greedy continuation (a prompt set), the session goes on greedily from the token its last teacher-forced step
    drew, as long as the reference's continuation, and each text's first divergence is appended to the list."""
    lp, rows, tops = entry.logprobs(), [], entry.top2()
    for i, text in enumerate(entry.meta["prompts"]):
        tokens, ranges = text["tokens"], entry.ranges(i)
        index = {p: k for k, p in enumerate(p for s, e in ranges for p in range(s, e))}
        mine = []

        def on_position(p, logits, i=i, tokens=tokens, index=index, mine=mine):
            following = tokens[p + 1] if p + 1 < len(tokens) else None
            k = index[p]
            ref_top = None if tops is None else (int(tops[0][i, k, 0]), int(tops[0][i, k, 1]), float(tops[1][i, k]))
            mine.append({"text": i, "position": p, **metrics.position(logits, lp[i, k], following, ref_top)})

        session = run.session()
        try:
            token = runner.teacher_forced(session, tokens, ranges, on_position)
            if continuations is not None and "continuation" in text:
                ours = [token]
                while len(ours) < len(text["continuation"]):
                    _, token = session.decode(token)
                    ours.append(token)
                continuations.append({"text": i, "tokens": ours,
                                      "first_divergence": metrics.divergence(ours, text["continuation"])})
        finally:
            session.close()
        rows += mine
        s = metrics.summary(mine)
        log(f"  {label} text {i}: {len(tokens)} tokens, {len(mine)} positions: mean KL {s['kl']['mean']:.3g} (max "
            f"{s['kl_max']:.3g}), top-1 {s['top1']:.4f}, near-ties {s['near_ties']}")
    return rows


def boundary_entries(bundle, entry, units, guard, log=print):
    """Through the prototype runtime, the hidden state each segment hands on at the entry's boundary positions of
    each text, against the reference's: the report's boundary entries and the per-position cosines."""
    reference_hidden = entry.boundaries()
    if reference_hidden is None:
        return [], None
    found = refs.segments(bundle.component)
    if not found or [layer for _, layer in found] != entry.meta["boundaries"]["layers"]:
        raise refs.RefsError("the reference's boundary layers are not this bundle's segments")
    count, ours = reference_hidden.shape[1], []
    with runner.Runner(bundle, "prototype", units, guard, verify_hash=False) as proto:
        for i, text in enumerate(entry.meta["prompts"]):
            start = entry.ranges(i)[0][0]
            kept = []
            session = proto.session()
            try:
                runner.teacher_forced(session, text["tokens"], [[start, start + count]], lambda p, logits: None,
                                      on_hidden=lambda positions, hidden, kept=kept: kept.append(hidden),
                                      hidden_positions=count)
            finally:
                session.close()
            ours.append(kept[0])
    ours = np.stack(ours)                                     # texts, positions, segments, hidden
    if ours.shape != reference_hidden.shape:
        raise refs.RefsError(f"the bundle's boundary states {ours.shape} do not match the reference's "
                             f"{reference_hidden.shape}")
    width = ours.shape[-1]
    out, cosines = [], {}
    for k, (name, layer) in enumerate(found):
        a, b = ours[:, :, k].reshape(-1, width), np.asarray(reference_hidden[:, :, k]).reshape(-1, width)
        out.append({**metrics.boundary(name, a, b), "layer": layer})
        cosines[name] = metrics.tensor(a, b)["cosine"].tolist()
        log(f"  boundary {name} (after layer {layer}): cosine {out[-1]['cosine']:.6f}, PSNR "
            f"{out[-1]['psnr_db']:.1f} dB, max error {out[-1]['max_abs_error']:.3g}")
    return out, cosines


def measure(bundle, entries, run, options, log=print):
    """The parity section, its gates and its samples."""
    (entry,) = entries
    continuations, before = [], getattr(run, "nonfinite", 0)
    rows = logit_rows(entry, run, log, continuations=continuations)
    summary = metrics.summary(rows)
    # every decode step of the run counts, the greedy continuations' included
    summary["nonfinite"] = max(summary["nonfinite"], getattr(run, "nonfinite", 0) - before)
    if continuations:
        identical = sum(c["first_divergence"] is None for c in continuations)
        log(f"  greedy continuations (reported): {identical} of {len(continuations)} identical to the reference's; "
            "first divergences " + ", ".join(str(c["first_divergence"]) for c in continuations))
    run.close()                         # the runtime lets go of the bundle before the prototype loads it again
    boundaries, cosines = [], None
    if options.boundary_positions:
        boundaries, cosines = boundary_entries(bundle, entry, options.units, run.guard, log)
    section = {"positions": summary["positions"],
               "boundaries": [{k: b[k] for k in ("name", "cosine", "psnr_db", "max_abs_error")} for b in boundaries],
               "logits": {"kl": summary["kl"], "top1": summary["top1"], "top5_overlap": summary["top5_overlap"],
                          "delta_p": summary["delta_p"], "near_ties": summary["near_ties"]}}
    gate_list = gates.logits(bundle.mode, summary) + gates.boundaries(bundle.mode, boundaries)
    samples = {"summary": summary, "positions": rows, "boundaries": boundaries, "boundary_cosines": cosines,
               "continuations": continuations}
    return section, gate_list, samples
