"""Block templates and the schedule (04-tracing.md): a block's graph hashed structurally (primitives, attributes,
shapes and dtypes, with values numbered by definition, states by kind and weights by slot; a state of another block,
such as a KV cache several blocks read, by its own name), blocks with equal hashes sharing one template, and the
discovered schedule checked against the spec's."""
import hashlib
import json
import re

from soliton import ir

INDEX = re.compile(r"\[\d+\]$")


class ScheduleError(ValueError):
    """Blocks whose graphs disagree with the schedule the spec declares."""


def state_kind(state):
    return None if state is None else INDEX.sub("", state)


def structural_hash(module, f, slot_of=lambda weight: weight, block=None):
    """sha256 over f's structure; `slot_of(weight id)` names the slot a weight constant stands for, and a composite
    counts by its reference function's own hash. For block number `block`, its own states count by kind and another
    block's by name: blocks that read different blocks' states do not share a template."""
    def state_of(state):
        kind = state_kind(state)
        return kind if state is None or block is None or state == f"{kind}[{block}]" else state

    number = {}
    for p in f.args:
        number.setdefault(p.value, len(number))
    for v in f.values:
        if v.const is not None:
            number.setdefault(v.id, len(number))
    for op in f.ops:
        for r in op.results:
            number.setdefault(r, len(number))
    values = f.value_map()

    def typed(vid):
        v = values[vid]
        return [number[vid], list(v.shape), v.dtype]

    doc = {
        "entry": f.entry,
        "args": [[*typed(p.value), p.role, state_of(p.state)] for p in f.args],
        "constants": [[*typed(v.id), {"slot": slot_of(v.weight)} if v.weight is not None else v.const]
                      for v in f.values if v.const is not None],
        "ops": [[op.kind, op.attrs, [number[o] for o in op.operands], [typed(r) for r in op.results],
                 structural_hash(module, module.function(op.composite["reference"])) if op.composite else None]
                for op in f.ops],
        "results": [[number[p.value], p.role, state_of(p.state)] for p in f.results],
    }
    return "sha256:" + hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def group(blocks):
    """Templates from [(block, imported function, structural hash, {weight id: slot})] in block order: one per
    distinct hash, named by the first block's kind (with a suffix when one kind has several), its function the first
    block's renamed `block_<template>`, and an instance `layer<i>` per block. Returns (templates, functions,
    {block index: template name})."""
    by_hash, templates, functions, schedule, per_kind = {}, [], [], {}, {}
    for block, f, digest, slots in blocks:
        if digest not in by_hash:
            n = per_kind[block.kind] = per_kind.get(block.kind, 0) + 1
            name = block.kind if n == 1 else f"{block.kind}_{n}"
            while name in {t.name for t in templates}:          # a kind may itself be named like a suffixed one
                n += 1
                name = f"{block.kind}_{n}"
            f.name = f"block_{name}"
            template = ir.Template(name, digest, f.name, sorted(set(slots.values())), [])
            by_hash[digest] = template
            templates.append(template)
            functions.append(f)
        template = by_hash[digest]
        template.instances.append(ir.Instance(f"layer{block.index}", {slot: w for w, slot in slots.items()}))
        schedule[block.index] = template.name
    return templates, functions, schedule


def check_schedule(declared, blocks, schedule):
    """The spec's block kinds ({"pattern", "repeat"}) against the blocks' own kinds and their templates: every block has
    its declared kind, and blocks share a template exactly when they share a kind."""
    kinds = list(declared["pattern"]) * declared["repeat"]
    if len(kinds) != len(blocks):
        raise ScheduleError(f"the spec declares {len(kinds)} blocks; the model has {len(blocks)}")
    template_of_kind, kind_of_template = {}, {}
    for block, kind in zip(blocks, kinds, strict=True):
        t = schedule[block.index]                    # template names are unique, one per structural hash
        if block.kind != kind:
            raise ScheduleError(f"block {block.index} is {block.kind}; the spec declares {kind}")
        if template_of_kind.setdefault(kind, t) != t or kind_of_template.setdefault(t, kind) != kind:
            first = template_of_kind[kind]
            raise ScheduleError(f"block {block.index} ({kind}) traces as template {t}, unlike the first {kind} block "
                                f"(template {first}): the config and the definition disagree")
