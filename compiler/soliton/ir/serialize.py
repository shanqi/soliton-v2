"""`soliton-ir` v1 JSON to and from the data model. Optional fields absent in the JSON stay absent, so a module
round-trips exactly; schema validation is the schemas' job (schemas/soliton-ir.v1.schema.json)."""
import json

from .module import (
    FORMAT,
    FORMAT_VERSION,
    Function,
    Instance,
    Module,
    Op,
    Port,
    Region,
    StateDecl,
    Template,
    Value,
    WeightRef,
)


class FormatError(ValueError):
    """A document that is not `soliton-ir` v1."""


def _optional(d, **fields):
    d.update({k: v for k, v in fields.items() if v is not None})
    return d


def value_to_dict(v):
    return _optional({"id": v.id, "shape": list(v.shape), "dtype": v.dtype, "layout": v.layout}, role=v.role,
                     const=v.const)


def op_to_dict(op):
    return _optional({"id": op.id, "kind": op.kind, "operands": list(op.operands), "results": list(op.results),
                      "attrs": op.attrs, "provenance": op.provenance}, composite=op.composite)


def _port(p):
    return _optional({"value": p.value}, role=p.role, state=p.state)


def function_to_dict(f):
    d = {"name": f.name, "entry": f.entry, "args": [_port(p) for p in f.args], "results": [_port(p) for p in f.results],
         "states": list(f.states),
         "values": [value_to_dict(v) for v in f.values], "ops": [op_to_dict(op) for op in f.ops]}
    if f.regions is not None:
        d["regions"] = [_optional({"device": r.device, "ops": list(r.ops)}, declaration=r.declaration)
                        for r in f.regions]
    return d


def to_dict(module):
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "stage": module.stage, "metadata": module.metadata,
            "weights": [{"id": w.id, "path": w.path, "shape": list(w.shape), "source_format": w.source_format,
                         "target_encoding": w.target_encoding, "content_hash": w.content_hash} for w in module.weights],
            "states": [{"name": s.name, "kind": s.kind, "shape": list(s.shape), "dtype": s.dtype,
                        "capacity": s.capacity, "update": s.update, **({"scale": s.scale} if s.scale != 1.0 else {}),
                        **({"window": s.window} if s.window is not None else {}),
                        **({"owner": s.owner} if s.owner is not None else {})}
                       for s in module.states],
            "templates": [{"name": t.name, "structural_hash": t.structural_hash, "function": t.function,
                           "weight_slots": list(t.weight_slots),
                           "instances": [{"name": i.name, "bindings": dict(i.bindings)} for i in t.instances]}
                          for t in module.templates],
            "functions": [function_to_dict(f) for f in module.functions]}


def _function(d):
    return Function(name=d["name"], entry=d["entry"],
                    args=[Port(p["value"], p.get("role"), p.get("state")) for p in d["args"]],
                    results=[Port(p["value"], p.get("role"), p.get("state")) for p in d["results"]],
                    states=list(d["states"]),
                    values=[Value(v["id"], tuple(v["shape"]), v["dtype"], v["layout"], v.get("role"), v.get("const"))
                            for v in d["values"]],
                    ops=[Op(o["id"], o["kind"], list(o["operands"]), list(o["results"]), o["attrs"], o["provenance"],
                            o.get("composite")) for o in d["ops"]],
                    regions=None if "regions" not in d else
                    [Region(r["device"], list(r["ops"]), r.get("declaration")) for r in d["regions"]])


def from_dict(d):
    if d.get("format") != FORMAT or d.get("format_version") != FORMAT_VERSION:
        raise FormatError(f"not {FORMAT} v{FORMAT_VERSION}: format {d.get('format')!r}, "
                          f"version {d.get('format_version')!r}")
    return Module(stage=d["stage"], metadata=d["metadata"], functions=[_function(f) for f in d["functions"]],
                  weights=[WeightRef(w["id"], w["path"], tuple(w["shape"]), w["source_format"], w["target_encoding"],
                                     w["content_hash"]) for w in d["weights"]],
                  states=[StateDecl(s["name"], s["kind"], tuple(s["shape"]), s["dtype"], s["capacity"], s["update"],
                                    s.get("scale", 1.0), s.get("window"), s.get("owner"))
                          for s in d["states"]],
                  templates=[Template(t["name"], t["structural_hash"], t["function"], list(t["weight_slots"]),
                                      [Instance(i["name"], dict(i["bindings"])) for i in t["instances"]])
                             for t in d["templates"]])


def dumps(module, indent=None):
    return json.dumps(to_dict(module), indent=indent)


def loads(text):
    return from_dict(json.loads(text))
