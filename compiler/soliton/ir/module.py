"""The IR's data model (05-ir-and-passes.md): a module of functions over SSA values, with weights by reference,
persistent states, block templates and device regions. Field for field it mirrors the `soliton-ir` v1 format
(schemas/soliton-ir.v1.schema.json); serialize.py converts between the two.
"""
from dataclasses import dataclass, field

FORMAT, FORMAT_VERSION = "soliton-ir", 1
DTYPES = frozenset({"fp32", "fp16", "bf16", "int8", "int16", "int32", "uint8", "uint32", "bool", "int4", "uint4",
                    "uint2"})
STAGES = ("traced", "raised", "lowered")
ENTRIES = frozenset({"decode", "prefill", "head", "verify", "extend", "draft", "encode", "block", "reference"})
DEVICES = frozenset({"ne", "gpu", "cpu", "host"})
NAMESPACES = frozenset({"mlx", "soliton", "ne", "host"})
STATE_KINDS = frozenset({"kv", "conv", "recurrent"})


@dataclass
class Value:
    """An SSA value. A dimension is an int or a symbol such as "T", fixed per bucket. A constant is bound to a
    weight of the module (`const={"weight": id}`, optionally `"perm"`: the stored array transposed, so the constant
    is built in its consumer's layout) or given in place (`const={"inline": data}`)."""
    id: str
    shape: tuple
    dtype: str
    layout: str = "std"
    role: str | None = None
    const: dict | None = None

    @property
    def weight(self):
        return (self.const or {}).get("weight")


@dataclass
class Op:
    """A namespaced op (`mlx.*`, `soliton.*`, `ne.*` or `host.*`). A composite also names the function holding its
    reference semantics: `composite={"reference": name, "version": n}`."""
    id: str
    kind: str
    operands: list
    results: list
    attrs: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=lambda: {"params": [], "passes": []})
    composite: dict | None = None

    @property
    def namespace(self):
        return self.kind.split(".", 1)[0]


@dataclass
class Port:
    """A function argument or result. A port that carries a state names it: an argument holds the state's current
    value and a result its next value."""
    value: str
    role: str | None = None
    state: str | None = None


@dataclass
class Region:
    """Ops assigned to one device; a region off the Neural Engine carries the declaration that placed it."""
    device: str
    ops: list
    declaration: str | None = None


@dataclass
class Function:
    name: str
    entry: str
    args: list
    results: list
    states: list = field(default_factory=list)
    values: list = field(default_factory=list)
    ops: list = field(default_factory=list)
    regions: list | None = None

    def value_map(self):
        return {v.id: v for v in self.values}


@dataclass
class StateDecl:
    """A persistent tensor (06-state.md). Its buffer holds `scale` times the model's state (P4's v-scale, ADR-026),
    so a host that reads or writes it, as MLX holds it, divides or multiplies by it; zeros are zeros either way. A KV
    cache whose layers attend over a sliding window declares it (`window`): a query at position p reads the keys of
    positions p − window + 1 … p, and the buffer still holds every position up to its capacity. A state of another
    component names it (`owner`): that component's programs write it, and this module only reads it."""
    name: str
    kind: str
    shape: tuple
    dtype: str
    capacity: str
    update: str
    scale: float = 1.0
    window: int | None = None
    owner: str | None = None


@dataclass
class WeightRef:
    """A weight by reference: its checkpoint path, source format, target encoding (set by the weights pass) and
    content hash."""
    id: str
    path: str
    shape: tuple
    source_format: dict
    target_encoding: str | None
    content_hash: str


@dataclass
class Instance:
    name: str
    bindings: dict


@dataclass
class Template:
    """A block function shared by every block with the same structural hash; each instance binds its weight slots."""
    name: str
    structural_hash: str
    function: str
    weight_slots: list
    instances: list


@dataclass
class Module:
    stage: str
    metadata: dict
    functions: list
    weights: list = field(default_factory=list)
    states: list = field(default_factory=list)
    templates: list = field(default_factory=list)

    def function(self, name):
        return next(f for f in self.functions if f.name == name)

    @property
    def entry_name(self):
        """The module's name in packages and step programs, from how it was traced and lowered: the entry point, the
        lowering's variant (`verify_states`), a head's rows when it computes more than one (`head_s8`), and the KV
        capacity when there is one (`decode_t8192`). None for a module the trace stage did not make."""
        trace = self.metadata.get("trace")
        if trace is None:
            return None
        variant = self.metadata.get("lowering", {}).get("variant")
        name = trace["entry"] + (f"_{variant}" if variant else "")
        if trace.get("capacity") is None:
            return name + (f"_s{trace['seq_len']}" if trace.get("seq_len", 1) != 1 else "")
        return f"{name}_t{trace['capacity']}"

    def weight(self, id):
        return next(w for w in self.weights if w.id == id)

    def rebinding(self, name, instance):
        """{weight id: weight id} that runs template function `name` as `instance`: the function is written with its
        template's first instance's weights, each standing for a slot; KeyError when there is no such instance."""
        template = next((t for t in self.templates if t.function == name), None)
        inst = next((i for i in template.instances if i.name == instance), None) if template else None
        if inst is None:
            raise KeyError(f"{name}: no template instance {instance!r}")
        return {w: inst.bindings[slot] for slot, w in template.instances[0].bindings.items()}
