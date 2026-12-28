"""The model spec (03-model-packages.md): what the author stage declares about a checkpoint, written as
authored/spec.json in the `soliton-model-spec` v1 format (schemas/soliton-model-spec.v1.schema.json). Later stages
read the spec, never the model package's code."""
import json
from dataclasses import asdict, dataclass, field

FORMAT, FORMAT_VERSION = "soliton-model-spec", 1
FIDELITY_MODES = ("exact", "fp16", "int4-pc", "lut4-g8", "lut4-g16", "lut4-g32", "int8-pc", "mixed")
HOST_STAGES = ("embedding_lookup", "tokenizer", "chat_template", "sampling")
OWN_CHECKPOINT = ("source", "quantization", "guards", "config_keys")     # a component's record of its own checkpoint


@dataclass
class EntryPoint:
    """A callable with a static shape family: `seq_len` new tokens per call, compiled for each capacity bucket."""
    name: str
    seq_len: int
    buckets: list | None = None


@dataclass
class StateSpec:
    """A persistent tensor kind on a set of layers (06-state.md); `layers` lists indices or names a block kind. A kind
    may have several entries, whose layers differ (KV caches of two head dimensions, say). `window` is the sliding
    window a KV cache's layers attend over; None for every position. `owner` is the component that holds and writes the
    state when it is another one, whose layers `layers` then lists: this component only reads it."""
    kind: str
    layers: list | str
    tensors: list
    shape_per_layer: list
    dtype: str
    capacity: str
    update: str
    window: int | None = None
    owner: str | None = None


@dataclass
class HostTable:
    """A table of token rows that the host looks up and hands to the stack: checkpoint parameter `parameter`, each value
    times `scale`, as the program's argument of role `rows` (`hidden`, `embeddings`), or, when `columns` is set, as
    block L's own argument of that role: its columns [L · columns, (L + 1) · columns). `placeholders` lists the tokens
    that stand for something other than text (a part of a picture, say), each {"token": id}, whose row the caller gives
    as the program takes it, or {"token": id, "reads": other}, whose row is token `other`'s."""
    name: str
    parameter: str
    rows: str
    scale: float = 1.0
    columns: int | None = None
    placeholders: list = field(default_factory=list)


@dataclass
class ImageInputs:
    """What the host makes from a picture for an encoder over its patches. The picture is resized, its shape kept, so
    that its sides hold whole cells of `cell` × `cell` patches, `patch` pixels a side, and it has at most `patches` of
    them. The patches go in cell by cell, the padding last: their pixels from −1 to 1 as the program's argument of role
    `hidden`; the sum of two rows of the learned table `positions` (2, positions, width), one for a patch's column and
    one for its row, as `position_rows`; the cosines and sines of a rotary embedding of `rotary_dims` values and base
    `rotary_base`, whose first half turns by the column and second by the row, as `cos` and `sin`; and what is added to
    the attention scores of each patch, which hides the padding, as `key_mask`."""
    patch: int
    cell: int
    patches: int
    positions: str
    rotary_dims: int
    rotary_base: float


@dataclass
class ClusterHead:
    """A head the host finishes, for a drafter whose vocabulary is split into `clusters` clusters of as many tokens
    each. The program gives a score for each cluster (its result of role `cluster_scores`) and the rows its tokens are
    scored by (`cluster_rows`). The host takes the `top` clusters of the highest scores, scores their tokens alone,
    each by its row of the table `parameter`, and samples from those. `ordering` is the checkpoint's tensor of token
    ids, one cluster's after another's."""
    clusters: int
    top: int
    parameter: str
    ordering: str


@dataclass
class Component:
    """An independently compiled sub-model with its own weights, entry points and states. A component authored from a
    checkpoint of its own (a drafter's, say) records that checkpoint as the spec records the main one: its `source`,
    `quantization`, the `guards` it passed and its `config_keys`; they are None for a component of the main
    checkpoint. `image` is what the host makes for a picture encoder; None for any other component. `cluster_head`
    describes the head of a drafter that scores clusters of tokens; None for any other component."""
    name: str
    kind: str
    mlx_module: str
    dims: dict
    block_schedule: dict
    entry_points: list
    states: list
    source: dict | None = None
    quantization: dict | None = None
    guards: list | None = None
    config_keys: dict | None = None
    image: ImageInputs | None = None
    cluster_head: ClusterHead | None = None


@dataclass
class Pipeline:
    name: str
    driver: str
    components: list


@dataclass
class ModelSpec:
    family: str
    quantization: dict | None
    fidelity_modes: list
    components: list
    host_stages: list
    pipelines: list
    source: dict = field(default_factory=dict)
    toolchain: dict = field(default_factory=dict)
    overrides: list = field(default_factory=list)
    markers: list = field(default_factory=list)
    guards: list = field(default_factory=list)
    config_keys: dict | None = None
    host_tables: list = field(default_factory=list)

    def component(self, name):
        return next(c for c in self.components if c.name == name)

    def to_dict(self):
        d = {"format": FORMAT, "format_version": FORMAT_VERSION, **asdict(self)}
        for c in d["components"]:
            for e in c["entry_points"]:
                if e["buckets"] is None:
                    del e["buckets"]
            for s in c["states"]:
                for key in ("window", "owner"):
                    if s[key] is None:
                        del s[key]
            if c["source"] is None:
                for key in OWN_CHECKPOINT:
                    del c[key]
            for key in ("image", "cluster_head"):
                if c[key] is None:
                    del c[key]
        if d["config_keys"] is None:
            del d["config_keys"]
        for t in d["host_tables"]:
            if t["columns"] is None:
                del t["columns"]
            if not t["placeholders"]:
                del t["placeholders"]
        if not d["host_tables"]:
            del d["host_tables"]
        order = ["format", "format_version", "family", "source", "toolchain", "quantization", "fidelity_modes",
                 "components", "host_stages", "host_tables", "pipelines", "overrides", "markers", "guards",
                 "config_keys"]
        return {k: d[k] for k in order if k in d}

    def dumps(self):
        return json.dumps(self.to_dict(), indent=2) + "\n"
