"""The trace stage (04-tracing.md): export-callback capture with state shims and composite markers, the importer into
the IR with per-version argument schemas, MLX replay, per-block tracing into templates, and the stage itself. Model
packages use markers.py to declare their composites, and plan.py, shims.py and capture.py for their trace plans."""
from . import replay
from .argschemas import SchemaError
from .capture import Capture, capture, parameters, with_parameters
from .importer import Imported, TraceError, import_capture
from .plan import Block, Step, TracePlan
from .replay import ReplayError
from .shims import ShimError, StaticArrays, StaticKV
from .templates import ScheduleError, check_schedule, group, structural_hash

__all__ = ["Block", "Capture", "Imported", "ReplayError", "ScheduleError", "SchemaError", "ShimError", "StaticArrays",
           "StaticKV", "Step", "TraceError", "TracePlan", "capture", "check_schedule", "group", "import_capture",
           "parameters", "replay", "structural_hash", "with_parameters"]
