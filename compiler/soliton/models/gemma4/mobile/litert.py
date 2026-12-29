"""Reading the parts of a LiteRT-LM file (.litertlm) that hold a model's drafter. The file is a header, a FlatBuffer,
and sections, most of them TensorFlow Lite models, FlatBuffers too; a model compiled for Apple's Core AI carries its
.aimodel folder in a container of its own behind the model. Only the fields read here are named, by their numbers in
the three published schemas:

- github.com/google-ai-edge/LiteRT-LM, schema/core/litertlm_header_schema.fbs
- github.com/google-ai-edge/LiteRT, tflite/converter/schema/schema.fbs
- github.com/google-ai-edge/LiteRT, litert/vendors/apple_coreai/schema"""
import contextlib
import hashlib
import mmap
import pathlib
import struct

from . import MobileError

MAGIC, HEADER_END, HEADER = b"LITERTLM", 24, 32
CONTAINER, CONTAINER_VERSION = b"LCAI", 1
STRING = 9                                                       # a section's item whose value is a string
TYPES = {0: "float32", 2: "int32", 9: "int8"}                    # TensorFlow Lite's TensorType, those a drafter has


class Table:
    """A FlatBuffer table of `data`, the one the offset stored at `at` leads to. Its fields are read by number; a number
    that is not stored has its default, and a list that is not stored is empty."""

    def __init__(self, data, at):
        self.data, self.at = data, at + self.unpack(data, "I", at)
        self.fields = self.at - self.unpack(data, "i", self.at)
        self.size = self.unpack(data, "H", self.fields)

    @staticmethod
    def unpack(data, kind, at):
        return struct.unpack_from(f"<{kind}", data, at)[0]

    def field(self, number):
        """Where a field is, or None."""
        entry = 4 + 2 * number
        offset = self.unpack(self.data, "H", self.fields + entry) if entry < self.size else 0
        return self.at + offset if offset else None

    def number(self, number, kind, default=0):
        at = self.field(number)
        return default if at is None else self.unpack(self.data, kind, at)

    def table(self, number):
        at = self.field(number)
        if at is None:
            raise struct.error(f"a table lacks its field {number}")
        return Table(self.data, at)

    def vector(self, number):
        """(where a vector's items start, how many they are)."""
        at = self.field(number)
        if at is None:
            return 0, 0
        at += self.unpack(self.data, "I", at)
        return at + 4, self.unpack(self.data, "I", at)

    def tables(self, number):
        start, count = self.vector(number)
        return [Table(self.data, start + 4 * i) for i in range(count)]

    def numbers(self, number, kind):
        start, count = self.vector(number)
        return list(struct.unpack_from(f"<{count}{kind}", self.data, start))

    def bytes(self, number):
        start, count = self.vector(number)
        return bytes(self.data[start:start + count])

    def string(self, number):
        return self.bytes(number).decode()


@contextlib.contextmanager
def reading(what):
    """Reports an offset that leads out of the data, or text that is not text, as a damaged `what`."""
    try:
        yield
    except (struct.error, UnicodeDecodeError) as e:
        raise MobileError(f"{what} is damaged: {e}") from e


def part(data, start, size, what):
    if start + size > len(data):
        raise MobileError(f"{what} ends at byte {start + size} of {len(data)}: the file is not whole")
    return bytes(data[start:start + size])


def sections(path, kinds):
    """The bytes of the sections of a LiteRT-LM file whose model_type is each of `kinds`, checked against the sha256
    the file states for them."""
    path = pathlib.Path(path)
    with path.open("rb") as file, reading(path):
        if file.read(len(MAGIC)) != MAGIC:
            raise MobileError(f"{path} is not a LiteRT-LM file")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            found, header = {}, part(data, 0, Table.unpack(data, "Q", HEADER_END), f"{path}: the header")
            for section in Table(header, HEADER).table(1).tables(0):
                items = {item.string(0): item.table(2).string(0) for item in section.tables(0)
                         if item.number(1, "B") == STRING}
                kind, start = items.get("model_type"), section.number(1, "Q")
                if kind in kinds:
                    found[kind] = part(data, start, section.number(2, "Q") - start, f"{path}: the section {kind}")
                    if items.get("sha256") not in (None, hashlib.sha256(found[kind]).hexdigest()):
                        raise MobileError(f"{path}: the section {kind} does not match its sha256; download it again")
    if missing := [kind for kind in kinds if kind not in found]:
        raise MobileError(f"{path} has no section {' and no section '.join(missing)}")
    return [found[kind] for kind in kinds]


def tensors(model):
    """[(type, shape, bytes)] of the constants of a TensorFlow Lite model, of the types in TYPES."""
    with reading("the TensorFlow Lite model"):
        root, found = Table(model, 0), []
        buffers = root.tables(4)
        for tensor in (t for graph in root.tables(2) for t in graph.tables(0)):
            buffer, kind = buffers[tensor.number(2, "I")], TYPES.get(tensor.number(1, "b"))
            # A large buffer lies behind the FlatBuffer, at an offset from the model's start.
            size = buffer.number(2, "Q")
            data = part(model, buffer.number(1, "Q"), size, "a tensor") if size else buffer.bytes(0)
            if kind and data:
                found.append((kind, tuple(tensor.numbers(0, "i")), data))
        return found


def program(model):
    """{path: bytes} of the .aimodel folder that a model compiled for Core AI carries."""
    # The container is a FlatBuffer behind its own size, so its identifier is at its bytes 8 to 12; it starts at a
    # multiple of 8.
    at = model.find(CONTAINER)
    while at >= 0 and at % 8:
        at = model.find(CONTAINER, at + 1)
    if at < 8:
        raise MobileError("the drafter's section holds no Core AI program")
    with reading("the Core AI container"):
        data = model[at - 8:]
        root = Table(data, 4)
        if (version := root.number(0, "I")) != CONTAINER_VERSION:
            raise MobileError(f"the Core AI container has version {version}, not {CONTAINER_VERSION}")
        return {file.string(0): part(data, root.number(1, "Q") + file.number(1, "Q"), file.number(2, "Q"),
                                     f"the Core AI program's {file.string(0)}") for file in root.tables(2)}
