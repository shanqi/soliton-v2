"""Instruments recordings for placement evidence: record with `xctrace`, export tables, read them.

`xctrace export` writes one table per schema as XML. A row's cells follow the schema's columns; a cell either
holds a value (its text is the raw value and its `fmt` attribute the formatted one) or refers with `ref` to an
earlier element carrying that `id`. Times are trace-relative nanoseconds; the `time-info` table gives the
`mach_continuous_time` epoch and timebase that put them on the driver's clock.
"""
import pathlib
import subprocess
import tempfile
import xml.etree.ElementTree as ET

TABLES = ("time-info", "ane-hw-intervals", "metal-gpu-intervals", "coreml-os-signpost")


class TraceError(RuntimeError):
    """A recording or export that `xctrace` could not produce."""


def run(argv):
    proc = subprocess.run(["xcrun", "xctrace", *map(str, argv)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise TraceError(f"xctrace {argv[0]} failed: {(proc.stderr or proc.stdout).strip()[-400:]}")
    return proc.stdout


def record(output, launch, time_limit_s=180):
    """Record `launch` (a command that xctrace starts) with the Core ML template and Points of Interest."""
    out = run(["record", "--template", "Core ML", "--instrument", "Points of Interest", "--no-prompt",
               "--time-limit", f"{time_limit_s}s", "--output", output, "--target-stdout", "-", "--launch", "--",
               *launch])
    if not pathlib.Path(output).exists():
        raise TraceError(f"xctrace recorded nothing to {output}")
    return out


def export(trace, schema):
    """The XML text of one table of the first run in `trace`."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / f"{schema}.xml"
        run(["export", "--input", trace, "--output", path,
             "--xpath", f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'])
        return path.read_text(encoding="utf-8")


def parse_table(xml_text):
    """Rows of one exported table, each {column mnemonic: (text, fmt)}, with references resolved."""
    root = ET.fromstring(xml_text)
    ids = {el.attrib["id"]: el for el in root.iter() if "id" in el.attrib}
    columns = [col.findtext("mnemonic") for col in root.findall(".//schema/col")]
    rows = []
    for row in root.iter("row"):
        cells = {}
        for column, el in zip(columns, row, strict=False):
            el = ids.get(el.attrib.get("ref"), el)
            cells[column] = (el.text, el.attrib.get("fmt"))
        rows.append(cells)
    return rows


def clock(time_info_rows):
    """A function from trace-relative nanoseconds to nanoseconds on the `mach_continuous_time` clock."""
    row = time_info_rows[0]
    epoch_ticks = int(row["mct-epoch"][0])
    numer, denom = (int(x) for x in row["timebase-info"][1].split("/"))
    return lambda relative_ns: epoch_ticks * numer // denom + int(relative_ns)
