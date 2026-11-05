"""P11's output for a workspace (02-workflow.md, 12-bundle.md): from the lowered modules, `lowered/coreml/` holds one
multifunction package per segment instance, `sb<NN>.mlpackage`, with that instance's function from every stack module
(`decode_t8192`, `prefill_t8192`, `verify_t8192`: the entry point and its KV capacity), and one per head shard,
`head_<NN>.mlpackage` (`head`, and `head_s8` for verify's rows); each compiled to `compiled/<package>.mlmodelc`, a
path that stays put across launches, as Core ML's specialization cache, keyed by path, needs; and `functions.json`:
each module's calls in its step program's order, and
each package's functions with the IR function and instance that run them and the model's port names: its inputs,
outputs and Core ML states apart, and every argument's and result's name in the function's order; the calibration
statistics that palettized weights were weighted by; and the lowering's fidelity mode and int8 selectors."""
import json
import pathlib

from .emit import EmitError, names, output_names, ports
from .package import compile_package, package

FORMAT = "soliton-coreml-functions"


def function_name(module):
    """A module's function name in its packages (`Module.entry_name`): its entry point, the lowering's variant, a head's
    rows when it computes more than one, and its KV capacity when it has one."""
    return module.entry_name


def package_name(function, instance):
    """The package of a step program's call: `sb<NN>` for segment instance NN, `head_<NN>` for head shard NN."""
    if instance is not None and instance.removeprefix("segment").isdigit():
        return f"sb{int(instance.removeprefix('segment')):02d}"
    if instance is None and function.rpartition("_shard_")[2].isdigit():
        return f"head_{int(function.rpartition('_shard_')[2]):02d}"
    raise EmitError(f"a call of {function} ({instance}) is neither a segment instance nor a head shard")


def needed(module, name, instance):
    """The ids of the weights function `name` reads when it runs as `instance`."""
    rebind = module.rebinding(name, instance) if instance is not None else {}
    return {rebind.get(v.weight, v.weight) for v in module.function(name).values if v.weight is not None}


def plan(modules):
    """({package: {function name: (module file, IR function, instance)}}, {module file: [(package, function name)]})
    for the lowered modules (by file name), each module's calls in its step program's order."""
    packages, calls = {}, {}
    for file, module in modules.items():
        fname, calls[file] = function_name(module), []
        for op in module.functions[0].ops:
            if op.kind != "host.predict":
                continue
            fn, instance = op.attrs["function"], op.attrs.get("instance")
            pkg = package_name(fn, instance)
            here = packages.setdefault(pkg, {})
            if here.setdefault(fname, (file, fn, instance)) != (file, fn, instance):
                raise EmitError(f"package {pkg} would hold two functions named {fname} ({here[fname][0]}, {file})")
            if here[fname][1:] != next(iter(here.values()))[1:]:
                raise EmitError(f"package {pkg} would hold {fn} ({instance}) beside {next(iter(here.values()))[1]}; "
                                "a package holds one segment instance or one head shard")
            calls[file].append((pkg, fname))
    return packages, calls


def build(modules, out, bind, precision="fp16", states="mlstate", log=print, calibration=None, fidelity=None):
    """Writes the back end's output at `out` (a new directory) for the lowered modules (by file name); `bind(module,
    weight ids)` gives those weights' data in the module's encodings (P5.bind), one package's at a time. `calibration`
    records the statistics palettized weights were weighted by (None: none), `fidelity` the lowering's mode and int8
    selectors ({"mode", "int8"}; None: not recorded), which the bundle's mode is read with. Returns the index written as
    functions.json."""
    out = pathlib.Path(out)
    packages, calls = plan(modules)
    index = {"format": FORMAT, "format_version": 1, "precision": precision, "states": states,
             "calibration": calibration, "fidelity": fidelity, "packages": {},
             "calls": {file: [{"package": p, "function": f} for p, f in c] for file, c in calls.items()}}
    (out / "compiled").mkdir(parents=True)
    for pkg, functions in sorted(packages.items()):
        entries, weights, described = {}, {}, {}
        for fname, (file, fn, instance) in functions.items():
            module = modules[file]
            weights.update(bind(module, needed(module, fn, instance)))
            entries[fname] = module
            f = module.function(fn)
            described[fname] = {"module": file, "function": fn, "instance": instance, **ports(module, fn, states),
                                "args": names(f.args), "results": output_names(f)}
        path = package(entries, fn, weights, out / f"{pkg}.mlpackage", instance, precision, states)
        compile_package(path, out / "compiled" / f"{pkg}.mlmodelc")
        index["packages"][pkg] = {"package": f"{pkg}.mlpackage", "compiled": f"compiled/{pkg}.mlmodelc",
                                  "functions": described}
        log(f"{pkg}: {', '.join(functions)}")
    (out / "functions.json").write_text(json.dumps(index, indent=2) + "\n")
    return index
