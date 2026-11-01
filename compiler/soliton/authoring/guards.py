"""Config guards (03-model-packages.md): the conditions under which a package refuses a checkpoint. A package
accounts for every config key that can change the math: keys the MLX definition consumes, keys it ignores safely
(each with its reason, or the guard that checks it), and nothing else; an MLX definition can ignore a key silently,
and a checkpoint that changed it would then convert into a different model. A guard sees the config and what the
checkpoint holds besides it: its file names and its tensors' headers."""
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Checkpoint:
    """A checkpoint's file names and its tensors' headers ({name: (safetensors dtype, shape)}; empty without weight
    files)."""
    files: frozenset = frozenset()
    tensors: dict = field(default_factory=dict)


@dataclass
class Guard:
    """check(config, checkpoint) returns the problem as a sentence, or None when the checkpoint passes."""
    name: str
    check: Callable


class GuardError(ValueError):
    """A checkpoint the package refuses; `problems` pairs each failed guard with its reason."""

    def __init__(self, family, problems):
        super().__init__(f"{family}: the checkpoint fails "
                         + "; ".join(f"guard {name}: {problem}" for name, problem in problems))
        self.family, self.problems = family, problems


@dataclass
class ConfigKeys:
    """The keys of one level of a config: `consumed` by the MLX definition, `ignored` with why that is safe."""
    consumed: frozenset
    ignored: dict = field(default_factory=dict)

    def unaccounted(self, section):
        return sorted(set(section) - self.consumed - set(self.ignored))


def keys_guard(levels_of):
    """config-keys-accounted, over levels_of(config): (prefix, section, ConfigKeys) for each level of the config the
    MLX definition reads, such as the top level and "text_config."."""
    def check(config, checkpoint):
        unknown = [prefix + k for prefix, section, keys in levels_of(config) for k in keys.unaccounted(section)]
        return f"config keys {', '.join(unknown)} are neither consumed nor known to be safe" if unknown else None
    return Guard("config-keys-accounted", check)


def record_keys(levels_of, config):
    """The consumed and ignored keys the config has, level prefixes included, for the spec."""
    consumed, ignored = [], []
    for prefix, section, keys in levels_of(config):
        consumed += [prefix + k for k in sorted(set(section) & keys.consumed)]
        ignored += [prefix + k for k in sorted(set(section) & set(keys.ignored))]
    return {"consumed": consumed, "ignored": ignored}


def _problem(guard, config, checkpoint):
    try:
        return guard.check(config, checkpoint)
    except KeyError as e:
        return f"the config has no {e.args[0]!r}"
    except Exception as e:          # a config a guard cannot even read fails it, never crashes the author stage
        return f"the guard cannot read the config ({type(e).__name__}: {e})"


def check_guards(family, guards, config, checkpoint=None):
    """The names of the guards, in order, once all pass; GuardError lists every failure (a key a guard needs and
    the config lacks is a failure too)."""
    checkpoint = checkpoint or Checkpoint()
    problems = [(g.name, problem) for g in guards if (problem := _problem(g, config, checkpoint))]
    if problems:
        raise GuardError(family, problems)
    return [g.name for g in guards]
