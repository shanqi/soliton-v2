"""Config guards (03-model-packages.md): the conditions under which a package refuses a checkpoint. A package
accounts for every config key that can change the math: keys the MLX definition consumes, keys it ignores safely
(each with its reason, or the guard that checks it), and nothing else; an MLX definition can ignore a key silently,
and a checkpoint that changed it would then convert into a different model."""
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Guard:
    """check(config) returns the problem as a sentence, or None when the checkpoint passes."""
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
    """The config keys of a family: `consumed` by the MLX definition, `ignored` with why that is safe."""
    consumed: frozenset
    ignored: dict = field(default_factory=dict)

    def guard(self, keys_of):
        """A guard over keys_of(config), the keys of the parts of the config the MLX definition reads."""
        def check(config):
            unknown = sorted(set(keys_of(config)) - self.consumed - set(self.ignored))
            return f"config keys {', '.join(unknown)} are neither consumed nor known to be safe" if unknown else None
        return Guard("config-keys-accounted", check)

    def record(self, keys):
        keys = set(keys)
        return {"consumed": sorted(keys & self.consumed), "ignored": sorted(keys & set(self.ignored))}


def _problem(guard, config):
    try:
        return guard.check(config)
    except KeyError as e:
        return f"the config has no {e.args[0]!r}"


def check_guards(family, guards, config):
    """The names of the guards, in order, once all pass; GuardError lists every failure (a key a guard needs and
    the config lacks is a failure too)."""
    problems = [(g.name, problem) for g in guards if (problem := _problem(g, config))]
    if problems:
        raise GuardError(family, problems)
    return [g.name for g in guards]
