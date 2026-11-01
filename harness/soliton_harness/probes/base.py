"""What a probe returns, and the checks that compare its measurements with an experiment's recorded results."""
from dataclasses import dataclass, field

from .. import stats

# Timing results reproduce a recorded value within the M1 metrics' initial noise floor.
NOISE_FLOOR = 0.03


@dataclass
class Check:
    quantity: str
    recorded: object
    measured: object
    verdict: str  # reproduced, differs, inconclusive, or info (shown, not graded)
    note: str = ""


@dataclass
class ProbeResult:
    name: str
    experiments: list
    profile: dict  # the device-profile fields this probe sets
    samples: dict  # every measurement, kept as raw samples
    checks: list = field(default_factory=list)


def exact(quantity, recorded, measured):
    return Check(quantity, recorded, measured, "reproduced" if recorded == measured else "differs")


def timing(quantity, recorded, values):
    """A timing reproduces its recorded value if the rounds' mean is within twice the noise of it."""
    verdict, ratio, noise = stats.against_reference(recorded, values, relative_noise_floor=NOISE_FLOOR)
    mean = sum(values) / len(values)
    return Check(quantity, recorded, round(mean, 1), verdict, f"ratio {ratio:.3f}, 2 x noise {2 * noise:.3f}")


def info(quantity, recorded, measured, note=""):
    return Check(quantity, recorded, measured, "info", note)
