"""AR-MPP model and research workflows."""

from .models import ARMPP
from .data import preprocessing as source


def __getattr__(name):
    # Benchmark files live in the checkout. Standalone model imports need none.
    if name in {"CONFIG", "DATA", "MANIFEST", "REFERENCE", "ROOT", "prepare"}:
        from .data import prepare as benchmark

        return getattr(benchmark, name)
    if name == "core":
        from .training import cross_validation

        return cross_validation
    if name == "scores":
        from .evaluation.prediction import scores

        return scores
    raise AttributeError(name)
