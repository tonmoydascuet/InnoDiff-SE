from .baseline import DOSE as Baseline
from .innovation import DOSE as Innovation

def build_model(params, variant):
    if variant == "baseline":
        return Baseline(params)
    if variant in ("innovation", "statistics_only"):
        return Innovation(params, innovation=variant == "innovation")
    raise ValueError(f"Unknown variant: {variant}")
