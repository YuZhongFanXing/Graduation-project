"""Predeclared proposal settings for the diffusion-atlas study."""

from itertools import product


CONFIGS = {
    f"atlas_p{int(probability * 100)}_s{sigma}_b{bias}": {
        "global_probability": probability,
        "sigma_degrees": sigma,
        "distance_bias": bias,
    }
    for probability, sigma, bias in product((0.25, 0.5), (30, 60), (0, 2))
}


def settings(method):
    if method == "fixed":
        return {"global_probability": 0, "difference_probability": 0}
    if method == "difference":
        return {"global_probability": 0, "difference_probability": 0.5}
    if method in CONFIGS:
        return CONFIGS[method]
    if method == "atlas_random":
        return {**CONFIGS["atlas_p50_s60_b2"], "atlas_strategy": "random"}
    raise ValueError(f"Unknown method: {method}")
