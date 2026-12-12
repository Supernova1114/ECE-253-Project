"""Documented Retinex baselines; not claimed identical to prior experiments."""

import numpy as np
from scipy.ndimage import gaussian_filter


def retinex(image, config):
    image = np.asarray(image, dtype=np.float32)
    epsilon = config["epsilon"]
    responses = []
    for sigma in config["sigmas"]:
        # Filter spatial axes only; never mix RGB channels.
        illumination = gaussian_filter(image, sigma=(sigma, sigma, 0), mode="reflect", truncate=4.0)
        responses.append(np.log(image + epsilon) - np.log(illumination + epsilon))
    return np.mean(responses, axis=0)


def msr(image, config):
    response = retinex(image, config)
    low, high = np.percentile(response, [config["percentile_low"], config["percentile_high"]], axis=(0, 1))
    span = high - low
    normalized = np.clip((response-low) / np.maximum(span, config["epsilon"]), 0, 1)
    # Preserve constant channels when there is no Retinex contrast to stretch.
    return np.where(span[None, None, :] > config["epsilon"], normalized, image).astype(np.float32)


def adaptive_msr(image, config):
    """Our explicit variant: locally blend MSR with input using dark-region weights."""
    base = msr(image, config)
    luminance = image @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    illumination = gaussian_filter(luminance, sigma=config["sigmas"][0], mode="reflect", truncate=4.0)
    weight = np.clip(1-illumination, 0, 1) ** config["adaptive_gamma"]
    return np.clip(weight[..., None]*base + (1-weight[..., None])*image, 0, 1).astype(np.float32)
