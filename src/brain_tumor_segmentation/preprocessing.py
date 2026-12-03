from __future__ import annotations

import numpy as np
from skimage import color, exposure, util


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, RGB, or RGBA input to a finite float grayscale image."""
    image = np.asarray(image)
    if image.ndim == 2:
        gray = util.img_as_float32(image)
    elif image.ndim == 3 and image.shape[-1] in (3, 4):
        gray = color.rgb2gray(util.img_as_float32(image[..., :3]))
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if not np.isfinite(gray).all():
        raise ValueError("Image contains NaN or infinite values.")
    return np.clip(gray, 0.0, 1.0)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Apply histogram equalization before thresholding."""
    return exposure.equalize_hist(gray)
