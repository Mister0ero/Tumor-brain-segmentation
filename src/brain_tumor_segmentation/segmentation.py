from __future__ import annotations

import numpy as np
from skimage import filters, measure, morphology

from .preprocessing import enhance_contrast, to_grayscale


def segment_candidate_regions(
    image: np.ndarray,
    min_region_area: int = 100,
    opening_radius: int = 2,
    closing_radius: int = 4,
) -> dict[str, np.ndarray | float]:
    """Return an Otsu/morphology candidate mask; this is not a diagnostic model."""
    if min_region_area < 1:
        raise ValueError("min_region_area must be at least 1")
    gray = to_grayscale(image)
    enhanced = enhance_contrast(gray)
    threshold = float(filters.threshold_otsu(enhanced))
    binary = enhanced > threshold

    cleaned = morphology.remove_small_objects(binary, min_size=min_region_area)
    if opening_radius > 0:
        cleaned = morphology.opening(cleaned, footprint=morphology.disk(opening_radius))
    if closing_radius > 0:
        cleaned = morphology.closing(cleaned, footprint=morphology.disk(closing_radius))
    cleaned = morphology.remove_small_objects(cleaned, min_size=min_region_area)

    labels = measure.label(cleaned)
    mask = np.zeros(gray.shape, dtype=bool)
    for region in measure.regionprops(labels):
        if region.area >= min_region_area:
            mask[labels == region.label] = True

    return {"grayscale": gray, "enhanced": enhanced, "binary": binary,
            "mask": mask, "threshold": threshold}
