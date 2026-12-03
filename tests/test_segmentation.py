import numpy as np

from src.brain_tumor_segmentation.preprocessing import to_grayscale
from src.brain_tumor_segmentation.segmentation import segment_candidate_regions


def test_grayscale_input_is_supported():
    image = np.zeros((64, 64), dtype=np.uint8)
    assert to_grayscale(image).shape == (64, 64)


def test_rgb_input_is_supported():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    assert to_grayscale(image).shape == (64, 64)


def test_segmentation_returns_boolean_mask():
    image = np.zeros((64, 64), dtype=np.uint8)
    image[20:40, 20:40] = 255
    result = segment_candidate_regions(image, min_region_area=10)
    assert result["mask"].shape == (64, 64)
    assert result["mask"].dtype == bool
