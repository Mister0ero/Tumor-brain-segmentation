from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_tumor_segmentation.io_utils import load_image, save_mask
from brain_tumor_segmentation.segmentation import segment_candidate_regions
from brain_tumor_segmentation.visualization import show_results


def main():
    parser = argparse.ArgumentParser(description="Run the lightweight MRI candidate-region segmentation baseline.")
    parser.add_argument("image", help="Path to an MRI image")
    parser.add_argument("--output", default="outputs/masks/candidate_mask.png", help="Output mask path")
    parser.add_argument("--min-area", type=int, default=100, help="Minimum connected-region area in pixels")
    parser.add_argument("--no-display", action="store_true", help="Do not open a Matplotlib window")
    args = parser.parse_args()

    image = load_image(args.image)
    result = segment_candidate_regions(image, min_region_area=args.min_area)
    save_mask(result["mask"], args.output)
    print(f"Threshold: {result['threshold']:.4f}")
    print(f"Mask saved to: {args.output}")
    if not args.no_display:
        show_results(image, result)
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
