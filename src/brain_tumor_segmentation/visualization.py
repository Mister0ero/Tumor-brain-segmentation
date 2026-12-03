from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def show_results(image: np.ndarray, results: dict, title: str = "Segmentation baseline"):
    """Display input, threshold and candidate mask."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(image, cmap="gray" if image.ndim == 2 else None)
    axes[0].set_title("Input MRI")
    axes[1].imshow(results["binary"], cmap="gray")
    axes[1].set_title("Otsu threshold")
    axes[2].imshow(image, cmap="gray" if image.ndim == 2 else None)
    axes[2].imshow(results["mask"], cmap="autumn", alpha=0.45)
    axes[2].set_title("Candidate regions")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
