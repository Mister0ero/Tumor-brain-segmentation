from __future__ import annotations

import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_tumor_segmentation.io_utils import load_image, save_mask
from brain_tumor_segmentation.segmentation import segment_candidate_regions


class SegmentationApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Brain MRI — Segmentation baseline")
        self.root.geometry("1050x650")
        self.image = None
        self.results = None

        toolbar = tk.Frame(root, padx=10, pady=10)
        toolbar.pack(fill=tk.X)
        tk.Button(toolbar, text="Open MRI image", command=self.open_image).pack(side=tk.LEFT, padx=5)
        tk.Button(toolbar, text="Run segmentation", command=self.run_segmentation).pack(side=tk.LEFT, padx=5)
        tk.Button(toolbar, text="Save mask", command=self.save_result).pack(side=tk.LEFT, padx=5)
        self.status = tk.Label(toolbar, text="Choose an image to begin.", anchor="w")
        self.status.pack(side=tk.LEFT, padx=12)

        self.figure = Figure(figsize=(10, 5), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("MRI images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self.image = load_image(path)
            self.results = None
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.imshow(self.image, cmap="gray" if self.image.ndim == 2 else None)
            ax.set_title(Path(path).name)
            ax.axis("off")
            self.canvas.draw()
            self.status.config(text=f"Loaded: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Could not open image", str(exc))

    def run_segmentation(self):
        if self.image is None:
            messagebox.showwarning("No image", "Open an MRI image first.")
            return
        try:
            self.results = segment_candidate_regions(self.image)
            self.figure.clear()
            panels = [("Input", self.image), ("Otsu threshold", self.results["binary"]),
                      ("Candidate mask", self.results["mask"])]
            for i, (title, data) in enumerate(panels, 1):
                ax = self.figure.add_subplot(1, 3, i)
                ax.imshow(data, cmap="gray" if i > 1 or self.image.ndim == 2 else None)
                ax.set_title(title)
                ax.axis("off")
            self.figure.tight_layout()
            self.canvas.draw()
            self.status.config(text=f"Completed (threshold={self.results['threshold']:.3f}).")
        except Exception as exc:
            messagebox.showerror("Segmentation failed", str(exc))

    def save_result(self):
        if self.results is None:
            messagebox.showwarning("No result", "Run segmentation first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG mask", "*.png")],
            initialfile="candidate_mask.png"
        )
        if path:
            try:
                save_mask(self.results["mask"], path)
                self.status.config(text=f"Mask saved: {path}")
            except Exception as exc:
                messagebox.showerror("Could not save mask", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    SegmentationApp(root)
    root.mainloop()
