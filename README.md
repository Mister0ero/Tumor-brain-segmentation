# Brain Tumor Segmentation — Baseline

A lightweight Python project for experimenting with brain MRI image processing. The current implementation is a **classical image-processing baseline** using grayscale conversion, histogram equalization, Otsu thresholding, morphology and connected components. It is not a trained deep-learning model or a medical diagnostic tool.

## Structure
```
app/desktop_app.py
data/archive/source_dataset.zip
docs/PROJECT_NOTES.md
src/brain_tumor_segmentation/
  io_utils.py
  preprocessing.py
  segmentation.py
  visualization.py
src/segment_image.py
tests/test_segmentation.py
requirements.txt
pyproject.toml
```

The original uploaded dataset archive is preserved at `data/archive/source_dataset.zip`. It contains 54 images in the original `yes` folder, 98 in `no`, and 149 images at the dataset root. Root-level images have no verified class label and should not be assigned one without checking the source.

## Install
Python 3.10+:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
On Linux, install Tkinter if needed: `sudo apt install python3-tk`.

## Run
Desktop interface:
```bash
python app/desktop_app.py
```
Command line:
```bash
python src/segment_image.py path/to/image.jpg
python src/segment_image.py path/to/image.jpg --output outputs/masks/result.png --min-area 100 --no-display
```
Tests:
```bash
pytest -q
```

## Limitations
- Otsu thresholding separates pixels by intensity; it does not understand tumor anatomy.
- A bright or large region is not necessarily a tumor.
- The supplied archive does not contain verified pixel-level ground-truth masks, so Dice/IoU segmentation scores cannot be computed from these files alone.
- Do not use this project for clinical decisions.
