# Project notes

## Source archive
The original upload contained one Python/Tkinter experiment, two class folders (`yes` and `no`), and MRI images at the dataset root. IDE metadata was excluded from the refactored source. The original archive is retained in `data/archive/source_dataset.zip`.

## Refactoring
- Split image loading, preprocessing, segmentation and visualization into modules.
- Added a desktop interface and a command-line entry point.
- Added dependency declarations and basic tests.
- Documented that root-level images have no verified class label.
- Kept the method explicitly described as a classical baseline, not an ML/DL segmentation model.
