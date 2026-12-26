# SmartDepth3D v2

Converts ordinary 2D video into 3D (red-cyan anaglyph and side-by-side), with a guaranteed limit on missing pixels.

This is the code for the manuscript "SmartDepth3D: 2D-to-3D Video Conversion With a Guaranteed Limit on Missing Pixels", in preparation for IEEE Access.

**Authors:** Saheli Roy, Krishnendu Malick, Sajal Saha

## Install

```
pip install torch transformers opencv-python-headless numpy numba scipy
```

## Use

```
python convert.py input.mp4 out --budget 0.01 --max-parallax 0.03
```

`--budget 0.01` limits missing pixels to 1% of each frame. The output folder will contain `anaglyph.mp4` and `side_by_side.mp4`. Audio is not copied.

To test the missing-pixel limit:

```
python test_bound.py
```

## Contents

- `core.py`: main method
- `convert.py`: video converter
- `evaluation/`: scripts used for the paper. They use fixed local paths, so adjust these before running.
- `results/`: raw results behind the tables and figures

## Data

The experiments use KITTI raw and TartanAir. The videos are not included here; download them from their official sites. The sequences used are listed in `evaluation/getk.py` and `evaluation/getta2.py`.

Development clips: carwelding, gascola, office2, oldtown, and KITTI 2011_09_26 drives 0005, 0036 and 0101. All others are held out for testing.

## Original version

The baseline is SmartDepth3D v1: https://github.com/MrKrishnenduMalick/2dto3d
