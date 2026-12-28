# SmartDepth3D v2 (hole-budgeted conversion)
Code behind the IEEE Access manuscript.

    pip install torch transformers opencv-python-headless numpy numba scipy
    python convert.py input.mp4 out --budget 0.01 --max-parallax 0.03
    python test_bound.py

- `core.py`: renderer, hole bound, budget solver, depth stabilizer, snapping, filling.
- `convert.py`: video in, `anaglyph.mp4` and `side_by_side.mp4` out (no audio copy).
- `evaluation/`: scripts used for the paper. They were run from one working folder with fixed local paths (`data/`, `out/`, `sd3d/`), so adjust the paths before reuse. `pipe.py` imports the released v1 code as the baseline.
- `results/`: raw per-clip numbers from which all tables and figures are generated.

Test clips: `getta2.py` (TartanAir) and `getk.py` (KITTI raw) list the source sequences. 40 consecutive frames from the middle of each sequence.
Development clips: carwelding, gascola, office2, oldtown; KITTI 2011_09_26 drives 0005, 0036, 0101. All others are held out.

## New in v2.1.0
Method and converter are unchanged. Added the analyses behind the transfer-curve, strength, temporal, disparity-statistics, sensitivity and stage figures:
- `evaluation/extra.py test|dev`: held-out analyses / parameter sweeps on the development clips; `sens_lpips.py`: LPIPS of the sweep images.
- `evaluation/profile_row.py`, `figs2.py`, `stagefig.py`: plots.
- `results/extra_test.json`, `extra_dev.json`, `sens_lpips.json`, `profile.json`: raw numbers.
- `evaluation/eta.py` (hole budget sweep), `rt2.py` (runtime per stage and resolution), `figs3.py` (adaptive parallax, temporal stability, budget and runtime figures); results in `eta.json` and `rt2_1.json` to `rt2_3.json`. The runtime numbers of the paper are medians of these three runs and replace `rt.json`.
