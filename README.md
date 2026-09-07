# CFO demo for tri-axis MFL signals

This repository provides a minimal, training-free demonstration of the
channel-feature-oriented (CFO) detector for local-flaw localization in steel
wire ropes. It accompanies the ICASSP 2027 submission *From Time to Channels:
Robust and Efficient Local Flaw Detection in Steel Wire Ropes Using Tri-Axis
MFL Signals*.

Only one real MFL segment is included. The complete experimental dataset is
not part of this repository.

## Included example

`data/cfo_example.npz` contains a single 1,801-sample segment measured by a
32-channel tri-axis Hall-sensor array. Its arrays are:

- `raw_mfl`: MFL signal with shape `(1801, 3, 32)` for sample, axis, and channel;
- `ground_truth_interval`: the annotated LF sample interval in local coordinates;
- `source_sample_range`: the crop boundaries in the source recording.

The segment was cropped from one recording acquired on the real inspection
equipment. It is released solely as a compact reproducibility example.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 cfo_demo.py
```

The demo performs the complete CFO sequence used in the paper:

1. temporal median detrending and robust trace normalization;
2. circular channel-domain high-pass filtering;
3. circular Gaussian matched filtering;
4. spatially co-located tri-axis fusion;
5. centered RMS integration, quantile thresholding, and interval localization.

It writes `outputs/cfo_demo.svg` and `outputs/cfo_demo.json`. For the packaged
sample, the detected LF sample interval should overlap the annotation with a
temporal IoU greater than 0.8.

## Parameters

The demo uses the paper settings: a 201-sample median window, two removed
circular modes, Gaussian width `2.5`, alignment radius `2`, 51-sample RMS
window, threshold quantile `0.925`, and minimum duration of 40 samples.
