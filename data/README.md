# Dataset v678

The supplied bundle describes LeRobot v3.0 dataset v678: 83 episodes (v6: 0–39, v7: 40–66, v8: 67–82), 99,014 frames at 15 fps. It includes 10,267 selected training samples and 33,509 full labeled samples; labeling scripts and the training subset are in this repository under `data/v678/labeling/`.

This GitHub update omits the full raw dataset: 83 Parquet episode files and 166 MP4 camera videos (about 5.5 GB combined). Store these on an approved dataset host and add its stable versioned link and checksum here before expecting a complete training reproduction. Do not treat the partial repository copy as a complete LeRobot dataset.

**Metadata caveat:** the original `data/v678/meta/info.json` is carried over from v6 and says 40 episodes / 36,086 frames. Those totals are stale for v678. The source bundle's README gives the v678 totals above; regenerate and validate release-specific metadata before downstream tools rely on `info.json`.

