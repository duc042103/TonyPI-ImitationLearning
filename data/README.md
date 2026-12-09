# StairCmd v1 dataset

This repository contains the complete supplied LeRobot v3.0 dataset at `data/staircmd_v1/dataset/`: 83 episodes (v6: 0–39, v7: 40–66, v8: 67–82), 99,014 frames at 15 fps, 83 Parquet episode files, and 166 MP4 camera videos (about 5.4 GB total). The selected 10,267 training samples, all 33,509 labeled samples, and labeling scripts are also included in the StairCmd v1 source tree.

MP4 and Parquet files are stored with Git LFS. Install Git LFS before cloning, then run `git lfs pull` to download the dataset objects. The tracked files are listed by `git lfs ls-files`; `data/staircmd_v1/SHA256SUMS` records checksums for the dataset and selected model artifacts.

**Metadata caveat:** the original `data/staircmd_v1/dataset/meta/info.json` is carried over from v6 and says 40 episodes / 36,086 frames. Those totals are stale for StairCmd v1. The supplied dataset README gives the release totals above; regenerate and validate release-specific metadata before downstream tools rely on `info.json`.
