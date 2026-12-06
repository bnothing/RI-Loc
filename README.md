# RI-Loc

Official project page for **RI-Loc**, a ray-intersection-based approach for
ground-to-satellite cross-view localization.

> **Release scope:** This version provides inference and localization evaluation
> on VIGOR. Training code and other datasets are not included in this release.

## Overview

RI-Loc localizes a ground-view panorama in a satellite reference image. The
pipeline slices and rotates the input images, extracts direction-aware
cross-view features, estimates correspondences and viewing directions, and
merges them into a shared reference image space. The final location is obtained
by sampling localization hypotheses and finding the most consistent ray
intersection.

<p align="center">
  <img src="figures/overview.jpg" alt="Overview of the RI-Loc pipeline" width="90%">
</p>

## Key Idea: Ray Intersection

Cross-view matches can be unreliable because of large viewpoint changes and
depth ambiguity. RI-Loc represents matched features as viewing-direction rays
and determines the camera location from their intersections. During training,
feature-level ray supervision provides dense geometric constraints. During
localization, intersections from multiple viewing directions yield a robust
position estimate.

<p align="center">
  <img src="figures/Ray-Inter.jpg" alt="Ray intersection and feature-level ray supervision" width="90%">
</p>

## Qualitative Results

The examples below visualize cross-view feature correspondences and localization
results. Green lines and arrows indicate the predicted feature matches and
viewing directions. The yellow circle denotes the predicted location, while the
blue triangle denotes the ground-truth location.

<p align="center">
  <img src="figures/res-c.jpg" alt="Qualitative localization results" width="90%">
</p>

## Code Release

The directory layout follows the research project: `model/`, `dataset/`,
`att_layers/` and `utils/`. `evaluate.py` is the evaluation entry point and calls
`CV_Match_Slice_Emb_Ori.localizaiton()`.

The localization call receives image features and slice coordinates. Inference
does not require depth maps or ground-truth position/yaw. All matches with finite
viewing and satellite coordinates form valid rays. Ground truth is used afterwards
to compute errors.

## Environment

Use a dedicated environment. The baseline components checked locally are Python
3.9, PyTorch 2.2.2+cu118, torchvision 0.17.2+cu118 and MMCV-full 1.7.2.

```bash
conda create -n ri-loc python=3.9 pip -y
conda activate ri-loc
python -m pip install torch==2.2.2 torchvision==0.17.2 \
    --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

MMCV-full must have its compiled operations built for the selected PyTorch/CUDA
combination. Install/build that dependency with your CUDA toolkit if pip cannot
find a compatible wheel. The release imports `mmcv.ops.MultiScaleDeformableAttention`;
`mmcv-lite` does not supply its compiled operations. xFormers is optional: the
included DINOv2 code falls back to PyTorch attention when xFormers is absent.

## VIGOR Data

Download the dataset from the [official VIGOR repository](https://github.com/Jeff-Zilence/VIGOR/blob/main/data/DATASET.md).

Download the `slice_file` directory from [Hugging Face](https://huggingface.co/datasets/xmt321/VIGOR) and place it under the VIGOR dataset root.

Use the prepared VIGOR directory from the RI-Loc evaluation pipeline:

```text
VIGOR/
  splits__corrected/<city>/pano_label_balanced__corrected.txt
  splits__corrected/<city>/same_area_balanced_test__corrected.txt
  slice_file/slice_ind.npy
  slice_file/<city>/orientation_rand.txt
  <city>/panorama/<panorama filename>
  <city>/satellite/<satellite filename>
```

## Weights

Download the pretrained RI-Loc weights from [Hugging Face](https://huggingface.co/xmt321/RI-Loc/tree/main/checkpoints).
For VIGOR evaluation, download the corresponding checkpoint and pass its local path via `--pretrain`.

Provide the VIGOR `CV_Match_Slice_Emb_Ori` checkpoint via `--pretrain`. Bare state
dictionaries and `{'state_dict': ...}` wrappers are supported, including the DDP
`module.` prefix. Loading is strict so that mismatched networks cannot silently
run with random parameters. RI-Loc weights are not bundled in Git.

The separate DINOv2 ViT-L/14 weights are read from the standard torch.hub cache or
downloaded on first use. For offline evaluation pass
`--dinov2_weights /path/to/dinov2_vitl14_pretrain.pth`.

## Evaluation

```bash
bash test.sh /path/to/VIGOR /path/to/checkpoint_best.pth
```

Equivalent direct call:

```bash
python evaluate.py --data_root /path/to/VIGOR \
    --pretrain /path/to/checkpoint_best.pth \
    --data_area crossarea --savename cross_dgloc_ori_45 \
    --rotate --ori_range 45 --slice_num 2 \
    --ray_thr 4. --rot_search_range 5. --rot_search_step 0.5
```

For a short check append `--max_samples 5 --num_workers 0`. Evaluation processes
one panorama at a time; `--feature_batch_size` controls the number of slice images
sent through DINOv2 together. For north-aligned input use
`--known_orientation --ori_range 0` instead of `--rotate`.

Sampling uses `[-rot_search_range, +rot_search_range)`; a zero range samples only
the predicted heading. The best candidate's heading and inlier mask are saved.
Default angular coverage uses 2-degree bins over 360 degrees, as in the current
research code. It is saved as a fraction in `[0,1]`, like the inlier ratio.

Outputs go to `checkpoints/<savename>/` (or `--output_dir`):

- `results.txt`: per-panorama position/yaw error, inlier ratio, angular coverage,
  ray counts, prediction/GT coordinates and localization status.
- `summary.json`: mean/median position error, recall below 1/3/5 meters, yaw errors,
  failure counts and the complete evaluation configuration.
- `evaluate.log`: progress and final metrics.

Failed intersections are saved with infinite position error and count as misses
in recall. Non-finite aggregate metrics are `null` in JSON; explicitly named
success-only statistics are also provided. Do not mix those with all-sample scores.

Run the focused checks with `python -m unittest discover -s tests -v`.

## Citation
```bibtex
@article{XIONG202755,
title = {RI-Loc: Cross-view localization via fine-grained matching and robust ray intersection},
journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
volume = {244},
pages = {55-69},
year = {2027},
issn = {0924-2716},
doi = {https://doi.org/10.1016/j.isprsjprs.2026.11.035},
url = {https://www.sciencedirect.com/science/article/pii/S0924271626005915},
author = {Mingtao Xiong and Yongjun Zhang and Dong Wei and Zhi Zheng and Yongxiang Yao and Mengxin Wang and Qiong Wu and Xuejun Huang and Panwang Xia and Yi Wan},
}
```
## License

See `LICENSE` and `THIRD_PARTY_NOTICES.txt`. Copyright notices in bundled backbone
and attention code are retained. Dataset files and pretrained weights are separate
from this source release.
