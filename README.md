# RI-Loc

Official project page for **RI-Loc**, a ray-intersection-based approach for
ground-to-satellite cross-view localization.

> **Release status:** The paper is currently under review. The source code,
> pretrained models, and detailed instructions will be made publicly available
> after the paper is accepted.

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

This repository currently serves as the project page for the paper. After
acceptance, we plan to release before 2027.01:

- Training and evaluation code
- Pretrained model checkpoints
- Dataset preparation instructions
- Reproduction scripts and configuration files

Please check this repository for future updates.

## Citation

Citation information will be added after the paper is accepted.

## License

The license will be provided together with the source-code release.
