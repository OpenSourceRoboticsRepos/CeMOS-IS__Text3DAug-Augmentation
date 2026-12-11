# CLAUDE.md

## What this is

Text3DAug (IROS 2024, CeMOS / HS Mannheim): an instance augmentation for LiDAR perception.
Object meshes generated from text prompts (text-to-3D, separate repo `CeMOS-IS/Text3DAug-Generation`)
are placed into a LiDAR scan at a free spot (polar-coordinate search between 3 and 40 m), dropped to
ground level, ray-traced with the sensor model (64 beams x 4000 columns for the HDL-64E), noised,
partially dropped, and the occluded original points behind them removed. Segmentation mode returns the
new points with semantic/instance labels; detection mode returns new boxes. It is a plug-in for an
external training pipeline (the paper used Cylinder3D, SPVCNN and OpenPCDet); no networks are included.

## Layout

- `text3daug/segmentation_augmentation.py`: `SegmentationInstances.instance_aug(xyz, sem, inst, feat)`
- `text3daug/detection_augmentation.py`: `DetectionInstances.instance_aug(xyz, feat)` -> new boxes, classes
- `text3daug/raytrace_operations.py` + `raytracer/` (C++ BVH ray tracer, Cython wrapper `RayTracerCython.pyx`)
- `examples/example.py` (Open3D windows), `examples/pickle_file.py` (class -> mesh list pickle, optional CLIP top-k),
  `examples/configs/` (SemanticKITTI / nuScenes label maps, scanner configs, remission samples)

## Build / run (native)

`pip install -e .` (needs numpy + Cython already installed; compiles with `-march=native`), `pip install open3d`.

## Docker (OSRR replication)

- `Dockerfile`: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime + build-essential + open3d 0.18, builds the Cython ray tracer.
- `docker/run_demo.sh` (default CMD): downloads the README's KITTI mini set and the released `Instance_Meshes_mini`
  meshes, runs `pickle_file.py`, then `docker/demo_check.py` runs both augmentations headless on every scan and prints
  `[demo] RESULT: PASS|FAIL`. Mount `-v <dir>:/out` for top-view PNGs.
- `docker/train_rangenet.py`: reduced with/without experiment (small range-image U-Net, SemanticKITTI subset,
  `--arm base|aug`), GPU, resumable from `<out>/last.pt`.
- `docker/kitti_zip_index.py` + `docker/kitti_fetch_subset.py`: download every 10th SemanticKITTI scan (train seqs + seq 08) from the stored KITTI
  odometry velodyne zip with HTTP range requests (~4.6 GB instead of 80 GB).

```
docker build -t osrr/cemos-is__text3daug-augmentation:demo .
docker run --rm --name osrr_text3daug osrr/cemos-is__text3daug-augmentation:demo
```
