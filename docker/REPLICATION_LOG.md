---
venue: IROS
year: 2024
repo: CeMOS-IS__Text3DAug-Augmentation
url: https://github.com/CeMOS-IS/Text3DAug-Augmentation
commit: 095f2c2
paper: "Text3DAug – Prompted Instance Augmentation for LiDAR Perception"
languages: Python, C++ (Cython ray tracer)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo_check.py, docker/train_rangenet.py, docker/run_experiment.sh, docker/kitti_zip_index.py, docker/kitti_fetch_subset.py
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "optional (augmentation demo is CPU-only; the with/without training experiment uses the GPU)"
data: "downloaded: README KITTI mini set (3 scans) + released Instance_Meshes_mini (1 mesh per class, 17 MB); SemanticKITTI subset for training (every 10th scan of seqs 00-10, 2330 scans, 4.6 GB via HTTP range requests, + labels 179 MB)"
demo: run SegmentationInstances and DetectionInstances headless on the README's KITTI mini set and check inserted instances/labels/boxes; then train a small range-image segmentation net with vs without Text3DAug (2 seeds each) on a SemanticKITTI subset
run_command: "docker build -t osrr/cemos-is__text3daug-augmentation:demo . && docker run --rm osrr/cemos-is__text3daug-augmentation:demo; KITTI=<kitti> MESHES=<meshes> RUNS=<runs> bash docker/run_experiment.sh"
result: partial
result_detail: "augmentation demo PASS (3 scans, 15 ray-traced instances / 3170 labelled points and 15 boxes inserted); reduced training (range-image U-Net, 10% of SemanticKITTI, 25 epochs, 1 released mesh per class, 2 seeds): mIoU 46.46 with Text3DAug vs 46.46 without (paper: +3.10 Cylinder3D, +1.46 SPVCNN); bicycle +7.5 and bicyclist +5.5 IoU, truck -4.0, other-vehicle -3.4, thing-class mIoU +0.5"
fixes: "open3d 0.13 has no wheel for Python 3.11, used 0.18; pip install --no-build-isolation (setup.py imports numpy/Cython); mesh download needs the Nextcloud share cookie, then public.php/dav/files/<token>?accept=zip; KITTI 80 GB velodyne zip read by HTTP range requests (stored members) to fetch only a 10% subset; training-side speed-ups of the augmentation (mesh cache, vectorised free-gap search, same behaviour) to make it 2.5x faster"
image_size: 8.3 GB
build_minutes: 8
work_minutes: 100
date: "2026-12-11"
---

## Summary

Earlier run (2026-12-06) logged `skipped_nn` because the paper's claim needs network training; this
rerun on the training machine does that training in reduced form.

Text3DAug places text-to-3D-generated object meshes into LiDAR scans (free-space search in polar
coordinates, ground alignment, ray tracing with the HDL-64E model, noise/dropout, occlusion removal) as
extra instances for segmentation or detection training. The library builds and runs in Docker, and the
headless demo on the README's KITTI mini set passes for both the segmentation and detection variants.

The paper's claim is a gain in mIoU after training with the augmentation (SemanticKITTI: Cylinder3D
61.70 -> 64.80, SPVCNN 63.72 -> 65.18). I trained a small range-image segmentation network with and
without Text3DAug, with the same schedule, on 10% of SemanticKITTI (2 seeds per arm, ~3.4 GPU-h in
total). mIoU was the same in both arms (46.46 vs 46.46). Text3DAug raised the IoU of bicycle (+7.5) and
bicyclist (+5.5) consistently in both seeds, but lowered truck (-4.0) and other-vehicle (-3.4). The run
is far from the paper's setup: the only public meshes are 1 per class (the paper used 1000 per class),
and the network and data are smaller. So this neither confirms nor refutes the paper's gain. Result
`partial`.

## Repository

HEAD 095f2c2 (upstream unchanged): `text3daug/` (segmentation and detection augmentation, polar helpers,
C++ BVH ray tracer with a Cython wrapper), `examples/` (example.py with Open3D windows, pickle_file.py,
configs for SemanticKITTI/nuScenes, remission samples), setup.py. No networks or training pipeline; the
paper used Cylinder3D, SPVCNN (2DPASS repo) and OpenPCDet. The meshes come from a separate generation
repo (CeMOS-IS/Text3DAug-Generation: Point-E/Shap-E/One-2-3-45 + CLIP scoring). The README links only an
example set.

## Steps

1. **Data availability.** The README's mesh link is a public Nextcloud share (no password). The plain
   `/download` returns 303, and the WebDAV path needs the share-page session cookie. With the cookie, the folder
   zip (17 MB) contains `Instance_Meshes_mini.zip`, which holds **one mesh per class** (bicycle,
   bicyclist, bus, car, construction_vehicle, motorcycle, motorcyclist, other_vehicle, pedestrian,
   truck) plus clip.txt. The paper's 1000 meshes per class are not released. SemanticKITTI labels
   (179 MB) download without login. The KITTI velodyne zip (80 GB, S3) supports range requests and
   stores members uncompressed. I read its central directory (43,574 entries, zip64) and fetched only
   every 10th scan of sequences 00-10: 1922 train scans and 408 val scans of seq 08, 4.6 GB. The link
   ran at ~3.5 MB/s, so the download took ~25 min.
2. **Docker.** `Dockerfile` on pytorch 2.5.1/CUDA 12.4 runtime plus build-essential. The README pins
   open3d 0.13, which has no Python 3.11 wheel, so the image uses 0.18. `pip install -e .` needs
   `--no-build-isolation` because setup.py imports numpy and Cython at top level. setup.py compiles with
   `-march=native`, so the image is tied to the build host's CPU. Build took ~8 min, mostly the 400 MB
   open3d wheel at 1.3 MB/s.
3. **Demo** (`docker/run_demo.sh` + `docker/demo_check.py`). Downloads the mini set and meshes, runs
   `pickle_file.py` for the segmentation and detection mappings, then runs both `instance_aug` variants
   on each scan without Open3D windows and checks the arrays. Writes top-view PNGs to `/out`. In the
   PNGs the inserted vehicles show up as L-shaped ray-traced returns, with the shadow cut out of the
   original scan behind them.
4. **Training experiment** (`docker/train_rangenet.py`, `docker/run_experiment.sh`).
   Cylinder3D/SPVCNN on full SemanticKITTI takes GPU-days, so I wrote a small stand-in:
   - Network: SalsaNext-style residual U-Net (widths 32-256) on a 64x2048 spherical projection
     (range, xyz, remission). Loss: weighted CE + Lovasz. AdamW, one-cycle LR 2e-3, batch 8, AMP,
     25 epochs.
   - Both arms get random z-rotation, y-flip and scaling.
   - The aug arm also runs `text3daug.SegmentationInstances` online in the DataLoader workers. It uses the
     paper's settings (`add_num=5`, p_noise 0.6, p_drop 0.1) and inserts ~4.3 instances per scan
     (8,300 per epoch) over the 8 SemanticKITTI thing classes (bus mesh -> other-vehicle).
   - Evaluation: per-point IoU on the 408 seq-08 scans (each point takes the label of its pixel).
   - Profiling showed 42% of the augmentation time spent re-reading the same .obj with Open3D, and 34% in
     a Python loop over ~100k sorted azimuths in `search_empty_space`. The training script therefore
     caches meshes and vectorises that loop. Both changes keep the behaviour (`--no_fast_aug` disables
     them). This took the aug arm from ~5 to ~13 scans/s on 15 workers. The aug arm stays CPU-bound:
     140 s/epoch against 62 s/epoch for the baseline.
   - First smoke run crashed with a OneCycleLR ZeroDivisionError for tiny step counts (`pct_start`
     fixed). Files written as root by the first smoke run led me to use `--user`.

## Result

Demo:

```
[seg] scan 0: 124668 -> 124337 pts, +5 instances, 924 new pts {'car': 529, 'motorcycle': 92, 'other-vehicle': 303}, range 22.7-40.1 m, arrays consistent=True, 0.95s
[det] scan 0: 124668 -> 124559 pts, 5 new boxes, classes [6, 6, 1, 1, 1], first box [-20.4, -19.69, -0.7, 1.12, 0.78, 1.71, 0.83]
...
[demo] 3 scans: 15 instances / 3170 points inserted (seg), 15 boxes (det), mean seg-aug time 0.83s/scan
[demo] RESULT: PASS
```

Training (seq 08 subset, final epoch 25; mIoU over 19 classes):

| run | seed 0 | seed 1 | mean | thing-class mIoU (8) |
|---|---|---|---|---|
| baseline | 46.08 | 46.85 | 46.46 | 35.26 |
| + Text3DAug | 46.18 | 46.75 | 46.46 | 35.74 |
| paper (C3D / SPVCNN, full data, 1000 meshes/class) | | | +3.10 / +1.46 | |

Per-class IoU, mean of 2 seeds (baseline -> Text3DAug):

- Gains: bicycle 20.7 -> 28.2 (+7.5), bicyclist 53.2 -> 58.7 (+5.5), person 37.0 -> 37.8 (+0.8).
- Losses: car 83.1 -> 82.4 (-0.7), motorcycle 20.1 -> 18.3 (-1.8), truck 38.2 -> 34.2 (-4.0),
  other-vehicle 29.8 -> 26.4 (-3.4).
- Motorcyclist: 0 in both arms (almost absent from seq 08).
- Stuff classes: within about ±1, except parking -2.2.

The baseline's seed-to-seed spread is 0.8 mIoU, which is about the size of the differences above.
Bicycle and bicyclist improve in both seeds by more than that spread.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/CeMOS-IS__Text3DAug-Augmentation.git
cd CeMOS-IS__Text3DAug-Augmentation
docker build -t osrr/cemos-is__text3daug-augmentation:demo .
docker run --rm --name osrr_text3daug -v <out>:/out osrr/cemos-is__text3daug-augmentation:demo   # [demo] RESULT: PASS
```

Training experiment (needs ~5 GB of data and ~3.5 GPU-h on an RTX 3080 Laptop):

```
python3 docker/kitti_zip_index.py https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip <kitti>/velo_index.tsv
python3 docker/kitti_fetch_subset.py <kitti>/velo_index.tsv <kitti>          # every 10th scan, seqs 00-10
wget -P <kitti> http://www.semantic-kitti.org/assets/data_odometry_labels.zip && unzip -d <kitti> <kitti>/data_odometry_labels.zip
# meshes: unpack Instance_Meshes_mini into <meshes>, then
docker run --rm -v <meshes>:/data/meshes -w /data/meshes osrr/cemos-is__text3daug-augmentation:demo \
  python /opt/text3daug/examples/pickle_file.py --mesh_path /data/meshes/Instance_Meshes_mini/ \
  --config /opt/text3daug/examples/configs/kitti_prompt_to_label_mapping_segmentation.yaml --name kitti_seg
KITTI=<kitti> MESHES=<meshes> RUNS=<runs> EPOCHS=25 bash docker/run_experiment.sh   # base/aug x seeds 0,1; resumable
```

## Limitations / notes

- This is not the paper's experiment. The differences:
  - Meshes: 1 public mesh per class instead of 1000 generated ones. I did not run the separate
    generation repo, which needs SDXL/Shap-E etc.
  - Network: a small range-image net instead of Cylinder3D/SPVCNN.
  - Data: 10% of the training scans and 10% of seq 08.
  - Schedule: 25 epochs.

  With a single mesh per class, the network sees the same object shape thousands of times. This may
  explain the losses on truck and other-vehicle: one bus mesh stands in for all of other-vehicle.
- `pickle_file.py` prints its summary through `label_mapping` (a module-level global), so the class
  names in its printout are repeated or wrong. The pickle itself is correct.
- In the README's mapping, the `other_vehicle` and `construction_vehicle` mesh folders are not used for
  SemanticKITTI. Only `bus` maps to other-vehicle (5).
- `__init__.py` lists `"Detectionnstances"` in `__all__` (typo). Harmless for `text3daug.DetectionInstances`.
- The detection variant was only exercised in the demo (new boxes returned). No detector was trained.
