"""Run Text3DAug (segmentation + detection) on the KITTI mini set and check the output.
Equivalent to examples/example.py (both branches) without the Open3D windows."""
import argparse, os, pickle, sys, time
import numpy as np, yaml
sys.path.insert(0, "/opt/text3daug/examples")
import text3daug
from helpers.kitti_miniset import SemanticKITTIMiniset

ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); np.random.seed(a.seed)
cfg = lambda f: os.path.join(a.root, "configs", f)
scanner = yaml.safe_load(open(cfg("kitti_scanner.yaml")))
names = {1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle", 6: "person", 7: "bicyclist", 8: "motorcyclist"}
ok = True

def make(cls, pkl):
    d = pickle.load(open(os.path.join(a.root, pkl), "rb"))
    keys = [k for k in d.keys() if isinstance(k, int)]
    return cls(scanner_config=scanner, instance_dict=d, instance_list=keys,
               instance_weights=[1.0 / len(keys)] * len(keys), rem_path=cfg("remission_kitti.txt"), visualize=False), d

seg, _ = make(text3daug.SegmentationInstances, "kitti_seg_all_instance_path.pkl")
det, ddet = make(text3daug.DetectionInstances, "kitti_det_all_instance_path.pkl")
os.makedirs(a.out, exist_ok=True) if a.out and os.access(os.path.dirname(a.out) or "/", os.W_OK) else None
tot_inst = tot_pts = tot_box = 0; times = []
for i, (lidar, sem, inst) in enumerate(SemanticKITTIMiniset(a.root)):
    t = time.time()
    xyz, sem2, inst2, rem = seg.instance_aug(lidar[:, :3], sem, inst, lidar[:, 3:])
    times.append(time.time() - t)
    n_new_inst = len(np.unique(inst2)) - len(np.unique(inst))
    new_mask = np.isin(inst2[:, 0], np.setdiff1d(np.unique(inst2), np.unique(inst)))
    added = new_mask.sum(); tot_inst += n_new_inst; tot_pts += added
    cls_added = {names.get(int(c), c): int((sem2[new_mask, 0] == c).sum()) for c in np.unique(sem2[new_mask, 0])}
    consistent = xyz.shape[0] == sem2.shape[0] == inst2.shape[0] == rem.shape[0]
    rng = np.linalg.norm(xyz[new_mask, :2], axis=1) if added else np.array([0])
    print(f"[seg] scan {i}: {lidar.shape[0]} -> {xyz.shape[0]} pts, +{n_new_inst} instances, {added} new pts {cls_added}, "
          f"range {rng.min():.1f}-{rng.max():.1f} m, arrays consistent={consistent}, {times[-1]:.2f}s")
    ok &= consistent and n_new_inst >= 1 and added > 0 and set(np.unique(sem2[new_mask, 0])) <= set(names)
    xyz_d, boxes, cls_d, rem_d = det.instance_aug(lidar[:, :3], lidar[:, 3:])
    boxes = np.asarray(boxes); tot_box += len(boxes)
    print(f"[det] scan {i}: {lidar.shape[0]} -> {xyz_d.shape[0]} pts, {len(boxes)} new boxes, classes {list(map(int, cls_d))}"
          + (f", first box {np.round(boxes[0], 2).tolist()}" if len(boxes) else ""))
    ok &= len(boxes) >= 1 and xyz_d.shape[0] == rem_d.shape[0]
    if a.out and os.path.isdir(a.out):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(xyz[~new_mask, 0], xyz[~new_mask, 1], s=0.05, c="0.6")
        ax.scatter(xyz[new_mask, 0], xyz[new_mask, 1], s=1, c=sem2[new_mask, 0], cmap="tab10", vmin=0, vmax=9)
        ax.set_xlim(-45, 45); ax.set_ylim(-45, 45); ax.set_aspect("equal"); ax.set_title(f"scan {i}: inserted {cls_added}")
        fig.savefig(os.path.join(a.out, f"seg_scan{i}.png"), dpi=100); plt.close(fig)
        np.savetxt(os.path.join(a.out, f"seg_scan{i}.txt"), np.hstack([xyz, rem, sem2]), fmt="%.3f")
print(f"[demo] {i + 1} scans: {tot_inst} instances / {tot_pts} points inserted (seg), {tot_box} boxes (det), "
      f"mean seg-aug time {np.mean(times):.2f}s/scan")
print("[demo] RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
