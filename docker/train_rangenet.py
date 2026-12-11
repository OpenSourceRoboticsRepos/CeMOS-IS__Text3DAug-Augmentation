"""Reduced with/without-Text3DAug experiment on SemanticKITTI (OSRR replication helper).

Trains a small range-image segmentation network (SalsaNext-style U-Net on a 64 x W spherical
projection, CE + Lovasz loss) on a SemanticKITTI subset, once without and once with Text3DAug
(text3daug.SegmentationInstances, 5 instances per scan as in the paper), with the same schedule,
and evaluates per-point IoU on a validation subset of sequence 08.

The paper used Cylinder3D and SPVCNN on the full dataset; this is a deliberately small stand-in
that fits a laptop GPU in ~1 h per arm. Checkpoints every epoch; rerun the same command to resume.

  python train_rangenet.py --arm base|aug --kitti /data/kitti --meshes /data/meshes/kitti_seg_all_instance_path.pkl \
      --configs /opt/text3daug/examples/configs --out /runs/<arm> --epochs 20
"""
import argparse, glob, json, os, pickle, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

TRAIN_SEQS = ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"]
VAL_SEQS = ["08"]
CLASSES = ["car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist", "motorcyclist",
           "road", "parking", "sidewalk", "other-ground", "building", "fence", "vegetation", "trunk",
           "terrain", "pole", "traffic-sign"]
NC = 20  # 0 = ignore
MEAN = np.array([12.12, 10.88, 0.23, -1.04, 0.21], np.float32)  # range, x, y, z, remission (RangeNet++ stats)
STD = np.array([12.32, 11.47, 6.91, 0.86, 0.16], np.float32)


def speed_up_text3daug():
    """Two behaviour-preserving speed-ups of SegmentationInstances (profiled: 42% of the time in
    re-reading the same .obj with Open3D, 34% in a Python loop over ~100k sorted azimuths):
    cache read meshes per worker, and vectorise the free-gap search of search_empty_space."""
    import types
    import text3daug.segmentation_augmentation as sa
    cache, real = {}, sa.o3d

    def read_cached(path, **kw):
        if path not in cache:
            cache[path] = real.io.read_triangle_mesh(path, **kw)
        return cache[path]  # instance_aug only reads .vertices / .triangles

    sa.o3d = types.SimpleNamespace(io=types.SimpleNamespace(read_triangle_mesh=read_cached))

    def search_empty_space(self, points_polar, instance_points_polar, min_range=3, max_range=40, min_height=-0.5):
        inst_polar = instance_points_polar.copy()
        f = points_polar[(points_polar[:, 2] > min_height) & (points_polar[:, 0] < max_range) & (points_polar[:, 0] > min_range)]
        for instance in self.added_instances:
            f = np.vstack([f, instance])
        width = np.max(instance_points_polar[:, 1]) - np.min(instance_points_polar[:, 1])
        s = f[np.argsort(f[:, 1])]
        starts = np.nonzero(np.abs(np.diff(s[:, 1])) > width)[0]  # same gaps as the original loop
        if len(starts) == 0:
            return None
        start = starts[np.random.choice(len(starts))]
        inst_polar[:, 1] += s[start, 1] - np.min(inst_polar[:, 1])
        self.added_instances.append(inst_polar)
        return inst_polar

    sa.SegmentationInstances.search_empty_space = search_empty_space


def list_scans(root, seqs):
    out = []
    for s in seqs:
        for b in sorted(glob.glob(os.path.join(root, "dataset/sequences", s, "velodyne", "*.bin"))):
            lab = b.replace("velodyne", "labels").replace(".bin", ".label")
            if os.path.exists(lab):
                out.append((b, lab))
    return out


def project(xyz, rem, H, W, fov_up=3.0, fov_down=-25.0):
    fu, fd = np.radians(fov_up), np.radians(fov_down)
    r = np.linalg.norm(xyz, axis=1) + 1e-6
    yaw = -np.arctan2(xyz[:, 1], xyz[:, 0])
    pitch = np.arcsin(np.clip(xyz[:, 2] / r, -1, 1))
    u = np.clip(np.floor(0.5 * (yaw / np.pi + 1.0) * W), 0, W - 1).astype(np.int64)
    v = np.clip(np.floor((1.0 - (pitch - fd) / (fu - fd)) * H), 0, H - 1).astype(np.int64)
    order = np.argsort(r)[::-1]  # far first, so the closest point wins the pixel
    img = np.zeros((5, H, W), np.float32)
    mask = np.zeros((H, W), np.float32)
    idx = np.full((H, W), -1, np.int64)
    feats = np.stack([r, xyz[:, 0], xyz[:, 1], xyz[:, 2], rem], 1)
    img[:, v[order], u[order]] = ((feats[order] - MEAN) / STD).T
    mask[v[order], u[order]] = 1
    idx[v[order], u[order]] = order
    img *= mask[None]
    return img, mask, idx, u, v


class KittiSet(torch.utils.data.Dataset):
    def __init__(self, scans, lut, H, W, train, aug=None):
        self.scans, self.lut, self.H, self.W, self.train, self.aug = scans, lut, H, W, train, aug

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, i):
        b, l = self.scans[i]
        pts = np.fromfile(b, np.float32).reshape(-1, 4)
        raw = np.fromfile(l, np.uint32)
        sem = self.lut[raw & 0xFFFF].astype(np.int64)
        xyz, rem = pts[:, :3], pts[:, 3]
        n_added = 0
        if self.train:
            if self.aug is not None:
                n0 = xyz.shape[0]
                xyz, sem2, _, rem2 = self.aug.instance_aug(xyz.astype(np.float64), sem[:, None].copy(),
                                                           (raw >> 16)[:, None].astype(np.uint32), rem[:, None].astype(np.float64))
                sem, rem = sem2[:, 0].astype(np.int64), rem2[:, 0]
                n_added = len(self.aug.added_instances)
                xyz = xyz.astype(np.float32); rem = rem.astype(np.float32)
            # global augmentation (both arms): z-rotation, y-flip, small scaling
            a = np.random.uniform(-np.pi, np.pi)
            c, s = np.cos(a), np.sin(a)
            xyz = xyz @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32).T
            if np.random.rand() < 0.5:
                xyz[:, 1] = -xyz[:, 1]
            xyz = xyz * np.random.uniform(0.95, 1.05)
        img, mask, idx, u, v = project(xyz, rem, self.H, self.W)
        lab = np.zeros((self.H, self.W), np.int64)
        valid = idx >= 0
        lab[valid] = sem[idx[valid]]
        if self.train:
            return torch.from_numpy(img), torch.from_numpy(lab), n_added
        return torch.from_numpy(img), torch.from_numpy(u), torch.from_numpy(v), torch.from_numpy(sem)


def conv(ci, co, k=3, d=1):
    return nn.Sequential(nn.Conv2d(ci, co, k, padding=d * (k // 2), dilation=d, bias=False), nn.BatchNorm2d(co), nn.LeakyReLU(0.1, True))


class Res(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.sc = conv(ci, co, 1)
        self.a, self.b, self.c = conv(co, co), conv(co, co, 3, 2), conv(co, co, 3, 2)
        self.f = conv(3 * co, co, 1)

    def forward(self, x):
        s = self.sc(x)
        a = self.a(s); b = self.b(a); c = self.c(b)
        return s + self.f(torch.cat([a, b, c], 1))


class RangeUNet(nn.Module):
    """SalsaNext-style encoder/decoder (reduced width)."""

    def __init__(self, ci=5, nc=NC, w=(32, 64, 128, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList([Res(ci, w[0])] + [Res(w[i], w[i + 1]) for i in range(4)])
        self.dec = nn.ModuleList([Res(w[i + 1] + w[i], w[i]) for i in range(4)])
        self.drop = nn.Dropout2d(0.2)
        self.head = nn.Conv2d(w[0], nc, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < 4:
                skips.append(x)
                x = F.avg_pool2d(x, 2)
        for i in reversed(range(4)):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.head(self.drop(x))


def lovasz_softmax(probs, labels, ignore=0):
    C = probs.shape[1]
    p = probs.permute(0, 2, 3, 1).reshape(-1, C)
    l = labels.reshape(-1)
    keep = l != ignore
    p, l = p[keep], l[keep]
    losses = []
    for c in range(1, C):
        fg = (l == c).float()
        if fg.sum() == 0:
            continue
        err = (fg - p[:, c]).abs()
        err_s, perm = torch.sort(err, descending=True)
        fg_s = fg[perm]
        gts = fg_s.sum()
        inter = gts - fg_s.cumsum(0)
        union = gts + (1 - fg_s).cumsum(0)
        jac = 1.0 - inter / union
        jac[1:] = jac[1:] - jac[:-1]
        losses.append(torch.dot(err_s, jac))
    return torch.stack(losses).mean() if losses else p.sum() * 0


def evaluate(model, loader, dev):
    model.eval()
    conf = np.zeros((NC, NC), np.int64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for img, u, v, sem in loader:
            pred = model(img.to(dev)).argmax(1)[0].cpu().numpy()
            p = pred[v[0].numpy(), u[0].numpy()]
            g = sem[0].numpy()
            conf += np.bincount(g * NC + p, minlength=NC * NC).reshape(NC, NC)
    conf = conf[1:, 1:]  # drop ignore row/col (predictions of class 0 count as wrong)
    iou = np.diag(conf) / np.maximum(conf.sum(0) + conf.sum(1) - np.diag(conf), 1)
    present = conf.sum(1) > 0
    model.train()
    return iou, present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "aug"], required=True)
    ap.add_argument("--kitti", default="/data/kitti")
    ap.add_argument("--meshes", default="/data/meshes/kitti_seg_all_instance_path.pkl")
    ap.add_argument("--configs", default="/opt/text3daug/examples/configs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--no_fast_aug", action="store_true", help="use the unmodified (slower) Text3DAug code paths")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"

    cfg = yaml.safe_load(open(os.path.join(a.configs, "semantic-kitti.yaml")))
    lut = np.zeros(max(cfg["learning_map"]) + 100, np.int64)
    for k, v in cfg["learning_map"].items():
        lut[k] = v
    freq = np.zeros(NC)
    for k, v in cfg["content"].items():
        freq[lut[k]] += v
    cw = 1.0 / np.sqrt(freq + 1e-3); cw[0] = 0; cw = cw / cw[1:].mean()

    aug = None
    if a.arm == "aug":
        import text3daug
        if not a.no_fast_aug:
            speed_up_text3daug()
        scanner = yaml.safe_load(open(os.path.join(a.configs, "kitti_scanner.yaml")))
        d = pickle.load(open(a.meshes, "rb"))
        keys = [k for k in d if isinstance(k, int)]
        aug = text3daug.SegmentationInstances(scanner_config=scanner, instance_dict=d, instance_list=keys,
                                              instance_weights=[1.0 / len(keys)] * len(keys),
                                              rem_path=os.path.join(a.configs, "remission_kitti.txt"), add_num=5)
        print("Text3DAug classes:", {CLASSES[k - 1]: len(d[k]) for k in keys}, "meshes")

    tr = list_scans(a.kitti, TRAIN_SEQS)
    if a.max_train:
        tr = tr[:a.max_train]
    va = list_scans(a.kitti, VAL_SEQS)
    print(f"arm={a.arm} train scans={len(tr)} val scans={len(va)} res={a.H}x{a.W} bs={a.bs} epochs={a.epochs}", flush=True)
    wi = lambda w: np.random.seed((torch.initial_seed() + w) % 2**32)
    tl = torch.utils.data.DataLoader(KittiSet(tr, lut, a.H, a.W, True, aug), batch_size=a.bs, shuffle=True, drop_last=True,
                                     num_workers=a.workers, worker_init_fn=wi, persistent_workers=True, prefetch_factor=4)
    vl = torch.utils.data.DataLoader(KittiSet(va, lut, a.H, a.W, False), batch_size=1, num_workers=4)

    model = RangeUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=max(0.05, 3.0 / total))
    scaler = torch.amp.GradScaler()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev), ignore_index=0)
    ep0, hist = 0, []
    ck = os.path.join(a.out, "last.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); ep0, hist = s["epoch"], s["hist"]
        print("resumed at epoch", ep0)
    t0 = time.time()
    for ep in range(ep0, a.epochs):
        te, tot_loss, n, n_inst = time.time(), 0.0, 0, 0
        for img, lab, na in tl:
            img, lab = img.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(img)
            out = out.float()
            loss = crit(out, lab) + lovasz_softmax(F.softmax(out, 1), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot_loss += loss.item(); n += 1; n_inst += int(na.sum())
        rec = {"epoch": ep + 1, "loss": tot_loss / n, "inserted_instances": n_inst, "epoch_s": time.time() - te}
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            iou, present = evaluate(model, vl, dev)
            rec["miou"] = float(iou[present].mean() * 100)
            rec["iou"] = {c: round(float(x) * 100, 2) for c, x in zip(CLASSES, iou)}
            rec["present"] = [c for c, p in zip(CLASSES, present) if p]
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "hist": hist}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    last = hist[-1]
    print(f"[train] arm={a.arm} FINAL mIoU={last['miou']:.2f} ({len(last['present'])} classes present in val)")
    print("[train] per-class IoU:", json.dumps(last["iou"]))


if __name__ == "__main__":
    main()
