# Fetch selected members of the stored (uncompressed) KITTI velodyne zip with HTTP range requests.
import os, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"
idx, outroot = sys.argv[1], sys.argv[2]
TRAIN = ["00","01","02","03","04","05","06","07","09","10"]
jobs = []
for line in open(idx):
    name, off, csz, usz, m = line.rstrip("\n").split("\t")
    if not name.endswith(".bin"): continue
    seq = name.split("/")[2]; fid = int(name[-10:-4])
    if (seq in TRAIN or seq == "08") and fid % 10 == 0:
        jobs.append((name, int(off), int(csz)))
print(len(jobs), "files", sum(j[2] for j in jobs) / 1e9, "GB", flush=True)
def get(j):
    name, off, csz = j
    out = os.path.join(outroot, name)
    if os.path.exists(out) and os.path.getsize(out) == csz: return 0
    for _ in range(5):
        b = subprocess.run(["curl", "-s", "--max-time", "300", "-r", f"{off}-{off + 30 + 512 + csz}", URL], capture_output=True).stdout
        if len(b) < 30 or b[:4] != b"PK\x03\x04": continue
        nl, el = struct.unpack("<HH", b[26:30]); s = 30 + nl + el
        d = b[s:s + csz]
        if len(d) == csz: break
    else:
        print("FAIL", name, flush=True); return 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "wb") as f: f.write(d)
    os.replace(out + ".tmp", out); return 0
done = 0
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(get, jobs):
        done += 1
        if done % 100 == 0: print(done, flush=True)
print("DONE", flush=True)
