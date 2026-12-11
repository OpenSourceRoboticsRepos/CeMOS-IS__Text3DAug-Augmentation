# Read the central directory of a remote zip via HTTP range requests; write name,offset,csize,usize,method TSV.
import struct, subprocess, sys
URL, OUT = sys.argv[1], sys.argv[2]
def rng(a, b):
    return subprocess.run(["curl", "-s", "-r", f"{a}-{b}", URL], capture_output=True, check=True).stdout
size = int([l for l in subprocess.run(["curl", "-sI", URL], capture_output=True, text=True).stdout.splitlines() if l.lower().startswith("content-length")][0].split()[1])
tail = rng(size - 65536, size - 1)
i = tail.rfind(b"PK\x06\x07")  # zip64 locator
eocd64_off = struct.unpack("<Q", tail[i + 8:i + 16])[0]
e = rng(eocd64_off, eocd64_off + 55)
n, cdsize, cdoff = struct.unpack("<QQQ", e[32:56])
print("entries", n, "cd size", cdsize, file=sys.stderr)
cd = rng(cdoff, cdoff + cdsize - 1)
p = 0
with open(OUT, "w") as f:
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode()
        ex = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q < len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4]); d = ex[q + 4:q + 4 + hl]; r = 0
            if hid == 1:
                if usz == 0xFFFFFFFF: usz, = struct.unpack("<Q", d[r:r + 8]); r += 8
                if csz == 0xFFFFFFFF: csz, = struct.unpack("<Q", d[r:r + 8]); r += 8
                if off == 0xFFFFFFFF: off, = struct.unpack("<Q", d[r:r + 8]); r += 8
            q += 4 + hl
        f.write(f"{name}\t{off}\t{csz}\t{usz}\t{method}\n")
        p += 46 + nl + el + cl
