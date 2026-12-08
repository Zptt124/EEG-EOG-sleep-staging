"""D（12-09）：从 Zenodo 的 DOD zip 里只取一个 h5（HTTP 字节区间读中央目录，再并行下载该成员）。用于核对标签对齐，不跑模型。"""
import io, struct, subprocess, sys, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/records/15900394/files/{}?download=1"

def rng(name, a, b):
    for _ in range(8):
        r = subprocess.run(["curl", "-s", "-L", "--max-time", "900", "-r", f"{a}-{b}", URL.format(name)], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1:
            return r.stdout
    raise RuntimeError(f"range {a}-{b} failed rc {r.returncode} got {len(r.stdout)}")

def main():
    name, member, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    size = int(sys.argv[4])
    tail = rng(name, size - 65536 - 22, size - 1)
    i = tail.rfind(b"PK\x06\x06")          # zip64 EOCD
    if i < 0:
        raise SystemExit("ERROR: no zip64 EOCD")
    cd_size, cd_off = struct.unpack("<QQ", tail[i + 40:i + 56])
    cd = rng(name, cd_off, cd_off + cd_size - 1)
    p, found = 0, None
    while p < len(cd):
        (sig, _, _, _, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        fname = cd[p + 46:p + 46 + nlen].decode()
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        vals = []
        q = 0
        while q < len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[q + 4:q + 4 + hl]))
            q += 4 + hl
        if usize == 0xFFFFFFFF: usize = vals.pop(0)
        if csize == 0xFFFFFFFF: csize = vals.pop(0)
        if lho == 0xFFFFFFFF: lho = vals.pop(0)
        if fname == member or (fname.endswith("/" + member) and not fname.startswith("__MACOSX")):
            found = (fname, method, csize, usize, lho, crc)
        p += 46 + nlen + xlen + clen
    if not found:
        raise SystemExit(f"ERROR: {member} not in zip")
    fname, method, csize, usize, lho, crc = found
    lh = rng(name, lho, lho + 29)
    nlen, xlen = struct.unpack("<HH", lh[26:30])
    start = lho + 30 + nlen + xlen
    chunk = 32 * 2**20
    parts = [(a, min(start + csize, a + chunk) - 1) for a in range(start, start + csize, chunk)]
    with ThreadPoolExecutor(12) as ex:
        data = b"".join(ex.map(lambda ab: rng(name, *ab), parts))
    raw = data if method == 0 else zlib.decompress(data, -15)
    if len(raw) != usize or (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
        raise SystemExit("ERROR: size or CRC mismatch")
    out.write_bytes(raw)
    print(f"OK {fname} method {method} {csize} -> {usize} bytes", flush=True)

main()
