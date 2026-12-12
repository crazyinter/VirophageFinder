import gzip, time, sys, os
import numpy as np

K = 31
GPD = r"D:\办公\新论文\VirophageFinder-奥林\dataset_build\pretrain\GPD_sequences.fa.gz"
OUTDIR = r"C:\Users\Admin\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38459314276048386\agents\m_0cwGy8KBSYF\round3\leak"
os.makedirs(OUTDIR, exist_ok=True)
RAW = os.path.join(OUTDIR, "gpd_k31_raw.mem")
SORTED = os.path.join(OUTDIR, "gpd_k31_sorted.mem")

CODE = {65: 0, 67: 1, 71: 2, 84: 3}  # A C G T
MASK = (1 << (2 * K)) - 1

def iter_seqs(path):
    op = gzip.open if path.endswith(".gz") else open
    name, buf = None, []
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(buf)
                name = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if name is not None:
            yield name, "".join(buf)

# pre-allocate large memmap; truncated later
CAP = 6_000_000_000
mm = np.memmap(RAW, dtype=np.uint64, mode="w+", shape=(CAP,))
n = 0
t0 = time.time()
nseq = 0
for name, seq in iter_seqs(GPD):
    nseq += 1
    fwd = 0; rc = 0; filled = 0
    b = bytearray()
    b.extend(map(ord, seq.upper()))
    for c in b:
        v = CODE.get(c)
        if v is None:
            fwd = 0; rc = 0; filled = 0
            continue
        fwd = ((fwd << 2) | v) & MASK
        rc = (rc >> 2) | ((3 - v) << (2 * K - 2))
        if filled < K:
            filled += 1
        if filled == K:
            can = fwd if fwd < rc else rc
            mm[n] = can
            n += 1
    if nseq % 20000 == 0:
        print(f"seqs={nseq} kmers={n} elapsed={time.time()-t0:.0f}s", flush=True)

print(f"done encoding: seqs={nseq} kmers={n} truncating", flush=True)
del mm
# load raw, sort & dedup in one pass (np.unique sorts internally)
a = np.memmap(RAW, dtype=np.uint64, mode="r", shape=(n,))
print("sorting + unique dedup...", flush=True)
uniq = np.unique(a)
print(f"unique kmers={len(uniq)} (raw {n})", flush=True)
del a
out = np.memmap(SORTED, dtype=np.uint64, mode="w+", shape=(len(uniq),))
out[:] = uniq
out.flush()
del out, uniq
os.remove(RAW)
print("WROTE", SORTED, flush=True)
