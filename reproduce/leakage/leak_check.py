import os, json, time
import numpy as np

K = 31
LEAK = r"C:\Users\Admin\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38459314276048386\agents\m_0cwGy8KBSYF\round3\leak"
SORTED = os.path.join(LEAK, "gpd_k31_sorted.mem")
RAW = r"D:\办公\新论文\VirophageFinder-奥林\dataset_build\raw"

CODE = {65: 0, 67: 1, 71: 2, 84: 3}
MASK = (1 << (2 * K)) - 1

def load_index():
    n = os.path.getsize(SORTED) // 8
    return np.memmap(SORTED, dtype=np.uint64, mode="r", shape=(n,)), n

def read_fasta(path, limit=None):
    out = []
    name, buf = None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    out.append((name, "".join(buf)))
                    if limit and len(out) >= limit:
                        return out
                name = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if name is not None:
            out.append((name, "".join(buf)))
    return out

def genome_kmers(seq):
    fwd = 0; rc = 0; filled = 0
    vals = []
    for c in bytearray(seq.upper(), "ascii"):
        v = CODE.get(c)
        if v is None:
            fwd = 0; rc = 0; filled = 0; continue
        fwd = ((fwd << 2) | v) & MASK
        rc = (rc >> 2) | ((3 - v) << (2 * K - 2))
        if filled < K:
            filled += 1
        if filled == K:
            vals.append(fwd if fwd < rc else rc)
    if not vals:
        return np.zeros(0, dtype=np.uint64)
    return np.unique(np.array(vals, dtype=np.uint64))

def containment(gpd, q):
    if len(q) == 0:
        return 0.0, 0, 0
    pos = np.searchsorted(gpd, q)
    pos = np.minimum(pos, len(gpd) - 1)
    hits = int((gpd[pos] == q).sum())
    return hits / len(q), hits, len(q)

def main():
    gpd, ng = load_index()
    print(f"GPD unique k31 index: {ng}", flush=True)
    jobs = [
        ("positive", os.path.join(RAW, r"positive\positive_112.fasta"), None),
        ("L2_caudoviricetes", os.path.join(RAW, r"neg_L2_caudoviricetes\neg_L2_caudoviricetes.fasta"), None),
        ("L1_bacteria", os.path.join(RAW, r"neg_L1_bacteria_archaea\neg_L1_bacteria_archaea.fasta"), 20),
        ("L3_plv", os.path.join(RAW, r"neg_L3_plv\neg_L3_plv.fasta"), 20),
        ("L4_ncldv", os.path.join(RAW, r"neg_L4_ncldv\neg_L4_ncldv.fasta"), 20),
    ]
    results = {}
    for label, path, limit in jobs:
        seqs = read_fasta(path, limit)
        recs = []
        for name, seq in seqs:
            q = genome_kmers(seq)
            c, h, tot = containment(gpd, q)
            recs.append({"genome": name, "containment": c, "hit": h, "total": tot, "len": len(seq)})
        arr = np.array([r["containment"] for r in recs])
        results[label] = recs
        print(f"{label:18s} n={len(recs):4d} max={arr.max():.4f} mean={arr.mean():.4f} #>1%={int((arr>0.01).sum())}", flush=True)
    with open(os.path.join(LEAK, "leak_containment.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("WROTE leak_containment.json", flush=True)

if __name__ == "__main__":
    main()
