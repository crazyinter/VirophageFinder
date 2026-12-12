import gzip, os, json, time
import numpy as np

K = 31
GPD = r"D:\办公\新论文\VirophageFinder-奥林\dataset_build\pretrain\GPD_sequences.fa.gz"
POS = r"D:\办公\新论文\VirophageFinder-奥林\dataset_build\raw\positive\positive_112.fasta"
LEAK = r"C:\Users\Admin\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38459314276048386\agents\m_0cwGy8KBSYF\round3\leak"
CODE = {65: 0, 67: 1, 71: 2, 84: 3}
MASK = (1 << (2 * K)) - 1
THRESH = 0.01

def seq_kmers(seq):
    fwd = 0; rc = 0; filled = 0; out = set()
    for c in bytearray(seq.upper(), "ascii"):
        v = CODE.get(c)
        if v is None:
            fwd = 0; rc = 0; filled = 0; continue
        fwd = ((fwd << 2) | v) & MASK
        rc = (rc >> 2) | ((3 - v) << (2 * K - 2))
        if filled < K:
            filled += 1
        if filled == K:
            out.add(fwd if fwd < rc else rc)
    return out

# build positive k-mer universe
pos_set = set()
name = None; buf = []
with open(POS) as fh:
    for line in fh:
        if line.startswith(">"):
            if name is not None:
                pos_set |= seq_kmers("".join(buf))
            name = line[1:].strip(); buf = []
        else:
            buf.append(line.strip())
    if name is not None:
        pos_set |= seq_kmers("".join(buf))
print(f"positive unique k31 universe: {len(pos_set)}", flush=True)

def iter_gpd(path):
    name, buf = None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(buf)
                name = line[1:].strip().split()[0]; buf = []
            else:
                buf.append(line.strip())
        if name is not None:
            yield name, "".join(buf)

total = 0; related = []; kept_ids = []
t0 = time.time()
for name, seq in iter_gpd(GPD):
    total += 1
    km = seq_kmers(seq)
    if km:
        hit = len(km & pos_set)
        ratio = hit / len(km)
        if ratio > THRESH:
            related.append({"id": name, "ratio": ratio, "len": len(seq), "hit": hit, "total": len(km)})
        else:
            kept_ids.append(name)
    else:
        kept_ids.append(name)
    if total % 20000 == 0:
        print(f"scanned {total} related={len(related)} elapsed={time.time()-t0:.0f}s", flush=True)

res = {
    "policy": "flag GPD sequences with >1% canonical 31-mer shared with labeled virophage genomes",
    "gpd_total": total,
    "virophage_related": len(related),
    "kept_after_removal": len(kept_ids),
    "related_records": related,
}
with open(os.path.join(LEAK, "gpd_scrub_report.json"), "w") as fh:
    json.dump(res, fh, indent=2)
with open(os.path.join(LEAK, "gpd_scrubbed_ids.json"), "w") as fh:
    json.dump(kept_ids, fh)
print(f"DONE total={total} related={len(related)} kept={len(kept_ids)}", flush=True)
