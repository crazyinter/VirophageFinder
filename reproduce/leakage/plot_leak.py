import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

base = r"C:\Users\Admin\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.sessions\38459314276048386\agents\m_0cwGy8KBSYF\round3\leak"
d = json.load(open(base + r"\leak_containment.json"))

groups = [
    ("Virophage (n=112)", "positive", "#d62728"),
    ("Caudoviricetes (n=250)", "L2_caudoviricetes", "#1f77b4"),
    ("Bacteria/Archaea (n=20)", "L1_bacteria", "#2ca02c"),
    ("PLV (n=20)", "L3_plv", "#ff7f0e"),
    ("NCLDV (n=20)", "L4_ncldv", "#9467bd"),
]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# left: box/bar of max and mean
labels = [g[0] for g in groups]
maxv = [max(r["containment"] for r in d[g[1]]) for g in groups]
meanv = [np.mean([r["containment"] for r in d[g[1]]]) for g in groups]
x = np.arange(len(labels)); w = 0.38
axes[0].bar(x - w/2, maxv, w, label="Max containment", color="#555")
axes[0].bar(x + w/2, meanv, w, label="Mean containment", color="#bbb")
axes[0].axhline(0.01, color="red", ls="--", lw=1.2, label="1% threshold")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
axes[0].set_ylabel("31-mer containment in pretraining corpus")
axes[0].set_title("Pretraining overlap by group")
axes[0].legend(fontsize=8)

# right: histogram of virophage vs caudoviricetes
axes[1].hist([r["containment"] for r in d["L2_caudoviricetes"]], bins=30,
             alpha=0.6, color="#1f77b4", label="Caudoviricetes")
axes[1].hist([r["containment"] for r in d["positive"]], bins=30,
             alpha=0.8, color="#d62728", label="Virophage")
axes[1].axvline(0.01, color="red", ls="--", lw=1.2)
axes[1].set_xlabel("31-mer containment"); axes[1].set_ylabel("Genomes")
axes[1].set_title("Virophage vs Caudoviricetes")
axes[1].legend(fontsize=8)

plt.tight_layout()
out = base + r"\pretraining_leak_containment.png"
plt.savefig(out, dpi=200)
print("WROTE", out)
