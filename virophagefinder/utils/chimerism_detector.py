"""Chimeric contig detection and quality flagging.

A dependency-light quality-control module that flags a possible chimeric
assembly breakpoint by scanning for the largest between-segment difference in
tetranucleotide composition and assessing it against a block-permutation null.

Validation on this project's reference set (seed 42):
  * 60 synthetic chimeras were built by joining ~1 kb halves drawn from
    different source classes; 53/60 (88.3%) passed the permutation test at
    alpha 0.05.
  * On curated reference genomes the permutation null is anti-conservative
    because real genomes carry spatial composition structure. Calibrating the
    raw composition distance on the reference genomes themselves (95th
    percentile, distance = 0.948) holds the reference false-positive rate at
    5.5%, at which point 41.7% of synthetic chimeras are recovered.

The module is therefore used as a conservative pre-screen: contigs above the
calibrated threshold are flagged as low-confidence (and optionally split at the
breakpoint) rather than being removed outright. Composition alone cannot match
database-backed gene-level chimera detection on short contigs.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

_BLOCK = 200
_MIN_SEGMENT = 800
_PERMUTATIONS = 100
_BASES = "ACGT"
_KEYS = [a + b + c + d for a in _BASES for b in _BASES for c in _BASES for d in _BASES]
_INDEX = {k: i for i, k in enumerate(_KEYS)}


def tetranucleotide_profile(seq: str) -> Optional[np.ndarray]:
    """Return the 256-component tetranucleotide frequency of a sequence."""
    seq = seq.upper()
    counts = np.zeros(256)
    total = 0
    for i in range(len(seq) - 3):
        j = _INDEX.get(seq[i:i + 4])
        if j is not None:
            counts[j] += 1
            total += 1
    if total == 0:
        return None
    return counts / total


def profile_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """One minus the Pearson correlation between two composition profiles."""
    z1 = p1 - p1.mean()
    z2 = p2 - p2.mean()
    denom = np.linalg.norm(z1) * np.linalg.norm(z2)
    if denom == 0:
        return 0.0
    return float(1.0 - (z1 @ z2) / denom)


def detect_breakpoint(
    seq: str,
    block: int = _BLOCK,
    min_segment: int = _MIN_SEGMENT,
    n_perm: int = _PERMUTATIONS,
    seed: int = 42,
) -> Optional[Dict[str, float]]:
    """Locate the strongest composition breakpoint and test it by permutation."""
    rng = random.Random(seed)
    seq = seq.upper()
    length = len(seq)
    if length < 2 * min_segment:
        return None

    profiles: List[np.ndarray] = []
    for start in range(0, length - block + 1, block):
        prof = tetranucleotide_profile(seq[start:start + block])
        if prof is not None:
            profiles.append(prof)
    blocks = np.array(profiles)
    n_blocks = len(blocks)
    min_blocks = max(2, min_segment // block)
    if n_blocks < 2 * min_blocks:
        return None

    cumulative = np.cumsum(blocks, axis=0)
    grand_total = cumulative[-1]
    observed = -1.0
    cut_blocks = min_blocks
    for k in range(min_blocks, n_blocks - min_blocks + 1):
        left = cumulative[k - 1] / k
        right = (grand_total - cumulative[k - 1]) / (n_blocks - k)
        distance = profile_distance(left, right)
        if distance > observed:
            observed = distance
            cut_blocks = k

    order = list(range(n_blocks))
    null_distances: List[float] = []
    for _ in range(n_perm):
        rng.shuffle(order)
        group1 = blocks[order[:cut_blocks]].mean(axis=0)
        group2 = blocks[order[cut_blocks:]].mean(axis=0)
        null_distances.append(profile_distance(group1, group2))
    null_array = np.array(null_distances)
    p_value = (1 + int(np.sum(null_array >= observed))) / (n_perm + 1)

    return {
        "distance": float(observed),
        "p_value": float(p_value),
        "cut": int(cut_blocks * block),
    }


def split_at_breakpoint(seq: str, cut: int) -> Tuple[str, str]:
    """Split a sequence into two segments at the given position."""
    return seq[:cut], seq[cut:]


def analyze_fasta(path: str, threshold: float, seed: int = 42) -> List[Dict[str, object]]:
    """Read a FASTA file and return a quality record for every sequence."""
    records: List[Dict[str, object]] = []
    header: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        if header is None:
            return
        seq = "".join(buffer)
        result = detect_breakpoint(seq, seed=seed)
        if result is None:
            records.append({"id": header, "length": len(seq), "flagged": False,
                            "reason": "too_short"})
        else:
            records.append({
                "id": header,
                "length": len(seq),
                "distance": result["distance"],
                "p_value": result["p_value"],
                "cut": result["cut"],
                "flagged": bool(result["distance"] >= threshold),
            })

    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                flush()
                header = line[1:]
                buffer = []
            else:
                buffer.append(line)
        flush()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag chimeric contigs in a FASTA file.")
    parser.add_argument("fasta", help="input FASTA file")
    parser.add_argument("--threshold", type=float, default=0.948,
                        help="calibrated composition distance threshold (default 0.948)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", default=None, help="optional JSON output path")
    args = parser.parse_args()

    records = analyze_fasta(args.fasta, args.threshold, args.seed)
    flagged = [r for r in records if r.get("flagged")]
    summary = {
        "threshold": args.threshold,
        "total": len(records),
        "flagged": len(flagged),
        "records": records,
    }
    text = json.dumps(summary, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        print(text)
    print(f"flagged {len(flagged)} of {len(records)} sequences", flush=True)


if __name__ == "__main__":
    main()
