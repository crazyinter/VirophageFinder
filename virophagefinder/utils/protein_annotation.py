"""Protein marker annotation with HMMER (pyhmmer).

Assigns each predicted protein one of four auxiliary types used by the
protein-level head:
    0 = MCP (major capsid protein)
    1 = ATPase (packaging ATPase)
    2 = PRO (cysteine protease)
    3 = other (Penton, no significant hit, ...)

HMM profiles are read through a binary file object so that non-ASCII
installation paths (common on Windows) do not break the C extension.
"""

import io
from typing import Dict, List, Sequence

import pyhmmer

# HMM profiles are loaded once and reused across samples/epochs.
_HMM_CACHE: Dict[str, list] = {}

# Minimum domain bit score for a hit to be trusted.
MIN_BIT_SCORE = 20.0


def _load_hmms(hmm_path: str) -> list:
    """Load and cache HMM profiles from a (possibly non-ASCII) path."""
    if hmm_path not in _HMM_CACHE:
        with open(hmm_path, "rb") as fh:
            buffer = io.BytesIO(fh.read())
        with pyhmmer.plan7.HMMFile(buffer) as hmm_file:
            _HMM_CACHE[hmm_path] = list(hmm_file)
    return _HMM_CACHE[hmm_path]


def _profile_name(profile) -> str:
    """Return the profile name as a plain string across pyhmmer versions."""
    name = profile.name
    return name if isinstance(name, str) else name.decode()


def _map_profile_to_type(profile_name: str) -> int:
    """Map an HMM profile name to the four-class protein type."""
    if profile_name.startswith("MCP"):
        return 0
    if profile_name.startswith("ATPase"):
        return 1
    if profile_name.startswith("PRO"):
        return 2
    # Penton profiles and anything else collapse into the generic "other" bin.
    return 3


def annotate_protein_types(
    protein_seqs: Sequence[str],
    hmm_path: str,
    cpus: int = 1,
) -> List[int]:
    """Annotate a list of protein sequences with marker types.

    Args:
        protein_seqs: Amino acid strings predicted from one contig.
        hmm_path: Path to the concatenated marker HMM file.
        cpus: Number of threads pyhmmer may use.

    Returns:
        List of integer protein types, aligned with ``protein_seqs``.
    """
    if not protein_seqs:
        return []

    hmms = _load_hmms(hmm_path)
    alphabet = pyhmmer.easel.Alphabet.amino()

    # Name each sequence by its index so hits map back to the input order.
    text_sequences = [
        pyhmmer.easel.TextSequence(name=str(i), sequence=seq)
        for i, seq in enumerate(protein_seqs)
    ]
    digital_sequences = [ts.digitize(alphabet) for ts in text_sequences]
    sequence_block = pyhmmer.easel.DigitalSequenceBlock(alphabet, digital_sequences)

    # Track the best (highest bit-score) trusted profile per protein.
    best_score: Dict[int, float] = {}
    best_type: Dict[int, int] = {}

    for hits in pyhmmer.hmmsearch(hmms, sequence_block, cpus=cpus):
        hit_type = _map_profile_to_type(_profile_name(hits.query))
        for hit in hits:
            index = int(hit.name)
            if hit.score >= MIN_BIT_SCORE and hit.score > best_score.get(index, float("-inf")):
                best_score[index] = hit.score
                best_type[index] = hit_type

    return [best_type.get(i, 3) for i in range(len(protein_seqs))]
