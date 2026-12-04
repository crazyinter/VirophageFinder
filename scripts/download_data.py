#!/usr/bin/env python3
"""Download example inputs and reference resources for VirophageFinder.

The repository ships no large binaries. This script creates the expected
``data/`` layout and fetches a small, publicly hosted example FASTA so the
quick-start commands run out of the box. Large reference databases (CheckV,
geNomad, IMG/VR) are too big to download implicitly; their locations and the
conda packages that bundle them are printed instead.

Usage:
    python scripts/download_data.py --dest data
"""
import argparse
import os
import sys
import urllib.request

# Small public test FASTA from the ICTV Virophage Study Group repository.
EXAMPLE_FILES = {
    "example_virophage_input.fna":
        "https://raw.githubusercontent.com/simroux/ICTV_VirophageSG/main/"
        "Test_input/Input_test_Bellas-Sommaruga_GKS.fna",
}

# Large databases are installed through their conda packages / documented
# download pages rather than fetched here.
DATABASE_NOTES = [
    ("CheckV (completeness/contamination)",
     "conda install -c bioconda checkv; then 'checkv download_database ./checkv_db'"),
    ("geNomad (reference database)",
     "conda install -c bioconda genomad; then 'genomad download-db ./genomad_db'"),
    ("ICTV Virophage SG markers (All_markers.hmm, MCP_blast_db)",
     "https://github.com/simroux/ICTV_VirophageSG"),
    ("IMG/VR / GVD reference genomes",
     "https://img.jgi.doe.gov/vr/  (see manuscript Data Availability)"),
]


def download(url: str, dest: str) -> None:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description="Download VirophageFinder example data")
    ap.add_argument("--dest", default="data", help="Target data directory")
    args = ap.parse_args()

    subdirs = ["raw", "processed", "example"]
    for s in subdirs:
        os.makedirs(os.path.join(args.dest, s), exist_ok=True)

    print("[1/2] Example inputs ->", os.path.join(args.dest, "example"))
    for name, url in EXAMPLE_FILES.items():
        target = os.path.join(args.dest, "example", name)
        try:
            download(url, target)
            print("    saved", target)
        except Exception as exc:  # network failure should not abort the script
            print(f"    WARNING: could not fetch {name}: {exc}")

    print("\n[2/2] Large reference databases (install separately):")
    for name, note in DATABASE_NOTES:
        print(f"  - {name}\n      {note}")

    print("\nDone. Place your virophage FASTA under "
          f"{os.path.join(args.dest, 'raw')} and re-run scripts/prepare_data.py.")


if __name__ == "__main__":
    sys.exit(main())
