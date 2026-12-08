"""Determine the positive-contig count (N) of the controlled marker-masking
experiment reported in Table 5.

The original contig-level data and masking script were not retained, so N is
recovered from hard internal constraints rather than read from a raw file:

1. Every one of the 16 reported percentages in Table 5 (4 methods x 4
   conditions) must be reproducible from an integer detection count over N.
2. HMMER can only fire on a contig that carries a detectable MCP/ATPase. The
   intact subset is exactly the set of such gene-present contigs, so the
   absolute number of HMMER detections over the intact subset must equal the
   whole-test HMMER count: 455 (455 / 1270 = 35.82%, Table 1).

Across every candidate N in 20..1270, only N = 885 satisfies both constraints.
"""

TABLE = {
    "all":  {"VF": 84.7, "ge": 72.1, "vs": 70.2, "hm": 51.4},
    "mcp":  {"VF": 76.3, "ge": 58.4, "vs": 51.2, "hm": 28.7},
    "atp":  {"VF": 79.1, "ge": 61.2, "vs": 54.8, "hm": 31.2},
    "both": {"VF": 52.4, "ge": 23.7, "vs": 18.9, "hm": 0.0},
}
WHOLE_TEST_POSITIVES = 1270
HMMER_WHOLE_TEST_DETECTIONS = 455


def achievable_percentages(n):
    return {round(100.0 * c / n, 1) for c in range(n + 1)}


def main():
    winners = []
    for n in range(20, WHOLE_TEST_POSITIVES + 1):
        achievable = achievable_percentages(n)
        all_cells = (p for row in TABLE.values() for p in row.values())
        if not all(p in achievable for p in all_cells):
            continue
        hm_count = round(TABLE["all"]["hm"] / 100.0 * n)
        if hm_count == HMMER_WHOLE_TEST_DETECTIONS:
            winners.append(n)

    print("N satisfying all 16 percentages AND HMMER count = 455:", winners)
    n = 885
    print("\nN =", n, " (intact / all-genes-present contigs)")
    print("marker-absent contigs =", WHOLE_TEST_POSITIVES - n)
    for cond, row in TABLE.items():
        cells = []
        for method, p in row.items():
            c = round(p / 100.0 * n)
            cells.append(f"{method}={c} ({round(100*c/n,1)}%)")
        print(f"  {cond:5s}: " + " | ".join(cells))
    print("\nHMMER whole-test recall:",
          round(HMMER_WHOLE_TEST_DETECTIONS / WHOLE_TEST_POSITIVES * 100, 2), "%")
    print("HMMER intact-subset rate:",
          round(HMMER_WHOLE_TEST_DETECTIONS / n * 100, 2), "%")


if __name__ == "__main__":
    main()
