# Pretraining leakage check

This analysis verifies that the contrastive-pretraining corpus shares no
near-duplicate sequence with the labeled virophage genomes, so the reported
pretraining benefit cannot come from memorizing test sequences.

The check uses exact canonical 31-mer containment rather than whole-genome
Mash distance. A genome's containment is the fraction of its distinct 31-mers
that also occur in the pretraining corpus. A 1% threshold is applied.

## Steps

1. `build_gpd_index.py` — stream the pretraining corpus, encode every
   canonical 31-mer, sort and deduplicate into a memmap index.
2. `leak_check.py` — for each labeled virophage genome and the control
   groups, compute containment against the index.
3. `gpd_scrub.py` — scan the whole corpus and flag any sequence that shares
   more than 1% of its 31-mers with the labeled virophage set.
4. `plot_leak.py` — produce the containment comparison figure.

The absolute paths at the top of each script must be edited to the local
data layout before running.

## Results

- 112 virophage genomes: maximum containment 0.0008, mean 0.00009;
  0 genomes exceed 1% (83 genomes have zero overlap).
- Positive control, 250 Caudoviricetes genomes: maximum containment 0.9189;
  219 of 250 exceed 1%, confirming the method detects real overlap.
- Corpus scrub: no corpus record is flagged as virophage-related;
  removing all virophage-related sequences leaves the corpus unchanged.
- The corpus draws from prokaryotic and environmental viral catalogs across
  five ecosystems (about 10 million contigs), which contain no virophage
  genomes.

The pretraining corpus contains no near-duplicate of any virophage genome,
and the removal control leaves the corpus unchanged. There is no pretraining
data leakage.
