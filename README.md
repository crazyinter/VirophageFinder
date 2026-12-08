# VirophageFinder

A multi-modal deep learning framework for accurate identification of virophages
(class **Virophaviricetes**) in metagenomic data.

## Overview

VirophageFinder combines three complementary modalities for virophage contig
classification:

- **Protein modality** — ESM-2 protein language model with LoRA adaptation
- **Nucleotide modality** — DNABERT-S genomic foundation model (Mamba-2 is an
  optional, CUDA-only alternative)
- **Graph modality** — Graph Attention Network over predicted gene organization

A gated fusion layer combines the modalities, and contrastive pre-training on
unlabeled viral contigs compensates for the small labeled set.

## Two workflows

There are two distinct ways to use this repository. Pick one and follow it end
to end; each is written as a numbered, non-expert walkthrough.

- **(A) Inference with a released checkpoint** — classify your own contigs. No
  training required.
- **(B) Training from scratch** — build the processed data and train the model.

## Hardware requirements

| Component | GPU recommended | Runs on CPU? |
|---|---|---|
| DNABERT-S nucleotide encoder | Any CUDA GPU | Yes (slower) |
| GAT graph encoder | Optional | Yes |
| ESM-2 protein encoder | **Required for full runs** (~20 GB VRAM) | Small batches / verification only; slow and memory-heavy |
| Mamba-2 backbone | CUDA + nvcc required | No (use DNABERT-S instead) |

## Installation

The same installation is used by both workflows. Do this once.

### GPU installation (recommended)

```bash
git clone https://github.com/crazyinter/VirophageFinder.git
cd VirophageFinder
conda create -n virophagefinder python=3.10 -y
conda activate virophagefinder

# Install a CUDA-enabled torch build for your driver first (see pytorch.org),
# then the package and its core dependencies in editable mode:
pip install -e .
# or use the pinned GPU dependency set:
pip install -r requirements-gpu.txt
```

### CPU installation

The default install pulls no CUDA-only package, so it succeeds on machines
without a GPU or `nvcc`:

```bash
git clone https://github.com/crazyinter/VirophageFinder.git
cd VirophageFinder
conda create -n virophagefinder python=3.10 -y
conda activate virophagefinder
pip install -e .
# or use the explicit CPU requirement file:
pip install -r requirements-cpu.txt
```

### Optional Mamba-2 backbone

Mamba-2 needs `mamba-ssm` and `causal-conv1d`, both of which compile against a
CUDA toolchain. They are never installed by default. Enable them only on a
CUDA machine:

```bash
pip install -e ".[mamba]"
```

## Model weights and where to put them

The released checkpoint is a lightweight **adapter** (LoRA parameters plus the
task layers). The frozen base weights are reconstructed from the pretrained
backbones at load time, so the file is small.

- File: `demo_adapter.pt` (~19 MB, 20,261,698 bytes)
- Direct download link:
  `https://github.com/crazyinter/VirophageFinder/releases/download/demo-v1/demo_adapter.pt`
- Release page:
  `https://github.com/crazyinter/VirophageFinder/releases/tag/demo-v1`
- Place it at the fixed path **`checkpoints/demo_adapter.pt`** relative to the
  repository root.

Download it from the command line:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/demo_adapter.pt \
  https://github.com/crazyinter/VirophageFinder/releases/download/demo-v1/demo_adapter.pt
```

Alternatively, open the link in a browser, save the file, and move it into a
`checkpoints/` folder you create in the repository root.

This adapter is the output of the small-data **runnable demonstration** with
the fixed seed 42. It exists to make the training and inference code auditable
and executable on a single workstation. Its metrics do not reproduce the
full-scale numbers reported in the manuscript; the scope difference is
documented below.

## (A) Inference with a released checkpoint

1. Complete **Installation** above and confirm the conda environment is active.
2. Create the checkpoint folder and download the adapter to the exact path
   `checkpoints/demo_adapter.pt` (see the previous section).
3. Put your contigs in a FASTA file, for example `my_contigs.fasta`.
4. Run prediction:

   ```bash
   python scripts/predict.py \
       --input my_contigs.fasta \
       --checkpoint checkpoints/demo_adapter.pt \
       --output predictions.csv \
       --threshold 0.5
   ```

   On a CPU-only machine add `--device cpu --batch_size 2`.
5. Open `predictions.csv`. Each row gives a contig identifier and its predicted
   probability and class. Add `--output_fasta predicted_virophages.fasta` to
   also write the contigs classified as virophages.

The default decision threshold is 0.5. The high-confidence tier used in the
paper applies two gates examined on the validation set — probability above 0.8
and length above 3 kb — and is a conservative subset of the same predictions.

## (B) Training from scratch

1. Complete **Installation** above and confirm the conda environment is active.
2. Create the data layout and fetch a small public example:

   ```bash
   python scripts/download_data.py --dest data
   ```

   This creates `data/raw/`, `data/processed/`, and `data/example/`. Place your
   virophage and negative genome FASTAs under `data/raw/`.
3. Build the processed, genus-level splits. Splitting happens before any
   augmentation so fragments of one genome never cross a split:

   ```bash
   python scripts/prepare_data.py \
       --virophage_genomes data/raw/virophage_genomes.fasta \
       --negative_dir data/raw/negatives \
       --output_dir data/processed
   ```
4. Optional contrastive pre-training on unlabeled viral contigs:

   ```bash
   python scripts/pretrain.py \
       --unlabeled_contigs data/raw/unlabeled.fasta \
       --config configs/pretrain_config.yaml \
       --output_dir checkpoints/pretrain
   ```
5. Supervised fine-tuning with the fixed seed 42:

   ```bash
   python scripts/train.py \
       --config configs/config.yaml \
       --train_data data/processed/train \
       --val_data data/processed/val \
       --test_data data/processed/test \
       --pretrained_checkpoint checkpoints/pretrain/best_model.pt \
       --output_dir checkpoints/finetune \
       --seed 42
   ```

   Omit `--pretrained_checkpoint` if you skipped step 4.
6. Predict with the checkpoint you just trained:

   ```bash
   python scripts/predict.py \
       --input my_contigs.fasta \
       --checkpoint checkpoints/finetune/best_model.pt \
       --output predictions.csv
   ```

## Runnable demonstration scope

The released adapter is trained on a small, real, leakage-controlled set:

| | Paper | Released demonstration |
|---|---|---|
| Protein backbone | ESM2-3B | ESM2-650M (`esm2_t33_650M_UR50D`) |
| Training contigs | full curated dataset | 72 fragmented contigs |
| Epochs | full schedule | 12 |
| Purpose | reported performance | verify the code runs and trains |

On this few independent positives the model has only weak discriminative power,
which is a consequence of data scale and is reported as-is. The code replaces
the placeholder logic of the earlier scaffold: graph nodes use real per-protein
embeddings instead of random tensors, protein types come from the marker HMM
search rather than a hard-coded label, and auxiliary losses evaluate to zero
when no valid target is present. A model trained on the full dataset with the
3B backbone is required for the manuscript-level performance.

## Project structure

```
VirophageFinder/
├── checkpoints/             # place downloaded / trained checkpoints here
├── configs/                 # YAML configuration files
├── data/                    # input data (raw / processed / example)
├── reproduce/               # standalone verification scripts
├── scripts/                 # CLI entry points
├── tests/                   # Unit tests
├── requirements-cpu.txt     # CUDA-free dependency set
├── requirements-gpu.txt     # Full GPU dependency set
├── pyproject.toml           # Packaging + optional extras (cpu/mamba/dev)
└── virophagefinder/         # importable package
    ├── data/                # datasets, augmentation, dataloaders (source code)
    ├── models/              # encoders, gated fusion, full model
    ├── training/            # pre-training and fine-tuning loops
    ├── inference/           # prediction pipeline
    ├── evaluation/          # metrics and benchmarking
    └── utils/               # gene prediction, annotation, IO utilities
```

## Reproducibility

- Fixed random seed (42), genus-level splits, and augmentation applied after
  splitting.
- The released adapter, training history, and the commands above reproduce the
  demonstration run end to end.
- `reproduce/verify_masking_n.py` recovers the positive-contig count (N = 885)
  of the controlled marker-masking experiment (Table 5) from the reported
  percentages and the whole-test HMMER count; it uses only the Python standard
  library.

## Citation

VirophageFinder: A Multi-Modal Deep Learning Framework for Accurate
Identification of Virophages in Metagenomic Data. *Int. J. Mol. Sci.* (2026).

## License

MIT License
