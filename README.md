# VirophageFinder

A multi-modal deep learning framework for accurate identification of virophages
(class **Virophaviricetes**) in metagenomic data.

## Overview

VirophageFinder combines three complementary modalities for virophage contig
classification:

- **Protein modality** — ESM-2 (3B) protein language model with LoRA adaptation
- **Nucleotide modality** — DNABERT-S genomic foundation model (Mamba-2 is an
  optional, CUDA-only alternative)
- **Graph modality** — Graph Attention Network over predicted gene organization

A gated fusion layer combines the modalities, and contrastive pre-training on
unlabeled viral contigs compensates for the small labeled set.

## Hardware requirements

| Component | GPU recommended | Runs on CPU? |
|---|---|---|
| DNABERT-S nucleotide encoder | Any CUDA GPU | Yes (slower) |
| GAT graph encoder | Optional | Yes |
| ESM-2 3B protein encoder | **Required for full runs** (~20 GB VRAM) | Yes for small batches / verification only; very slow and memory-heavy |
| Mamba-2 backbone | CUDA + nvcc required | No (use DNABERT-S instead) |

The 3B ESM-2 encoder is the only component that practically needs a GPU. For CPU
review or small datasets, reduce the batch size and process short contigs; see
[CPU inference](#cpu-installation-and-inference).

## Installation

### GPU installation (recommended)

```bash
git clone https://github.com/crazyinter/VirophageFinder.git
cd VirophageFinder
conda create -n virophagefinder python=3.10 -y
conda activate virophagefinder

# Install a CUDA-enabled torch build for your driver first (see pytorch.org),
# then the package and its core dependencies in editable mode:
pip install -e .
# or, for the pinned GPU dependency set:
pip install -r requirements-gpu.txt
```

### CPU installation and inference

The default install pulls no CUDA-only package, so it succeeds on machines
without a GPU or `nvcc`:

```bash
conda create -n virophagefinder python=3.10 -y
conda activate virophagefinder
pip install -e .                 # core, CUDA-free dependencies
# or use the explicit CPU requirement file:
pip install -r requirements-cpu.txt
```

For CPU inference, pass `--device cpu` and keep the batch size small:

```bash
python scripts/predict.py --input contigs.fasta \
    --checkpoint checkpoints/best_model.pt --output preds.csv \
    --device cpu --batch_size 2
```

### Optional Mamba-2 backbone

Mamba-2 needs `mamba-ssm` and `causal-conv1d`, both of which compile against a
CUDA toolchain. They are never installed by default. Enable them only on a
CUDA machine:

```bash
pip install -e ".[mamba]"
```

## Data

The repository does not bundle large datasets. Run the helper to create the
expected `data/` layout and fetch a small public example:

```bash
python scripts/download_data.py --dest data
```

This produces:

```
data/
├── raw/          # place your virophage / negative genome FASTAs here
├── processed/    # output of prepare_data.py
└── example/      # small public example FASTA for a smoke test
```

Large reference databases (CheckV, geNomad, ICTV Virophage SG markers) are
installed separately; the script prints the exact commands. The package's
internal `virophagefinder/data/` directory is Python source code (datasets and
loaders), **not** the data directory — input files always live under the
top-level `data/` folder created above.

## Quick start

```bash
# 1. Prepare training/validation/test data (genus-level split, augmentation
#    applied only after splitting to prevent leakage)
python scripts/prepare_data.py \
    --virophage_genomes data/raw/virophage_genomes.fasta \
    --negative_dir data/raw/negatives \
    --output_dir data/processed

# 2. (Optional) contrastive pre-training
python scripts/pretrain.py --unlabeled_contigs data/raw/unlabeled.fasta \
    --config configs/pretrain_config.yaml --output_dir checkpoints/pretrain

# 3. Supervised fine-tuning
python scripts/train.py --config configs/config.yaml \
    --train_data data/processed/train --val_data data/processed/val \
    --output_dir checkpoints/finetune

# 4. Prediction
python scripts/predict.py --input contigs.fasta \
    --checkpoint checkpoints/finetune/best_model.pt \
    --output predictions.csv --threshold 0.5
```

## Project structure

```
VirophageFinder/
├── configs/                 # YAML configuration files
├── scripts/                 # CLI entry points (incl. download_data.py)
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
    └── utils/               # gene prediction, IO utilities
```

## Reproducibility

- Fixed random seed (42), genus-level splits, and augmentation applied after
  splitting.
- Model weights and the processed manifest are released via the project
  repository / Data Availability statement.
- A smoke test on the bundled example:
  `python scripts/download_data.py && python scripts/predict.py
  --input data/example/example_virophage_input.fna ...`
- `reproduce/verify_masking_n.py` recovers the positive-contig count (N = 885) of the
  controlled marker-masking experiment (Table 5) from the reported percentages and
  the whole-test HMMER count; it uses only the Python standard library.

## Citation

VirophageFinder: A Multi-Modal Deep Learning Framework for Accurate
Identification of Virophages in Metagenomic Data. *Int. J. Mol. Sci.* (2026).

## License

MIT License
