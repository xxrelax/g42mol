# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DNA2MOl — given a DNA/G-quadruplex structure, generate light-controlled ligand molecules (azobenzene derivatives) that bind to it. The model is a **bidirectional flow matching (BFM) diffusion generative model** that jointly generates 3D ligand atom types and coordinates conditioned on a DNA pocket.

## Common Commands

```bash
# Training (Hydra config lives in configs/)
python train.py

# Override config values at the command line
python train.py train.epochs=100 debug=True
python train.py devices=[0] train.batch_size=8

# Resume/finetune from a checkpoint
python train.py ckpt_path=/path/to/checkpoint.ckpt

# Test / inference only (uses ckpt_path from config or overrides it)
python train.py test_only=True
python train.py test_only=True ckpt_path=/root/project/ecust/g42mol/logs/DNA2MOl/pre/0/checkpoints/epoch07-vina-0.96.ckpt

# Run test split generation (N samples per pocket, configured in evaluation section)
python train.py evaluation.num_samples=10 test_only=True
```

## Architecture

### Training Loop (`train.py` + `core/models/bfn_net.py` → `SBDDTrainLoop`)

`train.py` bootstraps PyTorch Lightning `Trainer` with Hydra config. The model is `SBDDTrainLoop` (`bfn_net.py`), which:
- **Training step**: samples random time `t ∈ [t_min, 1]`, adds optional noise to DNA positions, centers on DNA, computes BFM diffusion loss.
- **Validation/test step**: runs `shared_sampling_step` which reverse-diffuses ligand atom types and coordinates over N steps, starting from a uniform prior over atom types.

### Data Pipeline

```
configs/train_dna2mol.yaml
    └── configs/datasets/dna2mol.yaml   (dataset: DnaMolDataset)
    └── configs/models/score_diff_net.yaml
    └── configs/models/bfn_net.yaml (or merged)

core/datasets/data_interface.py  →  DInterface (pl.LightningDataModule)
    └── core/datasets/dna_mol_dataset.py  →  DnaMolDataset (reads LMDB)
    └── follow_batch = ["dna_element_batch", "ligand_element_batch"]
```

`DInterface.setup()` loads a `split.pt` file keyed by `(pocket_path, ligand_path)` tuples, maps them to LMDB integer indices, and builds `Subset` objects for train/val/test. Val is deduplicated to one sample per pocket.

### Model (`core/models/`)

- `bfn_net.py` — `SBDDTrainLoop`: training loop + sampling orchestration.
- `bfn4sbdd.py` — `BFN4SBDDScoreModel`: core score network (O2 equivariant UniTransformer + BFM loss).
- `score_diff_net.py` — `ScoreDiffNet`: alternative diffusion model interface (`MInterface`).
- `uni_transformer.py` — O(2)-equivariant transformer backbone for geometric message passing between DNA and ligand atoms.
- `egnn.py` — EGNN layers (Equivariant Graph Network).
- `common.py` — shared components (`compose_context`, `ShiftedSoftplus`).

### Configuration (`core/config/config.py`)

Custom `Config`/`Struct` classes (pre-Hydra) support YAML parsing with environment variable substitution (`!ENV`, `!SUB`, `!ENVSUB`) and custom YAML constructors (`!PATHJOIN`, `!STRJOIN`, `!LISTADD`, `!LISTMUL`). This is separate from the Hydra `DictConfig` used in `train.py`.

### Evaluation (`core/evaluation/`)

- `docking_qvina.py` / `docking_vina.py` — Vina/QVina scoring of generated ligands.
- `validation_callback.py` — `ValidationCallback`: runs during training every `val_freq` epochs; scores generated ligands with Vina, logs `vina_score_mean`.
- `metrics.py` — reconstruction metrics, validity checks.

### Docking Scripts (`docket_process/`)

Standalone Python scripts for post-processing generated molecules, running Glide docking, and summarizing results. Not part of the training pipeline.

## Key Config Sections

| Section | Purpose |
|---|---|
| `data.transform.ligand_atom_mode` | Atom encoding: `add_aromatic` vs others |
| `model.center_pos_mode` | Centering: `dna` (center on DNA pocket) or `none` |
| `model.discrete_steps` / `model.use_discrete_t` | Discrete vs continuous time diffusion |
| `evaluation.docking_config` | Vina scoring parameters (`mode`, `exhaustiveness`) |
| `train.pos_noise_std` | Noise added to DNA positions during training |
| `train.ema_decay` | EMA model decay rate |
| `accounting.checkpoint_dir` | Auto-saved checkpoints (top-20 by vina score) |

## Data Formats

- **Input**: LMDB databases containing DNA pocket structures and paired ligand `.mol` files.
- **Split file**: `split.pt` / `split_by_name.pt` — `{"train": [...], "val": [...], "test": [...]}` where each entry is a `(pocket_path, ligand_path)` tuple.
- **Output**: Checkpoints in `logs/<project>/<exp>/<rev>/checkpoints/`. Validation/test outputs saved to `val_outputs_dir` / `test_outputs_dir`.
