# HASD

**Shifting the focus of domain adaptation from individual patches to whole slides.**

HASD introduces a hierarchical framework for slide-level domain adaptation
in computational pathology, preserving tissue structure and diagnostically
relevant attention patterns across centers.

**MICCAI 2025** · [Paper](https://doi.org/10.1007/978-3-032-04978-0_32)

---

## Quick start

Use Python 3.10 or later. From the project root, install the dependencies
and point `DATA` to the directory containing your [cohorts](#data-layout).

```bash
python -m pip install -r requirements.txt
export DATA=/path/to/cohorts
```

With precomputed UNI v1 features, run either task using the supplied
source models and adapters.

```bash
WEIGHTS=checkpoints/abmil512

python run.py --data "$DATA" --task her2 --ood-only \
    --pretrained "$WEIGHTS" --adapters "$WEIGHTS"

python run.py --data "$DATA" --task ucec --ood-only \
    --pretrained "$WEIGHTS" --adapters "$WEIGHTS"
```

These commands compare ABMIL and HASD in both transfer directions.
The runner prints AUROC for HER2 and Harrell’s C-index for UCEC.
It uses CUDA when available. Pass `--device cpu` to run on CPU.

## Data layout

The HER2 cohort from the Technical University of Munich (TUM) is not
publicly available. The default HER2 experiments use TCGA and Yale.

Create one directory per center with a `cohort.csv` file and one feature
file per slide. For example, a HER2 transfer uses the following layout.

```text
cohorts/
├── yale/
│   ├── cohort.csv
│   └── features/<slide_id>.h5
└── tcga_brca/
    ├── cohort.csv
    └── features/<slide_id>.h5
```

Each row in `cohort.csv` represents one slide. The HDF5 dataset `feats`
or `features` contains a matrix of shape `[patches, 1024]`. To use existing
files, add a `feature_path` column with absolute paths or paths relative to
the center directory. The loader accepts HDF5 and PyTorch tensors (`.pt`, `.pth`).

| Task | Default centers               | Required CSV columns                          |
| ---- | ----------------------------- | --------------------------------------------- |
| HER2 | `tcga_brca`, `yale`       | `slide_id,label`                            |
| UCEC | `tcga_ucec`, `cptac_ucec` | `slide_id,case_id,survival_days,censorship` |

### Example cohort files

These examples use fictional IDs. By default, `slide_001` maps to
`features/slide_001.h5` in the same center directory as `cohort.csv`.

**HER2 classification** · `yale/cohort.csv`

```csv
slide_id,case_id,label
slide_001,patient_001,0
slide_002,patient_002,1
slide_003,patient_003,0
```

Use labels `0` and `1` or `normal` and `tumor`. Include `case_id`
when patients have multiple slides.

**Survival prediction** · `tcga_ucec/cohort.csv`

```csv
slide_id,case_id,survival_days,censorship
slide_001,patient_001,365,0
slide_002,patient_002,720,1
slide_003,patient_002,720,1
```

The runner groups both slides from `patient_002` into one patient bag.
Use the same follow-up time and censoring status for all slides from a
patient. Use `0` for an observed event and `1` for censoring.

The supplied `survival_*.pt` checkpoints and the UCEC settings in
[config.yaml](config.yaml) use overall survival (OS). To train on DSS, fill `survival_days`
and `censorship` with DSS outcomes.

## Train and adapt

Choose a source and target to run one transfer. The following commands
train a source model, fit HASD on unlabeled target features and save both
models for reuse.

```bash
python run.py --data "$DATA" --task her2 \
    --source yale --target tcga_brca --save models/her2

python run.py --data "$DATA" --task ucec \
    --source tcga_ucec --target cptac_ucec --save models/ucec
```

To adapt a saved source model to a new target, pass `--pretrained` alone.
Use `--adapters` with `--pretrained` to evaluate an existing transformation
for the same source, target and fold.

[config.yaml](config.yaml) defines the training and adaptation defaults
for each task. Pass `--config` to load a custom configuration.
To add a center, create its data directory and add its name and training
settings under `domains` in the relevant configuration. Select it with
`--source` or `--target`.

| Option                        | Usage                                                      |
| ----------------------------- | ---------------------------------------------------------- |
| `--ood-only`                | Evaluate external centers only.                            |
| `--methods hasd`            | Run HASD alone. The default compares ABMIL and HASD.       |
| `--folds 0 1 2 3 4`         | Run all five [source splits](#source-checkpoint-selection). |
| `--adapter-seeds 46`        | Use a single [adapter seed](#random-seeds).                 |
| `--k 5`                     | Cluster each slide into five prototypes.                   |
| `--balanced` or `--tau 1` | Fit balanced or partial DAS.                               |
| `--sgir 0` or `--pacr 0`  | Disable the corresponding regularizer during adaptation.   |

The runner reads `fold_0` through `fold_4` from the cohort table or matches
slide IDs to [splits](splits). Each entry is `train` or `test`. Use
`--splits` for another directory. If no split is available, the runner
generates five stratified folds grouped by patient.

### Source checkpoint selection

For the supplied checkpoints, we trained ABMIL on five splits per source
center with seed 46.
We used the source slides marked `test` in each split for validation
and froze the selected checkpoint for adaptation and OOD evaluation.

**HER2.** At epoch 200, we selected the split with the highest source
validation AUROC.

**Survival prediction.** At epoch 5, we selected the split with the highest
source validation C-index.

[config.yaml](config.yaml) stores the selected folds and epochs.
By default, `run.py` uses these choices directly. When you specify multiple
folds with `--folds`, it averages their scores within each direction.

### Random seeds

Both tasks use three seed settings by default in [config.yaml](config.yaml).

| Setting           | Default                  | What it controls                                                                          |
| ----------------- | ------------------------ | ----------------------------------------------------------------------------------------- |
| `seed`          | `42`                   | Generates patient splits when none are supplied and seeds patch clustering on each slide. |
| `source_seed`   | `46`                   | Controls ABMIL initialization, training order and dropout for each source fold.           |
| `adapter_seeds` | `[42, 43, 44, 45, 46]` | Initializes five HASD adapters for each transfer direction.                               |

Within each source fold and transfer direction, all five adapters share
the same frozen ABMIL model and slide prototypes. The quick start pairs
the two directions by adapter seed, averages their scores, then reports
the mean and sample standard deviation across the five seeds.

Add `--adapter-seeds 46` to fit one adapter per direction. With
`--adapters`, the same option loads the saved `_s46.pt` files.
It leaves the split, clustering and source training seeds unchanged.

Fold indices start at zero.

## Extract features

To generate UNI v1 embeddings from whole slide images, add `wsi_path` and
`coords_path` to the cohort table. The coordinate HDF5 file stores level
zero patch origins in `coords` with attributes `patch_level` and `patch_size`.
Set `UNI` to your [UNI v1](https://huggingface.co/MahmoodLab/UNI) weights.

```bash
export UNI=/path/to/pytorch_model.bin
python extract.py --data "$DATA" --task her2 --domain yale --weights "$UNI"
python extract.py --data "$DATA" --task her2 --domain tcga_brca --weights "$UNI"
```

## Citation

Jingsong Liu, Han Li, Chen Yang, Michael Deutges, Ario Sadafi, Xin You,
Katharina Breininger, Nassir Navab and Peter J. Schüffler.
[HASD: Hierarchical Adaption for Pathology Slide-Level Domain-Shift](https://doi.org/10.1007/978-3-032-04978-0_32).
MICCAI 2025.

## License and acknowledgments

The original HASD code is released under the [MIT License](LICENSE).

The [ABMIL implementation](hasd/models.py) adapts the gated attention
designs of [CLAM](https://github.com/mahmoodlab/CLAM) and
[PANTHER](https://github.com/mahmoodlab/PANTHER). Code derived from
these projects remains subject to their respective licenses,
[GPL-3.0 for CLAM](https://github.com/mahmoodlab/CLAM/blob/master/LICENSE.md)
and [CC BY-NC-SA 4.0 for PANTHER](LICENSE-PANTHER.md).
