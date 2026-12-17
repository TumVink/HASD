# Reproducing HASD

Run commands from the repository root with Python 3.10 or later.
Install dependencies with `python -m pip install -r requirements.txt`.
Use the existing `DATA` environment variable or set it to the directory
containing the [cohort folders](README.md#data-layout).
Check that each `cohort.csv` points to readable UNI v1 patch features.

## Evaluate saved models

Run the requested task with the defaults in [config.yaml](config.yaml).

```bash
WEIGHTS=checkpoints/abmil512
python run.py --data "$DATA" --task her2 --ood-only \
    --pretrained "$WEIGHTS" --adapters "$WEIGHTS"
python run.py --data "$DATA" --task ucec --ood-only \
    --pretrained "$WEIGHTS" --adapters "$WEIGHTS"
```

For a quick check, append `--adapter-seeds 46` to either command.
For a full evaluation, use all five default adapter seeds.

## Refit models

Omit `--adapters` to refit HASD with the frozen source ABMIL.
Omit both weight options to train both stages. Use `--save` with a
new directory to preserve the supplied checkpoints.

## Report results

State which models were loaded or trained. Report ABMIL and HASD for
each direction using HER2 AUROC or UCEC C-index.
The final HASD summary averages directions within each adapter seed
and reports the mean and sample standard deviation across seeds on a
0–100 scale. Individual scores use a 0–1 scale.
