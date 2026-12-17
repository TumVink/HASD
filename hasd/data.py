"""Cohort tables, patient-level partitions and patch feature loading."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import h5py
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .alignment import prototypes


@dataclass(frozen=True)
class Bag:
    paths: tuple[Path, ...]
    label: int | None = None
    time: float | None = None
    censored: bool | None = None

    def load(self):
        slides = [load_slide(path) for path in self.paths]
        return slides[0] if len(slides) == 1 else torch.cat(slides)


def load_slide(path):
    if path.suffix == ".h5":
        with h5py.File(path) as f:
            x = torch.from_numpy(f["feats" if "feats" in f else "features"][()])
    else:
        x = torch.load(path, map_location="cpu", weights_only=True)
    if x.ndim != 2 or not len(x):
        raise ValueError(f"{path} must contain a nonempty [patches, dim] feature matrix")
    return x.float()


def cohort(root, domain, task):
    table = pd.read_csv(root / domain / "cohort.csv", dtype={"slide_id": str, "case_id": str})
    if task == "ucec" and "case_id" not in table:
        raise ValueError("UCEC requires case_id to group all slides of each patient")
    if "case_id" not in table:
        table["case_id"] = table.slide_id
    if table.slide_id.duplicated().any() or table[["case_id", "slide_id"]].isna().any().any():
        raise ValueError(f"{domain} requires unique slide IDs and complete case IDs")
    return table


def partition(table, task, domain, fold, splits, seed):
    """Use supplied membership or generate a patient-disjoint five-fold split."""
    column = f"fold_{fold}"
    if column in table:
        part = table[column]
    elif splits is not None and (splits / f"{domain}.csv").exists():
        lookup = pd.read_csv(splits / f"{domain}.csv", dtype={"slide_id": str}).set_index("slide_id")
        part = table.slide_id.map(lookup[column])
    else:
        print(f"{domain}: generating five patient-grouped folds (seed {seed})")
        strata = table.label if task == "her2" else table.censorship
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train, test = list(cv.split(table, strata, groups=table.case_id))[fold]
        return table.iloc[train], table.iloc[test]
    if not part.isin(["train", "test"]).all():
        raise ValueError(f"Incomplete split for {domain} {column}. Check slide IDs or supply a custom split.")
    train, test = table[part == "train"], table[part == "test"]
    if train.empty or test.empty or set(train.case_id) & set(test.case_id):
        raise ValueError(f"Invalid train/test partition for {domain} {column}")
    return train, test


def feature_path(row, folder):
    if hasattr(row, "feature_path"):
        return folder / row.feature_path
    return folder / "features" / f"{row.slide_id}.h5"


def make_bags(table, task, folder):
    if task == "her2":
        mapping = {"normal": 0, "tumor": 1, "0": 0, "1": 1}
        return [Bag((feature_path(row, folder),), label=mapping[str(row.label)]) for row in table.itertuples()]
    bags = []
    for _, rows in table.groupby("case_id", sort=False):
        outcomes = rows[["survival_days", "censorship"]].drop_duplicates()
        if len(outcomes) != 1 or outcomes.isna().any().any():
            raise ValueError("Each patient needs a single complete survival outcome")
        time, censored = outcomes.iloc[0]
        if censored not in (0, 1):
            raise ValueError("censorship must be 0 (event) or 1 (censored)")
        bags.append(Bag(tuple(feature_path(r, folder) for r in rows.itertuples()), time=float(time),
                        censored=bool(censored)))
    return bags


def slide_prototypes(table, folder, projection, k, seed):
    """Keep cohort row order even when ABMIL pools multiple slides per patient."""
    def cluster(path):
        return prototypes(load_slide(path), k, seed, projection)

    paths = (feature_path(row, folder) for row in table.itertuples())
    # OpenMP thread counts are local to each worker.
    with ThreadPoolExecutor(max_workers=6, initializer=threadpool_limits,
                            initargs=(1, "openmp")) as pool:
        return torch.stack(list(pool.map(cluster, paths)))
