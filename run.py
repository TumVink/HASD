"""Run one transfer or the full ID/OOD matrix from frozen UNI embeddings."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import torch
import yaml
from threadpoolctl import threadpool_limits

from hasd.alignment import Adapter, adapt
from hasd.data import cohort, make_bags, partition, slide_prototypes
from hasd.models import ABMIL, fit_abmil, predict, predict_many, score

ROOT = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root containing the domain folders")
    parser.add_argument("--task", choices=["her2", "ucec"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--splits", type=Path, default=ROOT / "splits")
    parser.add_argument("--source", help="Default: all source domains")
    parser.add_argument("--target", help="Default: source holdout and all external domains")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5))
    parser.add_argument("--ood-only", action="store_true", help="Evaluate only external centers")
    parser.add_argument("--adapter-seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", default=["abmil", "hasd"],
                        choices=["abmil", "hasd"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, help="Directory for trained models")
    parser.add_argument("--pretrained", type=Path, help="Reuse source models saved by this runner")
    parser.add_argument("--adapters", type=Path, help="Evaluate saved adapters without refitting")
    parser.add_argument("--epochs", type=int, help="Source ABMIL epochs")
    parser.add_argument("--steps", type=int, help="Adaptation steps")
    parser.add_argument("--k", type=int, help="Prototypes per slide")
    parser.add_argument("--sgir", type=float)
    parser.add_argument("--pacr", type=float)
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument("--tau", type=float, help="Partial DAS marginal penalty")
    solver.add_argument("--balanced", action="store_true", help="Use balanced DAS")
    return parser.parse_args()


def load_weights(folder, filename):
    return torch.load(folder / filename, map_location="cpu", weights_only=True)


def adapter_predictions(args, model, src, tgt, heldout, options, stem, seeds, *, named_seeds):
    adapters = []
    for seed in seeds:
        suffix = f"_s{seed}" if named_seeds else ""
        filename = f"{stem}{suffix}.pt"
        if args.adapters:
            weights = load_weights(args.adapters, filename)
            adapter = Adapter(weights["net.0.weight"].shape[1], options.get("hidden", 256))
            adapter.load_state_dict(weights)
            adapter.to(args.device).eval()
        else:
            torch.manual_seed(seed)
            adapter = adapt(model, src, tgt, **options)
            if args.save:
                torch.save(adapter.state_dict(), args.save / filename)
        adapters.append(adapter)
    return predict_many(model, heldout, args.task, args.device, adapters)


def run(args):
    config = yaml.safe_load(args.config.read_text())
    task = args.task
    prefix = "survival" if task == "ucec" else task
    cfg = config[task]
    domains = cfg["domains"]
    centers = list(cfg.get("folds", domains))
    targets = [args.target] if args.target else centers
    sources = [args.source] if args.source else centers
    if not set(sources + targets) <= domains.keys():
        raise ValueError(f"Domains for {task}: {', '.join(domains)}")
    k = cfg["k"] if args.k is None else args.k
    options = dict(cfg["adaptation"])
    for key in ("steps", "sgir", "pacr", "tau"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.balanced:
        options["tau"] = None
    if options["steps"] < 1 or k < 1:
        raise ValueError("steps and k must be positive")
    metric = "AUROC" if task == "her2" else "C-index"
    seeds = args.adapter_seeds or cfg.get("adapter_seeds")
    if args.adapters and (args.balanced or any(x is not None for x in
                                              (args.steps, args.k, args.pacr, args.sgir, args.tau))):
        raise ValueError("Omit --adapters to train with modified adaptation settings.")
    fit_adapters = "hasd" in args.methods and not args.adapters
    print(f"{task} | {metric}")
    if "hasd" in args.methods:
        print(f"HASD k={k} clustering=ABMIL512 {options}")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    results = defaultdict(list)
    paired = defaultdict(lambda: defaultdict(list))
    tables = {d: cohort(args.data, d, task) for d in set(sources + targets)}
    for source in sources:
        destinations = [d for d in targets if not args.ood_only or d != source]
        if not destinations:
            continue
        folds = args.folds or cfg.get("folds", {}).get(source, range(5))
        for fold in folds:
            seed = cfg.get("source_seed", config["seed"] + fold)
            torch.manual_seed(seed)
            train, test = partition(tables[source], task, source, fold, args.splits, config["seed"])
            bags = make_bags(train, task, args.data / source)
            stem = f"{prefix}_{source}_fold{fold}"
            training = dict(domains[source])
            if args.epochs is not None:
                training["epochs"] = args.epochs
            if args.pretrained:
                model = ABMIL(bags[0].load().shape[1], task, training["dropout"])
                state = load_weights(args.pretrained, f"{stem}.pt")
                model.load_state_dict(state)
                model.to(args.device).eval().requires_grad_(False)
            else:
                model = fit_abmil(bags, task, args.device, **training)
                if args.save:
                    torch.save(model.state_dict(), args.save / f"{stem}.pt")
            src = None
            if fit_adapters:
                # Project both domains on CPU with the same frozen source model.
                projection = deepcopy(model.mlp).cpu().eval()
                src = slide_prototypes(train, args.data / source, projection, k,
                                       config["seed"]).to(args.device)
            for target in destinations:
                evaluation = test if target == source else tables[target]
                folder = args.data / target
                heldout = make_bags(evaluation, task, folder)
                for method in args.methods:
                    if method == "hasd":
                        tgt = None
                        if fit_adapters:
                            tgt = slide_prototypes(evaluation, folder, projection, k,
                                                   config["seed"]).to(args.device)
                        trial_seeds = seeds or [cfg.get("adapter_seed", seed)]
                        predictions = adapter_predictions(
                            args, model, src, tgt, heldout, options, f"{stem}_to_{target}",
                            trial_seeds, named_seeds=bool(seeds))
                        for trial_seed, pred in zip(trial_seeds, predictions):
                            value = score(heldout, pred, task)
                            results[method, source, target].append(value)
                            if seeds:
                                group = "ID" if source == target else "OOD"
                                paired[group][trial_seed].append(value)
                            print(f"{source} -> {target} fold={fold} hasd seed={trial_seed} "
                                  f"n={len(heldout)} {metric}={value:.6f}", flush=True)
                        continue
                    pred = predict(model, heldout, task, args.device)
                    value = score(heldout, pred, task)
                    results[method, source, target].append(value)
                    print(f"{source} -> {target} fold={fold} {method} n={len(heldout)} {metric}={value:.4f}",
                          flush=True)
    averages = defaultdict(list)
    for (method, source, target), values in results.items():
        group = "ID" if source == target else "OOD"
        averages[method, group].append(mean(values))
        print(f"{source} -> {target} {method} mean={mean(values):.4f}")
    for (method, group), values in averages.items():
        print(f"{method} {group} | {len(values)} directions | {metric}={mean(values):.4f}")
    for group, values in paired.items():
        means = [mean(v) for v in values.values()]
        if len(means) > 1:
            print(f"HASD {group} | {len(means)} paired seeds | {metric} × 100 = "
                  f"{100 * mean(means):.2f} ± {100 * stdev(means):.2f}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(arguments())
