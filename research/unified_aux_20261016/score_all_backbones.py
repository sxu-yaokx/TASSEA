"""Verify paired backbone runs and apply the fixed, cached class probabilities."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

import torch
import torch.nn.functional as F

from research.unified_aux_20261016.run_all_backbones import OUTPUT, registered_methods
from research.unified_aux_20261016.run_alpha0p25 import DATASETS, PREVIOUS, ROOT, SEEDS, TEXT_DATASETS
from research.unified_aux_20261016.score_alpha0p25_tree_llm import (
    BETAS, TEXT_SOURCES, metrics, sha256_file, tensor_hash, verify_probabilities,
)


HGNN_OUTPUT = ROOT / "experiment_artifacts/unified_aux_v1_alpha0p25_tree_llm_20261016"


def completed_run(method: str, dataset: str, arm: str) -> tuple[dict[int, dict], dict] | None:
    stem = f"{method}-{dataset}-{arm}-{SEEDS[0]}to{SEEDS[-1]}"
    folder = OUTPUT / "runs" / method / dataset / arm
    complete = []
    for path in folder.glob(f"{stem}-*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            complete.append((path, manifest))
    if len(complete) > 1:
        raise ValueError(f"Multiple complete runs: {method}/{dataset}/{arm}")
    if not complete:
        return None
    path, manifest = complete[0]
    rows = [json.loads(line) for line in (path.parent / "seed_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    by_seed = {int(row["seed"]): row for row in rows}
    if set(by_seed) != set(SEEDS):
        raise ValueError(f"Missing seeds in {path.parent}")
    config = manifest["config"]
    if config["method"] != method or config["dname"] != dataset:
        raise ValueError(f"Wrong run config: {path}")
    if arm == "full":
        if config["unified_arm"] != "full" or config["unified_struct_alpha"] != 0.25 or config["unified_align_alpha"] != 1.0:
            raise ValueError(f"Wrong unified input config: {path}")
    elif config["unified_arm"] != "raw":
        raise ValueError(f"Wrong raw config: {path}")
    return by_seed, {"manifest": str(path), "manifest_sha256": sha256_file(path), "config": config}


def load_logits(method: str, dataset: str, arm: str, seed: int, rows: int, classes: int) -> tuple[torch.Tensor, dict, str]:
    path = OUTPUT / "logits" / method / dataset / arm / dataset / f"seed-{seed}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("dataset") != dataset or int(payload.get("seed")) != seed:
        raise ValueError(f"Wrong logit payload: {path}")
    logits = torch.as_tensor(payload["logits"], dtype=torch.float32).cpu()
    if logits.shape != (rows, classes) or not bool(torch.isfinite(logits).all()):
        raise ValueError(f"Invalid logits: {path}")
    masks = {key: torch.as_tensor(value, dtype=torch.bool).cpu() for key, value in payload["masks"].items()}
    if any(bool((masks["train"] & masks[key]).any()) for key in ("valid", "test")):
        raise ValueError(f"Overlapping masks: {path}")
    return logits, masks, sha256_file(path)


def load_probability(
    dataset: str, seed: int, x: torch.Tensor, labels: torch.Tensor,
    train_mask: torch.Tensor, classes: int, snapshot_sha: str,
) -> tuple[torch.Tensor, dict]:
    if dataset in TEXT_DATASETS:
        source = TEXT_SOURCES[dataset]
        manifest_path = source.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(source) != manifest["sha256"] or sha256_file(Path(manifest["answer_file"])) != manifest["answer_sha256"]:
            raise ValueError(f"Changed LLM cache: {source}")
        if dataset == "cora" and manifest.get("uses_gold_labels") is not False:
            raise ValueError(f"Gold labels in Cora cache: {source}")
        if dataset != "cora" and manifest.get("uses_gold_labels_for_target_values") is not False:
            raise ValueError(f"Gold labels in LLM target values: {source}")
        value = verify_probabilities(torch.load(source, map_location="cpu", weights_only=True), len(labels), classes, source)
        return value, {"kind": "cached_llm", "path": str(source), "sha256": sha256_file(source)}
    source = HGNN_OUTPUT / "probabilities" / "tree" / dataset / f"seed-{seed}.pt"
    payload = torch.load(source, map_location="cpu", weights_only=False)
    expected = {
        "dataset": dataset, "kind": "tree", "seed": seed,
        "snapshot_sha256": snapshot_sha, "x_sha256": tensor_hash(x),
        "train_mask_sha256": tensor_hash(train_mask.to(torch.uint8)),
        "train_labels_sha256": tensor_hash(labels[train_mask]),
        "num_classes": classes, "tree_min_samples_leaf": 50,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Tree probability cache not paired to split: {source}")
    value = verify_probabilities(payload["probabilities"], len(labels), classes, source)
    return value, {"kind": "train_only_extratrees", "path": str(source), "sha256": sha256_file(source)}


def aggregate(by_seed: dict, arm: str, metric: str) -> dict:
    values = [by_seed[str(seed)][arm][metric] for seed in SEEDS]
    return {"by_seed": values, "mean": mean(values), "sd": stdev(values)}


def score_pair(method: str, dataset: str, entry: dict, hg_splits: dict) -> dict | None:
    raw_run = completed_run(method, dataset, "raw")
    full_run = completed_run(method, dataset, "full")
    if raw_run is None or full_run is None:
        return None
    snapshot_path = Path(entry["snapshot"])
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    x = torch.as_tensor(snapshot["x"], dtype=torch.float32).cpu()
    labels = torch.as_tensor(snapshot["y"], dtype=torch.long).cpu()
    classes = int(labels.max().item()) + 1
    snapshot_sha = sha256_file(snapshot_path)
    by_seed = {}
    for seed in SEEDS:
        raw_logits, raw_masks, raw_sha = load_logits(method, dataset, "raw", seed, len(labels), classes)
        full_logits, full_masks, full_sha = load_logits(method, dataset, "full", seed, len(labels), classes)
        expected_split = hg_splits[dataset][str(seed)]["split_sha256"]
        for arm, run in (("raw", raw_run), ("full", full_run)):
            if run[0][seed]["split_sha256"] != expected_split:
                raise ValueError(f"Split mismatch: {method}/{dataset}/{arm}/{seed}")
        if any(not torch.equal(raw_masks[key], full_masks[key]) for key in ("train", "valid", "test")):
            raise ValueError(f"Raw/full mask mismatch: {method}/{dataset}/{seed}")
        probs, probability_meta = load_probability(
            dataset, seed, x, labels, full_masks["train"], classes, snapshot_sha,
        )
        beta = BETAS.get(dataset, 1.0)
        fused = F.log_softmax(full_logits, dim=1) + beta * probs.clamp_min(1e-12).log()
        values = {
            "raw": metrics(raw_logits, labels, raw_masks["test"], classes),
            "full": metrics(full_logits, labels, full_masks["test"], classes),
            "full_plus_probability": metrics(fused, labels, full_masks["test"], classes),
        }
        for arm, run in (("raw", raw_run), ("full", full_run)):
            for metric in ("acc", "macro_f1"):
                recorded = run[0][seed]["metrics"][metric]["test"]
                # EHNN's sparse scatter reductions can change a boundary node
                # between the evaluator and the separate logit export forward.
                tolerance = 0.05 if method == "EHNN" or metric == "macro_f1" else 1e-3
                if abs(recorded - values[arm][metric]) > tolerance:
                    raise ValueError(f"Recorder/logit mismatch: {method}/{dataset}/{arm}/{seed}/{metric}")
        by_seed[str(seed)] = {
            **values, "probability": probability_meta,
            "raw_logits_sha256": raw_sha, "full_logits_sha256": full_sha,
            "split_sha256": expected_split,
        }
    return {
        "method": method, "dataset": dataset, "seeds": SEEDS,
        "snapshot_sha256": snapshot_sha,
        "raw_run": raw_run[1], "full_run": full_run[1],
        "probability_kind": "cached_llm" if dataset in TEXT_DATASETS else "train_only_extratrees",
        "beta": BETAS.get(dataset, 1.0),
        "aggregates": {
            arm: {metric: aggregate(by_seed, arm, metric) for metric in ("acc", "macro_f1")}
            for arm in ("raw", "full", "full_plus_probability")
        },
        "by_seed": by_seed,
    }


def main() -> None:
    inventory = {
        item["dataset"]: item
        for item in json.loads((PREVIOUS / "asset_inventory.json").read_text(encoding="utf-8"))
    }
    hg_splits = json.loads((HGNN_OUTPUT / "training_comparison.json").read_text(encoding="utf-8"))
    results = {}
    invalid = {}
    for dataset in DATASETS:
        for method in registered_methods():
            try:
                pair = score_pair(method, dataset, inventory[dataset], hg_splits)
            except (ValueError, RuntimeError) as exc:
                invalid[f"{method}/{dataset}"] = f"{type(exc).__name__}: {exc}"
                print(f"[invalid] {method}/{dataset}: {exc}", flush=True)
                continue
            if pair is None:
                continue
            results[f"{method}/{dataset}"] = pair
            print(f"[score] {method}/{dataset}: "
                  f"{pair['aggregates']['raw']['acc']['mean']:.3f} -> "
                  f"{pair['aggregates']['full_plus_probability']['acc']['mean']:.3f}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, payload in (('cross_backbone_summary.json', results), ('cross_backbone_invalid.json', invalid)):
        target = OUTPUT / name
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(target)
    print(f"[coverage] {len(results)}/{len(DATASETS)*len(registered_methods())} method-dataset pairs; invalid={len(invalid)}", flush=True)


if __name__ == "__main__":
    main()
