"""Score fixed LLM or train-only tree probabilities on the alpha=0.25 HGNN runs."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from research.unified_aux_20261016.run_alpha0p25 import DATASETS, OUTPUT, PREVIOUS, ROOT, SEEDS, TEXT_DATASETS


OLD_AUX = ROOT / "experiment_artifacts" / "unified_aux_v1_auxprob_20261016"
TREE_LEAF = 50
BETAS = {"cora": 0.05, "pubmed": 0.20, "coauthor_cora": 0.10}
TEXT_SOURCES = {
    "cora": ROOT / "experiment_artifacts/cora_gain_search_20260813/cached_label_features/cora_cached_pseudo_labels_aligned.pt",
    "pubmed": ROOT / "experiment_artifacts/text_rich_significance_transfer_20260813/pseudo_targets/pubmed/pubmed_cached_pseudo_labels_aligned.pt",
    "coauthor_cora": ROOT / "experiment_artifacts/text_rich_significance_transfer_20260813/pseudo_targets/coauthor_cora/coauthor_cora_cached_pseudo_labels_aligned.pt",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def tensor_hash(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def verify_probabilities(value: torch.Tensor, rows: int, classes: int, source: Path) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float32).cpu()
    if value.shape != (rows, classes) or not bool(torch.isfinite(value).all()):
        raise ValueError(f"Invalid probability shape/values: {source}")
    if bool((value < 0).any()) or not bool(torch.allclose(value.sum(1), torch.ones(rows), atol=1e-4)):
        raise ValueError(f"Invalid probability simplex: {source}")
    return value


def copy_verified_text(dataset: str, rows: int, classes: int) -> tuple[torch.Tensor, dict]:
    source = TEXT_SOURCES[dataset]
    manifest_source = source.with_suffix(".manifest.json")
    manifest = json.loads(manifest_source.read_text(encoding="utf-8"))
    source_sha = sha256_file(source)
    if manifest.get("dataset") != dataset or manifest.get("control") != "aligned":
        raise ValueError(f"Wrong text provenance: {manifest_source}")
    if manifest.get("sha256") != source_sha or manifest.get("shape") != [rows, classes]:
        raise ValueError(f"Changed text cache: {source}")
    if dataset == "cora":
        if manifest.get("uses_gold_labels") is not False:
            raise ValueError(f"Gold label target values: {manifest_source}")
    elif manifest.get("uses_gold_labels_for_target_values") is not False:
        raise ValueError(f"Gold label target values: {manifest_source}")
    answer = Path(manifest["answer_file"])
    if sha256_file(answer) != manifest["answer_sha256"]:
        raise ValueError(f"Changed LLM answer: {answer}")
    target = OUTPUT / "probabilities" / "text_llm" / dataset / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    for from_path, to_path in ((source, target), (manifest_source, target.with_suffix(".manifest.json"))):
        if to_path.is_file():
            if sha256_file(from_path) != sha256_file(to_path):
                raise ValueError(f"Conflicting preserved cache: {to_path}")
        else:
            shutil.copy2(from_path, to_path)
    value = verify_probabilities(torch.load(target, map_location="cpu", weights_only=True), rows, classes, target)
    meta = {
        "kind": "cached_llm", "path": str(target), "sha256": sha256_file(target),
        "source_path": str(source), "source_manifest": str(manifest_source),
        "source_manifest_sha256": sha256_file(manifest_source),
        "answer_path": str(answer), "answer_sha256": sha256_file(answer),
        "uses_gold_labels_for_target_values": False,
        "mapping_audit_uses_gold_labels": manifest.get("mapping_audit_uses_gold_labels", False),
        "class_order": manifest.get("dataset_label_order"),
    }
    return value, meta


def load_or_fit_tree(
    dataset: str, seed: int, x: torch.Tensor, labels: torch.Tensor,
    train_mask: torch.Tensor, classes: int, snapshot_sha: str,
) -> tuple[torch.Tensor, dict]:
    target = OUTPUT / "probabilities" / "tree" / dataset / f"seed-{seed}.pt"
    source = OLD_AUX / "probabilities" / dataset / "tree" / f"seed-{seed}.pt"
    expected = {
        "dataset": dataset, "kind": "tree", "seed": seed,
        "snapshot_sha256": snapshot_sha,
        "x_sha256": tensor_hash(x),
        "train_mask_sha256": tensor_hash(train_mask.to(torch.uint8)),
        "train_labels_sha256": tensor_hash(labels[train_mask]),
        "num_classes": classes, "tree_min_samples_leaf": TREE_LEAF,
    }
    reused = None
    if target.is_file():
        payload = torch.load(target, map_location="cpu", weights_only=False)
        if source.is_file() and sha256_file(target) == sha256_file(source):
            reused = {"source_path": str(source), "source_sha256": sha256_file(source)}
    elif source.is_file():
        payload = torch.load(source, map_location="cpu", weights_only=False)
        if any(payload.get(key) != val for key, val in expected.items()):
            raise ValueError(f"Stale previous tree cache: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        reused = {"source_path": str(source), "source_sha256": sha256_file(source)}
    else:
        print(f"[fit tree] {dataset} seed={seed}", flush=True)
        value = fit_train_only_tree_probabilities(x, labels, train_mask, classes, seed, TREE_LEAF)
        payload = {**expected, "probabilities": value.cpu()}
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target)
    if any(payload.get(key) != val for key, val in expected.items()):
        raise ValueError(f"Stale tree cache: {target}")
    value = verify_probabilities(payload["probabilities"], len(labels), classes, target)
    meta = {**expected, "path": str(target), "sha256": sha256_file(target), "reused": reused}
    return value, meta


def fit_train_only_tree_probabilities(x, labels, train_mask, num_classes, seed, min_samples_leaf):
    """Reproduce the fixed train-only ExtraTrees probability helper."""
    values = torch.as_tensor(x, dtype=torch.float32).cpu().numpy()
    y = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
    train = torch.as_tensor(train_mask, dtype=torch.bool).cpu().numpy()
    model = ExtraTreesClassifier(n_estimators=256, min_samples_leaf=int(min_samples_leaf),
        max_features="sqrt", class_weight="balanced", random_state=int(seed), n_jobs=1)
    model.fit(values[train], y[train])
    if not np.array_equal(model.classes_, np.arange(num_classes)):
        raise RuntimeError("Training split does not contain every class")
    probabilities = model.predict_proba(values).astype(np.float32)
    if probabilities.shape != (len(values), num_classes) or not np.isfinite(probabilities).all():
        raise RuntimeError("invalid train-only tree probabilities")
    return torch.from_numpy(probabilities)


def metrics(scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, classes: int) -> dict:
    actual = labels[mask].numpy()
    predicted = scores.argmax(1)[mask].numpy()
    return {
        "acc": 100.0 * accuracy_score(actual, predicted),
        "macro_f1": 100.0 * f1_score(
            actual, predicted, labels=list(range(classes)), average="macro", zero_division=0,
        ),
    }


def score_dataset(dataset: str, entry: dict, training: dict) -> dict:
    snapshot_path = Path(entry["snapshot"])
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    x = torch.as_tensor(snapshot["x"], dtype=torch.float32).cpu()
    labels = torch.as_tensor(snapshot["y"], dtype=torch.long).cpu()
    classes = int(labels.max().item()) + 1
    snapshot_sha = sha256_file(snapshot_path)
    beta = BETAS.get(dataset, 1.0)
    text_probs = text_meta = None
    if dataset in TEXT_DATASETS:
        text_probs, text_meta = copy_verified_text(dataset, len(labels), classes)
    by_seed = {}
    for seed in SEEDS:
        path = OUTPUT / "logits" / dataset / f"seed-{seed}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("dataset") != dataset or int(payload.get("seed")) != seed:
            raise ValueError(f"Wrong logit payload: {path}")
        logits = torch.as_tensor(payload["logits"], dtype=torch.float32).cpu()
        if logits.shape != (len(labels), classes) or not bool(torch.isfinite(logits).all()):
            raise ValueError(f"Wrong logits: {path}")
        masks = {key: torch.as_tensor(mask, dtype=torch.bool).cpu() for key, mask in payload["masks"].items()}
        if any(bool((masks["train"] & masks[key]).any()) for key in ("valid", "test")):
            raise ValueError(f"Overlapping splits: {dataset}/{seed}")
        if dataset in TEXT_DATASETS:
            probs, meta = text_probs, text_meta
        else:
            probs, meta = load_or_fit_tree(dataset, seed, x, labels, masks["train"], classes, snapshot_sha)
        base = F.log_softmax(logits, dim=1)
        fused = base + beta * probs.clamp_min(1e-12).log()
        output = {
            "logits_path": str(path), "logits_sha256": sha256_file(path),
            "probability": meta,
            "old": {
                split: {metric: training[dataset][str(seed)]["old"][metric]["test"] for metric in ("acc", "macro_f1")}
                for split in ("test",)
            },
            "alpha0p25": {split: metrics(base, labels, masks[split], classes) for split in ("valid", "test")},
            "alpha0p25_plus_probability": {
                split: metrics(fused, labels, masks[split], classes) for split in ("valid", "test")
            },
        }
        for metric in ("acc", "macro_f1"):
            recorded = training[dataset][str(seed)]["alpha0p25"][metric]["test"]
            if abs(recorded - output["alpha0p25"]["test"][metric]) > 1e-3:
                raise ValueError(f"Recorder/logit mismatch: {dataset}/{seed}/{metric}")
        by_seed[str(seed)] = output
        print(f"[score] {dataset} seed={seed}", flush=True)
    aggregates = {}
    for arm in ("old", "alpha0p25", "alpha0p25_plus_probability"):
        aggregates[arm] = {
            metric: {
                "by_seed": [by_seed[str(seed)][arm]["test"][metric] for seed in SEEDS],
                "mean": mean(by_seed[str(seed)][arm]["test"][metric] for seed in SEEDS),
            }
            for metric in ("acc", "macro_f1")
        }
    return {
        "dataset": dataset, "snapshot": str(snapshot_path), "snapshot_sha256": snapshot_sha,
        "seeds": SEEDS, "struct_alpha_previous": 1.0, "struct_alpha": 0.25,
        "align_alpha": 1.0, "probability_kind": "cached_llm" if text_probs is not None else "train_only_extratrees",
        "beta": beta, "fusion": "log_softmax(HGNN logits)+beta*log(auxiliary probabilities)",
        "tree_configuration": None if text_probs is not None else {
            "n_estimators": 256, "min_samples_leaf": TREE_LEAF,
            "max_features": "sqrt", "class_weight": "balanced", "random_state": "seed", "n_jobs": 1,
        },
        "aggregates": aggregates, "by_seed": by_seed,
    }


def main() -> None:
    inventory = {
        item["dataset"]: item
        for item in json.loads((PREVIOUS / "asset_inventory.json").read_text(encoding="utf-8"))
    }
    training = json.loads((OUTPUT / "training_comparison.json").read_text(encoding="utf-8"))
    if set(training) != set(DATASETS):
        raise ValueError(f"Training incomplete: {set(DATASETS) - set(training)}")
    results = {}
    for dataset in DATASETS:
        print(f"[dataset] {dataset}", flush=True)
        results[dataset] = score_dataset(dataset, inventory[dataset], training)
        (OUTPUT / f"scores-{dataset}.json").write_text(
            json.dumps(results[dataset], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        agg = results[dataset]["aggregates"]
        print(
            f"[done] {dataset} Acc {agg['old']['acc']['mean']:.3f} -> "
            f"{agg['alpha0p25']['acc']['mean']:.3f} -> "
            f"{agg['alpha0p25_plus_probability']['acc']['mean']:.3f}", flush=True,
        )
    (OUTPUT / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
