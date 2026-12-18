"""R52: train-only tree auxiliary over Twitch raw and R41 structure features."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier

from llmHG.r41_five_dataset_gain_rebase import build_train_command
from llmHG.r42_structural_prototype_api import assert_safe_hgnn_command
from llmHG.r43_identity_semantic_api_search import _completed, tensor_sha256
from llmHG.r50_train_only_hypergraph_label_propagation import BASELINE, REPO, RUN_SPECS, _gate, accuracy


ROOT = REPO / "experiment_artifacts/r52_twitch_structure_tree_auxiliary_20260817"
SCREEN_SEEDS = (164, 165, 166)
CONFIRM_SEEDS = (167, 168, 169, 170, 171)
LEAVES = (2, 10, 50)
BETAS = (0.1, 0.25, 0.5, 1.0)


def fit_train_only_tree_probabilities(
    x: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    num_classes: int,
    seed: int,
    min_samples_leaf: int,
) -> torch.Tensor:
    values = torch.as_tensor(x, dtype=torch.float32).cpu().numpy()
    y = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
    train = torch.as_tensor(train_mask, dtype=torch.bool).cpu().numpy()
    model = ExtraTreesClassifier(
        n_estimators=256,
        min_samples_leaf=int(min_samples_leaf),
        max_features="sqrt",
        class_weight="balanced",
        random_state=int(seed),
        n_jobs=1,
    )
    model.fit(values[train], y[train])
    if not np.array_equal(model.classes_, np.arange(num_classes)):
        raise RuntimeError("R52 training split does not contain every class")
    probabilities = model.predict_proba(values).astype(np.float32)
    if probabilities.shape != (len(values), num_classes) or not np.isfinite(probabilities).all():
        raise RuntimeError("invalid R52 tree probabilities")
    return torch.from_numpy(probabilities)


def _seeds(phase: str) -> tuple[int, ...]:
    return SCREEN_SEEDS if phase == "screen" else CONFIRM_SEEDS


def collect(phase: str, device: str) -> Path:
    seeds = _seeds(phase)
    gate = _gate("twitch")
    results = ROOT / f"{phase}_runs"
    logits_root = ROOT / "logits" / phase
    stem = f"r52-twitch-base-{phase}"
    done = _completed(results, stem, len(seeds))
    expected = [logits_root / "twitch" / f"seed-{seed}.pt" for seed in seeds]
    if done and all(path.is_file() for path in expected):
        return done
    spec = RUN_SPECS["twitch"]
    command = build_train_command(
        dataset="twitch",
        snapshot=Path(gate["snapshot"]),
        results=results,
        arm=spec["arm"],
        aux_dim=0,
        embedding=Path(gate["embedding"]),
        device=device,
        profile=spec["profile"],
        seed_offset=seeds[0],
        num_seeds=len(seeds),
    )
    command[command.index("--run_name") + 1] = stem
    command.extend(("--save_logits_dir", str(logits_root.resolve())))
    print(f"[r52] preflight {assert_safe_hgnn_command(command)}", flush=True)
    subprocess.run(command, cwd=REPO, check=True)
    done = _completed(results, stem, len(seeds))
    if not done or not all(path.is_file() for path in expected):
        raise RuntimeError(f"incomplete R52 collection: {phase}")
    return done


def _payload(phase: str, seed: int) -> dict[str, Any]:
    path = ROOT / "logits" / phase / "twitch" / f"seed-{seed}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("dataset") != "twitch" or int(payload.get("seed")) != seed:
        raise RuntimeError(f"R52 payload mismatch: {path}")
    return payload


def _cached_tree_probabilities(
    phase: str,
    seed: int,
    variant: str,
    leaf: int,
    x: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    path = ROOT / "tree_probabilities" / phase / variant / f"leaf-{leaf}" / f"seed-{seed}.pt"
    mask_hash = tensor_sha256(torch.as_tensor(train_mask, dtype=torch.uint8))
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("seed") != seed or payload.get("train_mask_sha256") != mask_hash:
            raise RuntimeError(f"R52 stale tree cache: {path}")
        value = torch.as_tensor(payload["probabilities"], dtype=torch.float32).cpu()
        if value.shape != (len(labels), num_classes):
            raise RuntimeError(f"R52 tree cache shape mismatch: {path}")
        return value
    value = fit_train_only_tree_probabilities(x, labels, train_mask, num_classes, seed, leaf)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "campaign": "R52",
            "dataset": "twitch",
            "phase": phase,
            "variant": variant,
            "min_samples_leaf": leaf,
            "seed": seed,
            "train_mask_sha256": mask_hash,
            "probabilities": value,
        },
        path,
    )
    return value


def score(phase: str, evaluation_mask: str) -> tuple[list[int], list[dict[str, float]], dict[str, Any]]:
    seeds = _seeds(phase)
    gate = _gate("twitch")
    snapshot = torch.load(gate["snapshot"], map_location="cpu", weights_only=False)
    raw = torch.as_tensor(snapshot["x"], dtype=torch.float32).cpu()
    structure = torch.load(gate["embedding"], map_location="cpu", weights_only=False)
    structure = torch.as_tensor(structure, dtype=torch.float32).cpu()
    augmented = torch.cat((raw, structure), dim=1)
    labels = torch.as_tensor(snapshot["y"], dtype=torch.long).cpu()
    rows: list[dict[str, float]] = []
    for seed in seeds:
        payload = _payload(phase, seed)
        logits = torch.as_tensor(payload["logits"], dtype=torch.float32).cpu()
        masks = payload["masks"]
        row = {"base": accuracy(logits.argmax(dim=1), labels, masks[evaluation_mask])}
        base_log = F.log_softmax(logits, dim=1)
        for leaf in LEAVES:
            raw_p = _cached_tree_probabilities(phase, seed, "raw", leaf, raw, labels, masks["train"], logits.shape[1])
            aug_p = _cached_tree_probabilities(phase, seed, "augmented", leaf, augmented, labels, masks["train"], logits.shape[1])
            for beta in BETAS:
                raw_tag = f"raw-tree-l{leaf}-b{beta:g}"
                aug_tag = f"aug-tree-l{leaf}-b{beta:g}"
                row[raw_tag] = accuracy((base_log + beta * raw_p.clamp_min(1e-12).log()).argmax(dim=1), labels, masks[evaluation_mask])
                row[aug_tag] = accuracy((base_log + beta * aug_p.clamp_min(1e-12).log()).argmax(dim=1), labels, masks[evaluation_mask])
        rows.append(row)
    source = {
        "snapshot": gate["snapshot"],
        "snapshot_sha256": gate["snapshot_sha256"],
        "structure_embedding": gate["embedding"],
        "structure_embedding_sha256": gate["embedding_sha256"],
        "raw_dim": int(raw.shape[1]),
        "structure_dim": int(structure.shape[1]),
        "new_api_calls": 0,
    }
    return list(seeds), rows, source


def _paired_stats(deltas: list[float]) -> dict[str, Any]:
    values = np.asarray(deltas, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    sem = std / np.sqrt(len(values))
    critical = float(stats.t.ppf(.975, len(values) - 1))
    test = stats.ttest_1samp(values, 0.0)
    return {
        "mean_pp": mean,
        "std_sample_pp": std,
        "ci95_pp": [float(mean - critical * sem), float(mean + critical * sem)],
        "paired_t": {"statistic": float(test.statistic), "df": len(values) - 1, "p": float(test.pvalue)},
        "positive": int((values > 0).sum()),
        "deltas_pp": values.tolist(),
    }


def screen() -> Path:
    seeds, rows, source = score("screen", "valid")
    candidates: dict[str, Any] = {}
    eligible: list[str] = []
    for leaf in LEAVES:
        for beta in BETAS:
            tag = f"aug-tree-l{leaf}-b{beta:g}"
            raw_tag = f"raw-tree-l{leaf}-b{beta:g}"
            vs_base = _paired_stats([row[tag] - row["base"] for row in rows])
            vs_raw = _paired_stats([row[tag] - row[raw_tag] for row in rows])
            candidates[tag] = {
                "matching_raw_control": raw_tag,
                "validation_mean": float(np.mean([row[tag] for row in rows])),
                "vs_base": vs_base,
                "vs_raw_control": vs_raw,
            }
            if vs_base["mean_pp"] >= .30 and vs_base["positive"] == 3 and vs_raw["mean_pp"] >= .05 and vs_raw["positive"] == 3:
                eligible.append(tag)
    selected = max(eligible, key=lambda tag: candidates[tag]["validation_mean"]) if eligible else None
    record = {"schema_version": 1, "campaign": "R52", "dataset": "twitch", "seeds": seeds, "selected": selected, "eligible": eligible, "candidates": candidates, "source": source}
    path = ROOT / "screen_gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r52] screen selected={selected} eligible={len(eligible)}", flush=True)
    return path


def _holm_two(p_first: float, p_second: float) -> bool:
    values = sorted((float(p_first), float(p_second)))
    return values[0] <= .025 and values[1] <= .05


def confirm() -> Path | None:
    gate = json.loads((ROOT / "screen_gate.json").read_text(encoding="utf-8"))
    selected = gate.get("selected")
    if not selected:
        print("[r52] confirmation skipped; screen failed", flush=True)
        return None
    raw_tag = gate["candidates"][selected]["matching_raw_control"]
    seeds, val_rows, source = score("confirm", "valid")
    vs_base = _paired_stats([row[selected] - row["base"] for row in val_rows])
    vs_raw = _paired_stats([row[selected] - row[raw_tag] for row in val_rows])
    stable = vs_base["positive"] >= 4 and vs_raw["positive"] >= 4 and vs_base["ci95_pp"][0] > 0 and vs_raw["ci95_pp"][0] > 0
    significant = _holm_two(vs_base["paired_t"]["p"], vs_raw["paired_t"]["p"])
    passed = bool(stable and significant)
    record: dict[str, Any] = {
        "schema_version": 1,
        "campaign": "R52",
        "dataset": "twitch",
        "selected": selected,
        "matching_raw_control": raw_tag,
        "seeds": seeds,
        "validation_vs_base": vs_base,
        "validation_vs_raw_control": vs_raw,
        "holm_two_pass": significant,
        "validation_confirmation_pass": passed,
        "test_read_after_validation_gate": passed,
        "source": source,
        "new_api_calls": 0,
    }
    if passed:
        _, test_rows, _ = score("confirm", "test")
        test_vs_base = _paired_stats([row[selected] - row["base"] for row in test_rows])
        test_vs_raw = _paired_stats([row[selected] - row[raw_tag] for row in test_rows])
        candidate = float(np.mean([row[selected] for row in test_rows]))
        base = float(np.mean([row["base"] for row in test_rows]))
        import pandas as pd
        baseline = float(pd.read_csv(BASELINE).loc[lambda f: f["dname"].eq("twitch")].iloc[0]["test_mean"])
        record["test_vs_same_seed_base"] = test_vs_base
        record["test_vs_raw_control"] = test_vs_raw
        record["test_means"] = {
            "candidate": candidate,
            "same_seed_base": base,
            "baseline_csv": baseline,
            "candidate_minus_baseline_csv_pp": candidate - baseline,
            "target_pp": 2.0,
            "target_pass": bool(candidate - baseline >= 2.0),
        }
    path = ROOT / "confirmation_gate.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r52] confirm val/base={vs_base['mean_pp']:+.4f} val/raw={vs_raw['mean_pp']:+.4f} pass={passed} target={record.get('test_means', {}).get('target_pass')}", flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("collect-screen", "screen", "collect-confirm", "confirm"), required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.step == "collect-screen":
        collect("screen", args.device)
    elif args.step == "screen":
        screen()
    elif args.step == "collect-confirm":
        collect("confirm", args.device)
    else:
        confirm()


if __name__ == "__main__":
    main()
