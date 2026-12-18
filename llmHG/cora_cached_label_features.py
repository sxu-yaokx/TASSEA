"""Materialize label-free feature views from cached Cora LLM JSON answers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from dhgbench.lib_utils.experiment_recorder import sha256_file
from llmHG.encode_text import deterministic_derangement
from llmHG.cora_class_neighborhood_semantics import leave_one_out_neighborhoods
from llmHG.zero_api_controls import extract_nontrivial_v2e_incidence


CORA_CLASSES = (
    "Case Based",
    "Genetic Algorithms",
    "Neural Networks",
    "Probabilistic Methods",
    "Reinforcement Learning",
    "Rule Learning",
    "Theory",
)

# Integer-label semantics in the processed DHG-Bench Cora cocitation snapshot.
CORA_DATASET_LABEL_ORDER = (
    "Genetic Algorithms",
    "Theory",
    "Rule Learning",
    "Neural Networks",
    "Case Based",
    "Probabilistic Methods",
    "Reinforcement Learning",
)


def load_label_confidence(answer_file: Path, expected_rows: int = 2708) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.empty(expected_rows, dtype=torch.long)
    confidence = torch.empty(expected_rows, dtype=torch.float32)
    class_index = {name.casefold(): index for index, name in enumerate(CORA_CLASSES)}
    with answer_file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not {"node_idx", "answer"}.issubset(reader.fieldnames):
            raise ValueError(f"Missing node_idx/answer columns in {answer_file}")
        count = 0
        for expected_idx, row in enumerate(reader):
            if expected_idx >= expected_rows:
                raise ValueError(f"Too many rows in {answer_file}")
            if int(row["node_idx"]) != expected_idx:
                raise ValueError(f"node_idx must be ordered; row {expected_idx} has {row['node_idx']}")
            payload = json.loads(row["answer"])
            label = str(payload.get("label", "")).strip().casefold()
            if label not in class_index:
                raise ValueError(f"Unknown Cora class {label!r} at node {expected_idx}")
            value = float(payload.get("confidence", 1.0))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid confidence {value} at node {expected_idx}")
            labels[expected_idx] = class_index[label]
            confidence[expected_idx] = value
            count += 1
    if count != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {count}")
    return labels, confidence


def build_class_features(
    labels: torch.Tensor,
    confidence: torch.Tensor,
    *,
    num_classes: int = 7,
) -> torch.Tensor:
    """Encode prediction confidence as a calibrated categorical distribution."""
    if labels.ndim != 1 or confidence.shape != labels.shape:
        raise ValueError("labels and confidence must be same-length vectors")
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    residual = (1.0 - confidence).unsqueeze(1) / (num_classes - 1)
    features = residual.repeat(1, num_classes)
    features.scatter_(1, labels.unsqueeze(1), confidence.unsqueeze(1))
    return features


def shuffled_features(features: torch.Tensor, seed: int) -> tuple[torch.Tensor, list[int]]:
    permutation = deterministic_derangement(features.shape[0], seed)
    return features[torch.from_numpy(permutation)], permutation.tolist()


def combine_text_and_class(text: torch.Tensor, classes: torch.Tensor, gamma: float) -> torch.Tensor:
    if text.ndim != 2 or classes.ndim != 2 or text.shape[0] != classes.shape[0]:
        raise ValueError("text and class features must be row-aligned matrices")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    text = text.float() / text.float().norm(dim=1, keepdim=True).clamp_min(1e-12)
    classes = classes.float() / classes.float().norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.cat((text, gamma * classes), dim=1)


def pseudo_class_similarity(
    text: torch.Tensor,
    labels: torch.Tensor,
    confidence: torch.Tensor,
    *,
    num_classes: int = 7,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Return similarities to confidence-weighted pseudo-class text centroids."""
    text = F.normalize(text.float(), dim=1)
    centroids = torch.zeros((num_classes, text.shape[1]), dtype=text.dtype)
    for class_idx in range(num_classes):
        mask = labels.eq(class_idx)
        if not bool(mask.any()):
            raise ValueError(f"Pseudo class {class_idx} has no members")
        weights = confidence[mask].float().unsqueeze(1)
        centroids[class_idx] = (text[mask] * weights).sum(dim=0) / weights.sum().clamp_min(1e-12)
    logits = text @ F.normalize(centroids, dim=1).T / temperature
    return torch.softmax(logits, dim=1)


def leave_one_out_class_neighborhood(
    class_features: torch.Tensor,
    incidence: torch.Tensor,
) -> torch.Tensor:
    """Aggregate other-node pseudo-class evidence through each incident hyperedge."""
    _, node_centroids, _, _ = leave_one_out_neighborhoods(class_features, incidence)
    return node_centroids


def write_embedding(path: Path, tensor: torch.Tensor, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.to(torch.float32), path)
    metadata = {**metadata, "embedding_sha256": sha256_file(path), "shape": list(tensor.shape)}
    path.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--e0-embedding", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--gammas", type=float, nargs="*", default=(0.25, 0.5, 1.0))
    parser.add_argument("--control-seed", type=int, default=41)
    args = parser.parse_args()
    labels, confidence = load_label_confidence(args.answer_file)
    aligned = build_class_features(labels, confidence)
    shuffled, permutation = shuffled_features(aligned, args.control_seed)
    common = {
        "dataset": "cora",
        "source": "cached_llm_json_label_confidence",
        "answer_file": str(args.answer_file.resolve()),
        "answer_sha256": sha256_file(args.answer_file),
        "class_order": list(CORA_CLASSES),
        "uses_gold_labels": False,
        "uses_split_membership": False,
        "uses_test_metrics": False,
        "new_chat_api_calls": 0,
    }
    aligned_path = args.output_dir / "title_abstract_llm-cached-label-confidence_emb-categorical_dim-7.pt"
    write_embedding(aligned_path, aligned, {**common, "control": "aligned"})
    shuffled_path = args.output_dir / "title_abstract_llm-cached-label-confidence-shuffled_emb-categorical_dim-7.pt"
    permutation_bytes = torch.tensor(permutation, dtype=torch.int64).numpy().astype("<i8").tobytes()
    write_embedding(
        shuffled_path,
        shuffled,
        {
            **common,
            "control": "node_derangement",
            "control_seed": args.control_seed,
            "permutation_fixed_points": sum(i == j for i, j in enumerate(permutation)),
            "permutation_sha256": hashlib.sha256(permutation_bytes).hexdigest(),
        },
    )
    outputs = {"aligned": str(aligned_path), "shuffled": str(shuffled_path)}
    dataset_columns = [CORA_CLASSES.index(name) for name in CORA_DATASET_LABEL_ORDER]
    for control, source in (("aligned", aligned), ("shuffled", shuffled)):
        pseudo_path = args.output_dir / f"cora_cached_pseudo_labels_{control}.pt"
        pseudo = source[:, dataset_columns]
        torch.save(pseudo, pseudo_path)
        pseudo_path.with_suffix(".manifest.json").write_text(
            json.dumps(
                {
                    **common,
                    "control": control,
                    "dataset_label_order": list(CORA_DATASET_LABEL_ORDER),
                    "shape": list(pseudo.shape),
                    "sha256": sha256_file(pseudo_path),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        outputs[f"pseudo_{control}"] = str(pseudo_path)
        hard = torch.zeros_like(pseudo)
        hard.scatter_(1, pseudo.argmax(dim=1, keepdim=True), pseudo.max(dim=1, keepdim=True).values)
        hard_path = args.output_dir / f"cora_cached_pseudo_labels_hard_{control}.pt"
        torch.save(hard, hard_path)
        hard_path.with_suffix(".manifest.json").write_text(
            json.dumps(
                {
                    **common,
                    "control": control,
                    "target": "confidence_weighted_hard_label",
                    "dataset_label_order": list(CORA_DATASET_LABEL_ORDER),
                    "shape": list(hard.shape),
                    "sha256": sha256_file(hard_path),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        outputs[f"pseudo_hard_{control}"] = str(hard_path)
    if args.e0_embedding is not None:
        e0 = torch.load(args.e0_embedding, map_location="cpu", weights_only=True).float()
        if e0.shape[0] != aligned.shape[0]:
            raise ValueError(f"E0 rows {e0.shape[0]} do not match {aligned.shape[0]}")
        for gamma in args.gammas:
            gamma_tag = str(gamma).replace(".", "p")
            for control, classes in (("aligned", aligned), ("shuffled", shuffled)):
                combined = combine_text_and_class(e0, classes, gamma)
                path = args.output_dir / (
                    f"title_abstract_llm-cached-label-{control}-g{gamma_tag}_"
                    f"emb-categorical_dim-{combined.shape[1]}.pt"
                )
                write_embedding(
                    path,
                    combined,
                    {
                        **common,
                        "control": control,
                        "gamma": gamma,
                        "e0_embedding": str(args.e0_embedding.resolve()),
                        "e0_sha256": sha256_file(args.e0_embedding),
                        "fusion": "concat(row_norm(E0), gamma * row_norm(label_confidence))",
                    },
                )
                outputs[f"{control}_g{gamma_tag}"] = str(path)

        semantic_views: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            "centroid": (
                pseudo_class_similarity(e0, labels, confidence),
                pseudo_class_similarity(
                    e0,
                    labels[torch.tensor(permutation)],
                    confidence[torch.tensor(permutation)],
                ),
            )
        }
        if args.snapshot is not None:
            snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
            incidence = extract_nontrivial_v2e_incidence(snapshot["hyperedge_index"], e0.shape[0])
            aligned_neighbor = leave_one_out_class_neighborhood(aligned, incidence)
            shuffled_neighbor = leave_one_out_class_neighborhood(shuffled, incidence)
            semantic_views["neighbor"] = (aligned_neighbor, shuffled_neighbor)
            semantic_views["own-neighbor"] = (
                torch.cat((aligned, aligned_neighbor), dim=1),
                torch.cat((shuffled, shuffled_neighbor), dim=1),
            )
            dataset_aligned = aligned[:, dataset_columns]
            dataset_shuffled = shuffled[:, dataset_columns]
            for control, own, neighbor in (
                ("aligned", dataset_aligned, aligned_neighbor[:, dataset_columns]),
                ("shuffled", dataset_shuffled, shuffled_neighbor[:, dataset_columns]),
            ):
                consensus = (
                    own.argmax(dim=1).eq(neighbor.argmax(dim=1))
                    & neighbor.norm(dim=1).gt(0)
                    & neighbor.max(dim=1).values.ge(0.8)
                )
                gated = own.clone()
                gated[~consensus] = 0.0
                gated_path = args.output_dir / f"cora_cached_pseudo_labels_consensus_{control}.pt"
                torch.save(gated, gated_path)
                gated_path.with_suffix(".manifest.json").write_text(
                    json.dumps(
                        {
                            **common,
                            "control": control,
                            "gate": "own_label_equals_leave_one_out_neighbor_label_and_neighbor_max_ge_0.8",
                            "selected_nodes": int(consensus.sum().item()),
                            "dataset_label_order": list(CORA_DATASET_LABEL_ORDER),
                            "shape": list(gated.shape),
                            "sha256": sha256_file(gated_path),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                outputs[f"consensus_pseudo_{control}"] = str(gated_path)

        for view, (aligned_view, shuffled_view) in semantic_views.items():
            for gamma in args.gammas:
                gamma_tag = str(gamma).replace(".", "p")
                for control, feature_view in (("aligned", aligned_view), ("shuffled", shuffled_view)):
                    combined = combine_text_and_class(e0, feature_view, gamma)
                    path = args.output_dir / (
                        f"title_abstract_llm-cached-{view}-{control}-g{gamma_tag}_"
                        f"emb-categorical_dim-{combined.shape[1]}.pt"
                    )
                    write_embedding(
                        path,
                        combined,
                        {
                            **common,
                            "control": control,
                            "semantic_view": view,
                            "gamma": gamma,
                            "e0_embedding": str(args.e0_embedding.resolve()),
                            "e0_sha256": sha256_file(args.e0_embedding),
                            "snapshot": str(args.snapshot.resolve()) if args.snapshot else None,
                            "fusion": "concat(row_norm(E0), gamma * row_norm(semantic_view))",
                        },
                    )
                    outputs[f"{view}_{control}_g{gamma_tag}"] = str(path)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
