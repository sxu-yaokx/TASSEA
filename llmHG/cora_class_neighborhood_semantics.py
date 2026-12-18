"""Build label-free class-related neighborhood semantics for Cora.

Only the task ontology, E0 text embeddings, and hypergraph incidence are used.
Gold labels and data splits are intentionally absent from this module.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from llmHG.encode_text import deterministic_derangement, encode_texts_qwen3
from llmHG.loader import load_emb_data_file
from llmHG.prompts import CLASSES
from llmHG.zero_api_controls import extract_nontrivial_v2e_incidence, row_l2_normalize

CLASS_DESCRIPTIONS = {
    "Case Based": "Case-based reasoning, analogy, retrieval of past cases, adaptation, and memory-based problem solving.",
    "Genetic Algorithms": "Genetic algorithms, evolutionary computation, populations, mutation, crossover, fitness, and evolutionary search.",
    "Neural Networks": "Artificial neural networks, connectionist models, multilayer perceptrons, recurrent networks, and representation learning.",
    "Probabilistic Methods": "Probabilistic and statistical learning, Bayesian inference, graphical models, uncertainty, sampling, and density estimation.",
    "Reinforcement Learning": "Reinforcement learning, agents, rewards, policies, value functions, sequential decisions, and adaptive control.",
    "Rule Learning": "Rule induction, symbolic concept learning, logic programs, decision rules, and interpretable if-then classifiers.",
    "Theory": "Machine-learning theory, computational learning theory, formal analysis, bounds, complexity, and mathematical foundations.",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_prototype_texts() -> list[str]:
    return [
        f"Cora research category: {name}. Definition: {CLASS_DESCRIPTIONS[name]}"
        for name in CLASSES["cora"]
    ]


def cosine_distribution(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    x = row_l2_normalize(embeddings.detach().cpu().float())
    p = row_l2_normalize(prototypes.detach().cpu().float())
    if x.shape[1] != p.shape[1]:
        raise ValueError("embedding and prototype dimensions must match")
    return torch.softmax((x @ p.T) / temperature, dim=1)


def leave_one_out_neighborhoods(
    text_embedding: torch.Tensor,
    incidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-incidence and per-node leave-one-out semantic centroids.

    Hyperedges and node memberships are reduced in stable sorted order to avoid
    Windows multithreaded floating-point aggregation drift.
    """
    text = row_l2_normalize(text_embedding.detach().cpu().float())
    pairs = incidence.detach().cpu().long()
    if pairs.ndim != 2 or pairs.shape[0] != 2 or pairs.shape[1] == 0:
        raise ValueError("incidence must have shape [2, I] with I > 0")
    nodes, edges = pairs
    if int(nodes.min()) < 0 or int(nodes.max()) >= text.shape[0]:
        raise ValueError("incidence contains an out-of-range node")
    num_edges = int(edges.max()) + 1
    edge_members: list[list[int]] = [[] for _ in range(num_edges)]
    for node, edge in zip(nodes.tolist(), edges.tolist()):
        edge_members[edge].append(node)
    per_incidence: list[torch.Tensor] = []
    valid_nodes: list[int] = []
    valid_edges: list[int] = []
    for edge, members in enumerate(edge_members):
        members = sorted(set(members))
        if len(members) < 2:
            continue
        edge_sum = text[members].sum(dim=0)
        for node in members:
            centroid = (edge_sum - text[node]) / (len(members) - 1)
            per_incidence.append(row_l2_normalize(centroid.unsqueeze(0))[0])
            valid_nodes.append(node)
            valid_edges.append(edge)
    if not per_incidence:
        raise ValueError("no non-singleton hyperedge memberships")
    incidence_centroids = torch.stack(per_incidence)
    node_centroids = torch.zeros_like(text)
    counts = torch.zeros(text.shape[0], dtype=torch.long)
    by_node: list[list[int]] = [[] for _ in range(text.shape[0])]
    for index, node in enumerate(valid_nodes):
        by_node[node].append(index)
    for node, indices in enumerate(by_node):
        if indices:
            node_centroids[node] = row_l2_normalize(
                incidence_centroids[indices].mean(dim=0, keepdim=True)
            )[0]
            counts[node] = len(indices)
    covered = counts > 0
    return (
        incidence_centroids,
        node_centroids,
        torch.tensor(valid_nodes, dtype=torch.long),
        torch.tensor(valid_edges, dtype=torch.long),
    )


def aggregate_incidence_distributions(
    distributions: torch.Tensor,
    incidence_nodes: torch.Tensor,
    *,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if distributions.shape[0] != incidence_nodes.numel():
        raise ValueError("distribution rows must match incidence nodes")
    output = torch.zeros((num_nodes, distributions.shape[1]), dtype=torch.float32)
    agreement = torch.zeros(num_nodes, dtype=torch.float32)
    counts = torch.zeros(num_nodes, dtype=torch.long)
    by_node: list[list[int]] = [[] for _ in range(num_nodes)]
    for index, node in enumerate(incidence_nodes.tolist()):
        by_node[node].append(index)
    for node, indices in enumerate(by_node):
        if not indices:
            continue
        current = distributions[indices]
        output[node] = current.mean(dim=0)
        top = int(output[node].argmax())
        agreement[node] = (current.argmax(dim=1) == top).float().mean()
        counts[node] = len(indices)
    return output, agreement, counts > 0


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if p.shape != q.shape:
        raise ValueError("distribution shapes must match")
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p.log() - m.log())).sum(dim=1) + 0.5 * (
        q * (q.log() - m.log())
    ).sum(dim=1)


def distribution_margin(distribution: torch.Tensor) -> torch.Tensor:
    top2 = distribution.topk(k=2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def select_exact_gate(
    score: torch.Tensor,
    covered: torch.Tensor,
    fraction: float,
) -> torch.Tensor:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    candidates = covered.nonzero(as_tuple=False).flatten()
    count = max(1, int(round(fraction * candidates.numel())))
    order = torch.argsort(score[candidates], descending=True, stable=True)
    gate = torch.zeros_like(covered)
    gate[candidates[order[:count]]] = True
    return gate


def shuffled_rows(value: torch.Tensor, covered: torch.Tensor, seed: int) -> tuple[torch.Tensor, list[int]]:
    indices = covered.nonzero(as_tuple=False).flatten()
    permutation_np = deterministic_derangement(indices.numel(), seed)
    permutation = torch.as_tensor(permutation_np, dtype=torch.long)
    output = value.clone()
    output[indices] = value[indices[permutation]]
    return output, permutation.tolist()


def build_residual(
    e0: torch.Tensor,
    semantic: torch.Tensor,
    gate: torch.Tensor,
    reliability: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    if e0.shape != semantic.shape or gate.shape != reliability.shape or gate.shape != (e0.shape[0],):
        raise ValueError("residual inputs have incompatible shapes")
    weight = gate.float().unsqueeze(1) * reliability.clamp(0, 1).unsqueeze(1)
    return e0.float() + beta * weight * semantic.float()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--e0", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--batch_size", type=int, default=7)
    parser.add_argument("--overwrite_prototypes", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    e0 = load_emb_data_file(args.e0)
    if e0.shape != (2708, 512) or int(snapshot["x"].shape[0]) != 2708:
        raise ValueError("Expected Cora with E0 shape [2708, 512]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prototype_path = args.output_dir / "cora_class_name_prototypes_qwen3_512.pt"
    if prototype_path.exists() and not args.overwrite_prototypes:
        prototypes = torch.load(prototype_path, map_location="cpu", weights_only=True).float()
    else:
        prototypes = encode_texts_qwen3(
            class_prototype_texts(), dim=512, batch_size=args.batch_size
        )
        torch.save(prototypes, prototype_path)
    if prototypes.shape != (7, 512):
        raise ValueError(f"Unexpected prototype shape {tuple(prototypes.shape)}")

    incidence = extract_nontrivial_v2e_incidence(snapshot["hyperedge_index"], 2708)
    inc_centroids, node_centroids, inc_nodes, _ = leave_one_out_neighborhoods(e0, incidence)
    text_dist = cosine_distribution(e0, prototypes, temperature=args.temperature)
    inc_dist = cosine_distribution(inc_centroids, prototypes, temperature=args.temperature)
    neighbor_dist, hyperedge_agreement, covered = aggregate_incidence_distributions(
        inc_dist, inc_nodes, num_nodes=2708
    )
    divergence = js_divergence(text_dist, neighbor_dist.clamp_min(1e-8))
    neighbor_margin = distribution_margin(neighbor_dist)
    reliability = (neighbor_margin * hyperedge_agreement).clamp(0, 1)
    expected_prototype = row_l2_normalize(neighbor_dist @ row_l2_normalize(prototypes))
    shuffled_prototype, permutation = shuffled_rows(expected_prototype, covered, seed=0)
    shuffled_centroid, _ = shuffled_rows(node_centroids, covered, seed=0)

    classes = list(CLASSES["cora"])
    score_path = args.output_dir / "cora_class_neighborhood_scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "node_idx", "covered", "incident_non_singleton_hyperedges",
            "text_top_class", "text_top_probability", "text_margin",
            "neighbor_top_class", "neighbor_top_probability", "neighbor_margin",
            "hyperedge_class_agreement", "js_divergence", "reliability",
        ] + [f"neighbor_probability_{name.replace(' ', '_')}" for name in classes]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        counts = torch.bincount(inc_nodes, minlength=2708)
        for node in range(2708):
            text_top = int(text_dist[node].argmax())
            neighbor_top = int(neighbor_dist[node].argmax()) if covered[node] else 0
            row: dict[str, Any] = {
                "node_idx": node,
                "covered": int(covered[node]),
                "incident_non_singleton_hyperedges": int(counts[node]),
                "text_top_class": classes[text_top],
                "text_top_probability": float(text_dist[node, text_top]),
                "text_margin": float(distribution_margin(text_dist[node : node + 1])[0]),
                "neighbor_top_class": classes[neighbor_top] if covered[node] else "",
                "neighbor_top_probability": float(neighbor_dist[node, neighbor_top]) if covered[node] else 0.0,
                "neighbor_margin": float(neighbor_margin[node]),
                "hyperedge_class_agreement": float(hyperedge_agreement[node]),
                "js_divergence": float(divergence[node]) if covered[node] else 0.0,
                "reliability": float(reliability[node]),
            }
            for index, name in enumerate(classes):
                row[f"neighbor_probability_{name.replace(' ', '_')}"] = float(neighbor_dist[node, index])
            writer.writerow(row)

    outputs: dict[str, Any] = {}
    for fraction in (0.10, 0.25):
        gate_score = divergence * (0.5 + 0.5 * reliability)
        gate = select_exact_gate(gate_score, covered, fraction)
        pct = int(round(100 * fraction))
        for beta in (0.25, 0.5, 1.0):
            beta_tag = str(beta).replace(".", "p")
            variants = {
                "class": expected_prototype,
                "direct": node_centroids,
                "class-shuffled": shuffled_prototype,
                "direct-shuffled": shuffled_centroid,
            }
            for variant, semantic in variants.items():
                tensor = build_residual(e0, semantic, gate, reliability, beta)
                name = f"cora-classneigh-{variant}-p{pct}-b{beta_tag}"
                path = args.output_dir / (
                    f"title_abstract_llm-{name}_emb-Qwen-Qwen3-Embedding-0.6B_dim-512.pt"
                )
                torch.save(tensor, path)
                changed = (tensor - e0).abs().amax(dim=1) > 1e-7
                manifest = {
                    "schema_version": 1,
                    "dataset": "cora",
                    "method": "label_free_class_related_leave_one_out_neighborhood",
                    "variant": variant,
                    "fraction": fraction,
                    "beta": beta,
                    "temperature": args.temperature,
                    "num_covered_nodes": int(covered.sum()),
                    "num_selected_nodes": int(gate.sum()),
                    "num_changed_rows": int(changed.sum()),
                    "selected_node_ids": gate.nonzero(as_tuple=False).flatten().tolist(),
                    "uses_gold_labels": False,
                    "uses_split_membership": False,
                    "uses_test_metrics": False,
                    "class_names": classes,
                    "class_descriptions": CLASS_DESCRIPTIONS,
                    "output": str(path.resolve()),
                    "output_sha256": sha256_file(path),
                    "e0": str(args.e0.resolve()),
                    "e0_sha256": sha256_file(args.e0),
                    "snapshot": str(args.snapshot.resolve()),
                    "snapshot_sha256": sha256_file(args.snapshot),
                    "prototype_file": str(prototype_path.resolve()),
                    "prototype_sha256": sha256_file(prototype_path),
                    "score_file": str(score_path.resolve()),
                    "new_llm_api_calls": 0,
                    "shuffle_seed": 0 if "shuffled" in variant else None,
                    "covered_permutation": permutation if "shuffled" in variant else None,
                }
                path.with_suffix(".manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                outputs[name] = {
                    "path": str(path.resolve()),
                    "changed_rows": int(changed.sum()),
                    "sha256": manifest["output_sha256"],
                }
    summary = {
        "dataset": "cora",
        "prototype_shape": list(prototypes.shape),
        "covered_nodes": int(covered.sum()),
        "outputs": outputs,
        "new_llm_api_calls": 0,
    }
    (args.output_dir / "class_neighborhood_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"covered_nodes": summary["covered_nodes"], "output_count": len(outputs)}, indent=2))


if __name__ == "__main__":
    main()
