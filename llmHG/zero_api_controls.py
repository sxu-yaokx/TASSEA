"""Zero-API feature controls for text-free hypergraph experiments.

The structural block follows complementary families in
``Categorization and Empirical Insights.md``:

- M1: incident-hyperedge degree.
- M2: co-occurrence neighbor degree.
- M10: eigenvector centrality on the weighted clique expansion.
- M18: hypercoreness using whole-hyperedge peeling.
- M23: clustering coefficient on the unweighted clique expansion.

Hyperedge-size summaries and participation diversity are descriptive
higher-order statistics, not claimed as exact numbered survey measures.
"""
from __future__ import annotations

import csv
import heapq
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from llmHG.paths import response_dir


CONTROL_CHOICES = (
    "none",
    "b0_baseline",
    "b0_normpad",
    "b0_embedpad",
    "b0_rawembedpad",
    "b1_struct",
    "b3_role",
    "a0_raw",
    "a1_center",
    "a2_abtt",
    "c0_shuffle",
    "c1_random",
)

STRUCTURAL_FEATURE_NAMES = (
    "m1_incident_hyperedge_degree",
    "m2_cooccurrence_neighbor_degree",
    "m10_weighted_clique_eigenvector",
    "m18_hypercoreness",
    "m23_clique_clustering",
    "incident_hyperedge_size_mean",
    "incident_hyperedge_size_std",
    "incident_hyperedge_size_max",
    "incident_hyperedge_participation_diversity",
    "is_isolated",
)

# These profiles separate local incidence statistics from global clique-based
# topology.  The all-property B1 block remains the default for backwards
# compatibility; profiles are used only by the zero-API ablation screen.
STRUCTURAL_FEATURE_PROFILES: dict[str, tuple[int, ...]] = {
    "local": (0, 1, 5, 6, 7, 8),
    "global": (2, 3, 4),
    "no_isolation": tuple(range(9)),
    "full": tuple(range(len(STRUCTURAL_FEATURE_NAMES))),
}

ROLE_NAMES = ("central", "bridge", "clustered", "peripheral", "isolated", "mixed")


def extract_v2e_incidence(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Return deduplicated, zero-based ``[node, hyperedge]`` incidence pairs."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, I], got {tuple(edge_index.shape)}")
    pairs = edge_index.detach().cpu().to(torch.long)
    node_row, edge_row = pairs[0], pairs[1]

    node_is_valid = (node_row >= 0) & (node_row < num_nodes)
    # Processed DHG-Bench snapshots are already V2E and use zero-based
    # hyperedge ids, which may overlap the node-id range. If every first-row
    # entry is a valid node, retain the complete tensor. Otherwise, extract
    # the forward half from a bipartite/bidirectional representation.
    if bool(node_is_valid.all()):
        forward = node_is_valid & (edge_row >= 0)
    else:
        forward = node_is_valid & (edge_row >= num_nodes)
    nodes = node_row[forward]
    raw_edges = edge_row[forward]
    if nodes.numel() == 0:
        raise ValueError("No node-to-hyperedge incidence pairs found.")

    pairs = np.stack(
        (
            nodes.detach().cpu().numpy().astype(np.int64, copy=False),
            raw_edges.detach().cpu().numpy().astype(np.int64, copy=False),
        )
    )
    pairs = np.unique(pairs, axis=1)
    _, edge_ids = np.unique(pairs[1], return_inverse=True)
    return torch.from_numpy(
        np.stack((pairs[0], edge_ids.astype(np.int64, copy=False)))
    ).to(torch.long)


def extract_nontrivial_v2e_incidence(
    edge_index: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Return size>=2 hyperedges, excluding message-passing self-loops."""
    incidence = extract_v2e_incidence(edge_index, num_nodes)
    edge_sizes = torch.bincount(incidence[1])
    keep = edge_sizes[incidence[1]].ge(2)
    filtered = incidence[:, keep]
    if filtered.numel() == 0:
        raise ValueError("No nontrivial (size>=2) hyperedge incidences found.")
    _, edge_ids = torch.unique(filtered[1], sorted=True, return_inverse=True)
    return torch.stack((filtered[0], edge_ids))


def structural_group_masks(
    incidence: torch.Tensor, num_nodes: int
) -> dict[str, torch.Tensor]:
    degree = torch.bincount(incidence[0], minlength=num_nodes)
    isolated = degree.eq(0)
    groups: dict[str, torch.Tensor] = {}
    if bool(isolated.any()):
        groups["isolated"] = isolated
    if bool((~isolated).any()):
        groups["connected"] = ~isolated
    return groups


def _incidence_lists(
    incidence: torch.Tensor, num_nodes: int
) -> tuple[list[list[int]], list[list[int]]]:
    num_edges = int(incidence[1].max().item()) + 1
    node_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    edge_nodes: list[list[int]] = [[] for _ in range(num_edges)]
    for node, edge in incidence.t().tolist():
        node_edges[node].append(edge)
        edge_nodes[edge].append(node)
    return node_edges, edge_nodes


def _neighbor_sets(edge_nodes: Iterable[Iterable[int]], num_nodes: int) -> list[set[int]]:
    neighbors = [set() for _ in range(num_nodes)]
    for raw_nodes in edge_nodes:
        nodes = list(dict.fromkeys(raw_nodes))
        for node in nodes:
            neighbors[node].update(nodes)
            neighbors[node].discard(node)
    return neighbors


def _m10_eigenvector(
    incidence: torch.Tensor,
    num_nodes: int,
    num_edges: int,
    *,
    iterations: int = 50,
    tolerance: float = 1e-7,
) -> torch.Tensor:
    """Power iteration on the weighted clique-expansion adjacency."""
    nodes, edges = incidence
    value = torch.full((num_nodes,), 1.0 / max(num_nodes, 1), dtype=torch.float64)
    for _ in range(iterations):
        edge_sum = torch.zeros(num_edges, dtype=torch.float64)
        edge_sum.index_add_(0, edges, value[nodes])
        updated = torch.zeros(num_nodes, dtype=torch.float64)
        updated.index_add_(0, nodes, edge_sum[edges] - value[nodes])
        norm = updated.norm(p=2)
        if float(norm.item()) <= 1e-15:
            return torch.zeros(num_nodes, dtype=torch.float32)
        updated /= norm
        if float((updated - value).abs().max().item()) < tolerance:
            value = updated
            break
        value = updated
    return value.to(torch.float32)


def _m18_hypercoreness(
    node_edges: list[list[int]], edge_nodes: list[list[int]]
) -> torch.Tensor:
    """Whole-hyperedge peeling implementation of node hypercoreness."""
    num_nodes = len(node_edges)
    degree = [len(edges) for edges in node_edges]
    removed_node = [False] * num_nodes
    active_edge = [True] * len(edge_nodes)
    heap = [(degree[node], node) for node in range(num_nodes)]
    heapq.heapify(heap)
    core = [0] * num_nodes

    while heap:
        current, node = heapq.heappop(heap)
        if removed_node[node] or current != degree[node]:
            continue
        removed_node[node] = True
        core[node] = current
        for edge in node_edges[node]:
            if not active_edge[edge]:
                continue
            active_edge[edge] = False
            for neighbor in edge_nodes[edge]:
                if not removed_node[neighbor] and degree[neighbor] > current:
                    degree[neighbor] -= 1
                    heapq.heappush(heap, (degree[neighbor], neighbor))
    return torch.tensor(core, dtype=torch.float32)


def _m23_clustering(neighbors: list[set[int]]) -> torch.Tensor:
    values = torch.zeros(len(neighbors), dtype=torch.float32)
    for node, adjacent in enumerate(neighbors):
        degree = len(adjacent)
        if degree < 2:
            continue
        twice_triangles = sum(len(adjacent & neighbors[other]) for other in adjacent)
        values[node] = twice_triangles / (degree * (degree - 1))
    return values


def compute_raw_structural_features(
    incidence: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Compute ten label-free node properties from hypergraph incidence."""
    incidence = extract_v2e_incidence(incidence, num_nodes)
    node_edges, edge_nodes = _incidence_lists(incidence, num_nodes)
    neighbors = _neighbor_sets(edge_nodes, num_nodes)
    edge_sizes = torch.tensor([len(nodes) for nodes in edge_nodes], dtype=torch.float32)

    m1 = torch.tensor([len(edges) for edges in node_edges], dtype=torch.float32)
    m2 = torch.tensor([len(nodes) for nodes in neighbors], dtype=torch.float32)
    m10 = _m10_eigenvector(incidence, num_nodes, len(edge_nodes))
    m18 = _m18_hypercoreness(node_edges, edge_nodes)
    m23 = _m23_clustering(neighbors)

    size_mean = torch.zeros(num_nodes)
    size_std = torch.zeros(num_nodes)
    size_max = torch.zeros(num_nodes)
    diversity = torch.zeros(num_nodes)
    for node, edges in enumerate(node_edges):
        if not edges:
            continue
        sizes = edge_sizes[torch.tensor(edges, dtype=torch.long)]
        size_mean[node] = sizes.mean()
        size_std[node] = sizes.std(unbiased=False)
        size_max[node] = sizes.max()
        weights = (sizes - 1).clamp_min(0)
        if len(edges) > 1 and float(weights.sum().item()) > 0:
            proportions = weights / weights.sum()
            diversity[node] = (
                1.0 - proportions.square().sum()
            ) / (1.0 - 1.0 / len(edges))

    isolated = m1.eq(0).to(torch.float32)
    return torch.stack(
        (m1, m2, m10, m18, m23, size_mean, size_std, size_max, diversity, isolated),
        dim=1,
    )


def compute_raw_local_structural_features(
    incidence: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Compute only m1, m2 and incident-size moments used by local profiles.

    This deliberately skips eigenvector centrality, hypercoreness, and the
    triangle-like neighbor-set intersections needed by m23 clustering.
    """
    incidence = extract_v2e_incidence(incidence, num_nodes)
    node_edges, edge_nodes = _incidence_lists(incidence, num_nodes)
    neighbors = _neighbor_sets(edge_nodes, num_nodes)
    edge_sizes = torch.tensor([len(nodes) for nodes in edge_nodes], dtype=torch.float32)

    m1 = torch.tensor([len(edges) for edges in node_edges], dtype=torch.float32)
    m2 = torch.tensor([len(nodes) for nodes in neighbors], dtype=torch.float32)
    size_mean = torch.zeros(num_nodes)
    size_std = torch.zeros(num_nodes)
    size_max = torch.zeros(num_nodes)
    diversity = torch.zeros(num_nodes)
    for node, edges in enumerate(node_edges):
        if not edges:
            continue
        sizes = edge_sizes[torch.tensor(edges, dtype=torch.long)]
        size_mean[node] = sizes.mean()
        size_std[node] = sizes.std(unbiased=False)
        size_max[node] = sizes.max()
        weights = (sizes - 1).clamp_min(0)
        if len(edges) > 1 and float(weights.sum().item()) > 0:
            proportions = weights / weights.sum()
            diversity[node] = (
                1.0 - proportions.square().sum()
            ) / (1.0 - 1.0 / len(edges))
    return torch.stack((m1, m2, size_mean, size_std, size_max, diversity), dim=1)


def standardize_local_structural_features(raw: torch.Tensor) -> torch.Tensor:
    """Apply the full-profile transforms to the six local-profile columns."""
    if raw.ndim != 2 or raw.shape[1] != 6:
        raise ValueError(f"Expected [num_nodes, 6] local properties, got {tuple(raw.shape)}")
    values = raw.to(torch.float32).clone()
    for column in (0, 1, 2, 3, 4):
        values[:, column] = torch.log1p(values[:, column].clamp_min(0))
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (values - mean) / std


def standardize_structural_features(raw: torch.Tensor) -> torch.Tensor:
    """Log-transform heavy-tailed counts, then z-score each property."""
    values = raw.to(torch.float32).clone()
    for column in (0, 1, 3, 5, 6, 7):
        values[:, column] = torch.log1p(values[:, column].clamp_min(0))
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (values - mean) / std


def compute_structural_features(
    edge_index: torch.Tensor, num_nodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    incidence = extract_v2e_incidence(edge_index, num_nodes)
    raw = compute_raw_structural_features(incidence, num_nodes)
    return standardize_structural_features(raw), incidence


def select_structural_feature_profile(features: torch.Tensor, profile: str) -> torch.Tensor:
    """Return a named, non-empty column subset of standardized B1 features."""
    if features.ndim != 2 or features.shape[1] != len(STRUCTURAL_FEATURE_NAMES):
        raise ValueError(
            "Expected standardized structural features with shape "
            f"[num_nodes, {len(STRUCTURAL_FEATURE_NAMES)}], got {tuple(features.shape)}"
        )
    try:
        indices = STRUCTURAL_FEATURE_PROFILES[profile]
    except KeyError as exc:
        raise ValueError(
            f"Unknown structural feature profile {profile!r}; "
            f"choose from {tuple(STRUCTURAL_FEATURE_PROFILES)}"
        ) from exc
    return features[:, list(indices)]


def structural_feature_names_for_profile(profile: str) -> tuple[str, ...]:
    """Return ordered B1 property names for a named feature profile."""
    try:
        return tuple(STRUCTURAL_FEATURE_NAMES[index] for index in STRUCTURAL_FEATURE_PROFILES[profile])
    except KeyError as exc:
        raise ValueError(
            f"Unknown structural feature profile {profile!r}; "
            f"choose from {tuple(STRUCTURAL_FEATURE_PROFILES)}"
        ) from exc


def structural_profile_dimension(profile: str) -> int:
    """Return the column count used by a named B1 profile."""
    return len(structural_feature_names_for_profile(profile))


def resolve_role_answer_file(dataset: str, explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path.resolve()
        candidate = response_dir("text_free", dataset) / path.name
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Role answer file not found: {explicit}")

    candidates = [
        path for path in sorted(response_dir("text_free", dataset).glob("answer_*_json.csv"))
        if not path.name.startswith("old_")
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one current text_free answer file for {dataset}, "
            f"found {[path.name for path in candidates]}; pass --control_answer_file."
        )
    return candidates[0].resolve()


def load_role_one_hot(answer_file: str | Path, expected_rows: int) -> torch.Tensor:
    path = Path(answer_file)
    rows = torch.zeros((expected_rows, len(ROLE_NAMES)), dtype=torch.float32)
    role_index = {role: idx for idx, role in enumerate(ROLE_NAMES)}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not {"node_idx", "answer"}.issubset(reader.fieldnames):
            raise ValueError(f"Missing node_idx/answer columns in {path}")
        seen = 0
        for expected_idx, row in enumerate(reader):
            if expected_idx >= expected_rows:
                raise ValueError(f"Too many answer rows in {path}")
            actual_idx = int(row["node_idx"])
            if actual_idx != expected_idx:
                raise ValueError(
                    f"node_idx must be ordered 0..{expected_rows - 1}; "
                    f"found {actual_idx} at row {expected_idx}"
                )
            payload = json.loads(row["answer"])
            role = str(payload.get("structural_role", "")).strip().casefold()
            if role not in role_index:
                raise ValueError(f"Unknown structural_role={role!r} at row {expected_idx}")
            rows[expected_idx, role_index[role]] = 1.0
            seen += 1
    if seen != expected_rows:
        raise ValueError(f"Expected {expected_rows} answer rows, found {seen} in {path}")
    return rows


def transform_llm_features(
    embedding: torch.Tensor,
    control: str,
    *,
    remove_top: int = 3,
    output_dim: int = 64,
    seed: int = 0,
) -> torch.Tensor:
    x = embedding.detach().cpu().to(torch.float32)
    if control == "a0_raw":
        return x
    if control == "a1_center":
        return x - x.mean(dim=0, keepdim=True)
    if control == "c0_shuffle":
        generator = torch.Generator().manual_seed(seed)
        return x[torch.randperm(x.shape[0], generator=generator)]
    if control == "c1_random":
        generator = torch.Generator().manual_seed(seed)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        return torch.randn(x.shape, generator=generator) * std + mean
    if control != "a2_abtt":
        raise ValueError(f"Unsupported LLM control: {control}")

    centered = x - x.mean(dim=0, keepdim=True)
    if remove_top < 0:
        raise ValueError("remove_top must be non-negative")
    max_dim = min(centered.shape)
    keep_dim = min(output_dim, max_dim - remove_top)
    if keep_dim <= 0:
        raise ValueError(
            f"ABTT requires remove_top + output_dim <= rank bound; "
            f"got remove_top={remove_top}, output_dim={output_dim}, shape={tuple(x.shape)}"
        )
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    _, eigenvectors = torch.linalg.eigh(covariance)
    basis = eigenvectors[:, -(remove_top + keep_dim) :]
    basis = basis[:, :keep_dim]
    return centered @ basis


def row_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(p=2, dim=1, keepdim=True).clamp_min(eps)


def fuse_control_features(
    original: torch.Tensor, addition: torch.Tensor, *, alpha: float
) -> torch.Tensor:
    if original.shape[0] != addition.shape[0]:
        raise ValueError(
            f"Feature row mismatch: original={original.shape[0]}, addition={addition.shape[0]}"
        )
    return torch.cat(
        (row_l2_normalize(original.float()), alpha * row_l2_normalize(addition.float())),
        dim=1,
    )
