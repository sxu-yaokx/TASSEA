"""Unified label-free Structure-to-Prototype-to-LLM-to-Node pipeline.

The module deliberately separates the paid and non-paid phases:

``prepare``
    Load one immutable hypergraph input, remove size-one message-passing
    self-loops, compute label-free local properties, form deterministic
    prototypes, write prompts, and materialize zero-API controls.
``query``
    Query one prompt per prototype. This step requires ``--allow-api`` and an
    explicit request budget; it is never reached by ``prepare`` or ``audit``.
``encode``
    Validate class-free JSON answers, encode the K answers, and expand the
    resulting codebook to N node rows through the frozen assignment.

No function in this module reads node labels or split masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from llmHG.encode_text import build_encoder
from llmHG.generate_questions import load_hypergraph_bundle
from llmHG.prompts import CLASSES, get_prompt_spec, normalize_dataset


SCHEMA_VERSION = 1
DEFAULT_API_CALLS = 16
MAX_API_CALLS_PER_DATASET = 32
REQUIRED_ANSWER_KEYS = (
    "structural_role",
    "incident_hyperedge_pattern",
    "neighborhood_density",
    "feature_similarity_profile",
    "uncertainty",
    "summary",
)
LOCAL_PROPERTY_NAMES = (
    "incident_hyperedge_degree",
    "cooccurrence_neighbor_count",
    "incident_hyperedge_size_mean",
    "incident_hyperedge_size_std",
    "incident_hyperedge_size_max",
    "incident_hyperedge_participation_diversity",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _canonical_incidence(
    pairs: Iterable[tuple[int, int]], num_nodes: int
) -> torch.Tensor:
    """Deduplicate/remap incidences and remove size-one hyperedges.

    Python tuple ordering is used intentionally. It avoids the nondeterministic
    ``torch.sort/unique`` behavior observed on the project's Windows runtime.
    """
    unique = sorted(
        {
            (int(node), int(edge))
            for node, edge in pairs
            if 0 <= int(node) < num_nodes and int(edge) >= 0
        },
        key=lambda pair: (pair[1], pair[0]),
    )
    if not unique:
        raise ValueError("No valid node-to-hyperedge incidences were found")
    edge_sizes: dict[int, int] = {}
    for _, edge in unique:
        edge_sizes[edge] = edge_sizes.get(edge, 0) + 1
    retained_edges = sorted(edge for edge, size in edge_sizes.items() if size >= 2)
    edge_map = {edge: index for index, edge in enumerate(retained_edges)}
    retained = [
        (node, edge_map[edge])
        for node, edge in unique
        if edge in edge_map
    ]
    if not retained:
        raise ValueError("No nontrivial (size>=2) hyperedges remain")
    return torch.tensor(retained, dtype=torch.long).t().contiguous()


def incidence_from_edge_index(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Extract V2E pairs from zero-based V2E or bipartite edge tensors."""
    values = torch.as_tensor(edge_index, dtype=torch.long).detach().cpu()
    if values.ndim != 2 or values.shape[0] != 2:
        raise ValueError(f"Expected edge_index [2,I], got {tuple(values.shape)}")
    first = values[0].tolist()
    second = values[1].tolist()
    first_all_nodes = all(0 <= int(node) < num_nodes for node in first)
    pairs: list[tuple[int, int]] = []
    for node, edge in zip(first, second):
        node_i, edge_i = int(node), int(edge)
        if not 0 <= node_i < num_nodes:
            continue
        if first_all_nodes:
            if edge_i >= 0:
                pairs.append((node_i, edge_i))
        elif edge_i >= num_nodes:
            pairs.append((node_i, edge_i - num_nodes))
    return _canonical_incidence(pairs, num_nodes)


def incidence_from_hypergraph(
    hypergraph: Mapping[Any, Iterable[int]], num_nodes: int
) -> torch.Tensor:
    pairs = (
        (int(node), edge_index)
        for edge_index, nodes in enumerate(hypergraph.values())
        for node in nodes
    )
    return _canonical_incidence(pairs, num_nodes)


def load_method_input(
    dataset: str, snapshot: Path | None
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load only X/H and provenance; labels and split masks are never accessed."""
    if snapshot is not None:
        path = snapshot.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset snapshot not found: {path}")
        payload = _torch_load(path)
        if isinstance(payload, tuple) and payload and hasattr(payload[0], "x"):
            # PyG InMemoryDataset caches are commonly ``(Data, slices)``.
            # Access only x/edge_index; y is intentionally ignored.
            source = payload[0]
            x_value = source.x
            edge_value = source.edge_index
            source_kind = "pyg_processed_cache"
        elif isinstance(payload, Mapping) and "x" in payload and "hyperedge_index" in payload:
            x_value = payload["x"]
            edge_value = payload["hyperedge_index"]
            source_kind = "processed_snapshot"
        else:
            raise ValueError(
                "Snapshot must be a mapping with x/hyperedge_index or a PyG (Data, slices) cache"
            )
        x = torch.as_tensor(x_value, dtype=torch.float32).detach().cpu()
        incidence = incidence_from_edge_index(edge_value, len(x))
        provenance = {
            "kind": source_kind,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    else:
        bundle = load_hypergraph_bundle(dataset)
        x = torch.as_tensor(bundle["features"], dtype=torch.float32).detach().cpu()
        incidence = incidence_from_hypergraph(bundle["hypergraph"], len(x))
        provenance = {
            "kind": "registered_dataset_loader",
            "data_dir": str(bundle["data_dir"]),
        }
    if x.ndim != 2 or len(x) < 2:
        raise ValueError(f"Expected node feature matrix [N,D], got {tuple(x.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Node features contain NaN or Inf")
    provenance["feature_sha256"] = tensor_sha256(x)
    provenance["incidence_sha256"] = tensor_sha256(incidence)
    return x, incidence, provenance


def compute_local_properties(incidence: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Compute the scalable six-property profile used across all 14 datasets."""
    num_edges = int(incidence[1].max().item()) + 1
    node_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    edge_nodes: list[list[int]] = [[] for _ in range(num_edges)]
    for node, edge in incidence.t().tolist():
        node_edges[node].append(edge)
        edge_nodes[edge].append(node)
    edge_sizes = np.asarray([len(nodes) for nodes in edge_nodes], dtype=np.float64)
    neighbors = [set() for _ in range(num_nodes)]
    for nodes in edge_nodes:
        members = list(dict.fromkeys(nodes))
        for node in members:
            neighbors[node].update(members)
            neighbors[node].discard(node)

    raw = np.zeros((num_nodes, len(LOCAL_PROPERTY_NAMES)), dtype=np.float32)
    for node, edges in enumerate(node_edges):
        raw[node, 0] = len(edges)
        raw[node, 1] = len(neighbors[node])
        if not edges:
            continue
        sizes = edge_sizes[np.asarray(edges, dtype=np.int64)]
        raw[node, 2] = float(sizes.mean())
        raw[node, 3] = float(sizes.std(ddof=0))
        raw[node, 4] = float(sizes.max())
        weights = np.maximum(sizes - 1.0, 0.0)
        if len(edges) > 1 and float(weights.sum()) > 0:
            proportions = weights / weights.sum()
            raw[node, 5] = float(
                (1.0 - np.square(proportions).sum()) / (1.0 - 1.0 / len(edges))
            )
    result = torch.from_numpy(raw)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("Structural property computation produced NaN or Inf")
    return result


def standardize_properties(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = raw.to(torch.float32).clone()
    values[:, :5] = torch.log1p(values[:, :5].clamp_min(0))
    std = values.std(dim=0, unbiased=False)
    active = std > 1e-6
    if not bool(active.any()):
        raise ValueError("Every structural property is constant")
    selected = values[:, active]
    selected = (selected - selected.mean(dim=0)) / selected.std(
        dim=0, unbiased=False
    ).clamp_min(1e-6)
    return selected, active


def rank_standardize(features: torch.Tensor) -> torch.Tensor:
    """Average-rank each column to compress heavy tails while preserving ties."""
    array = features.detach().cpu().numpy()
    ranked = np.column_stack(
        [pd.Series(array[:, column]).rank(method="average").to_numpy() for column in range(array.shape[1])]
    ).astype(np.float64, copy=False)
    ranked -= ranked.mean(axis=0, keepdims=True)
    ranked /= np.maximum(ranked.std(axis=0, keepdims=True), 1e-12)
    return torch.from_numpy(ranked.astype(np.float32))


def stable_kmeans(
    features: torch.Tensor, k: int, *, iterations: int = 100
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU float64 K-means with explicit deterministic initialization/ties."""
    values = np.ascontiguousarray(features.detach().cpu().numpy(), dtype=np.float64)
    if values.ndim != 2 or not 1 <= k <= len(values) or iterations <= 0:
        raise ValueError(f"Invalid k={k}/iterations={iterations} for {values.shape}")
    centers = [values[0].copy()]
    nearest = np.sum((values - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        centers.append(values[int(np.argmax(nearest))].copy())
        nearest = np.minimum(nearest, np.sum((values - centers[-1]) ** 2, axis=1))
    centroids = np.stack(centers)
    assignments = np.full(len(values), -1, dtype=np.int64)
    for _ in range(iterations):
        distances = np.sum((values[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        updated = np.argmin(distances, axis=1)
        next_centroids = centroids.copy()
        for cluster in range(k):
            members = values[updated == cluster]
            if len(members):
                next_centroids[cluster] = members.mean(axis=0)
        converged = np.array_equal(assignments, updated)
        assignments, centroids = updated, next_centroids
        if converged:
            break
    return torch.from_numpy(assignments), torch.from_numpy(centroids.astype(np.float32))


def balanced_rank_codebook(
    features: torch.Tensor, k: int, *, iterations: int = 100
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic capacity-balanced clustering for tie-heavy datasets."""
    ranked = rank_standardize(features)
    values = np.ascontiguousarray(ranked.numpy(), dtype=np.float64)
    _, initial = stable_kmeans(ranked, k, iterations=iterations)
    centroids = np.ascontiguousarray(initial.numpy(), dtype=np.float64)
    capacities = np.full(k, len(values) // k, dtype=np.int64)
    capacities[: len(values) % k] += 1
    previous = np.full(len(values), -1, dtype=np.int64)
    for _ in range(iterations):
        distances = np.sum((values[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        preferences = np.argsort(distances, axis=1, kind="stable")
        best = distances[np.arange(len(values)), preferences[:, 0]]
        second = (
            distances[np.arange(len(values)), preferences[:, 1]]
            if k > 1
            else np.full(len(values), np.inf)
        )
        node_order = np.lexsort((np.arange(len(values), dtype=np.int64), -(second - best)))
        remaining = capacities.copy()
        assignments = np.full(len(values), -1, dtype=np.int64)
        for node in node_order:
            for cluster in preferences[node]:
                if remaining[cluster] > 0:
                    assignments[node] = cluster
                    remaining[cluster] -= 1
                    break
        if bool((assignments < 0).any()) or int(remaining.sum()) != 0:
            raise RuntimeError("Balanced codebook failed to assign every node")
        centroids = np.stack(
            [values[assignments == cluster].mean(axis=0) for cluster in range(k)]
        )
        converged = np.array_equal(assignments, previous)
        previous = assignments
        if converged:
            break
    return torch.from_numpy(previous.copy()), torch.from_numpy(centroids.astype(np.float32))


def occupancy_summary(assignments: torch.Tensor, k: int) -> dict[str, Any]:
    counts = np.bincount(assignments.numpy(), minlength=k)
    return {
        "empty": int((counts == 0).sum()),
        "singleton": int((counts == 1).sum()),
        "singleton_fraction": float((counts == 1).mean()),
        "lt5": int((counts < 5).sum()),
        "lt5_fraction": float((counts < 5).mean()),
        "min": int(counts.min()),
        "median": float(np.median(counts)),
        "max": int(counts.max()),
        "cluster_sizes": counts.tolist(),
    }


def _paths(output_dir: Path) -> dict[str, Path]:
    return {
        "questions": output_dir / "prototype_questions.csv",
        "answers": output_dir / "prototype_answers.tsv",
        "assignments": output_dir / "prototype_assignments.csv",
        "centroids": output_dir / "prototype_centroids.pt",
        "manifest": output_dir / "prototype_manifest.json",
        "direct": output_dir / "direct_structural.pt",
        "nonllm": output_dir / "nonllm_centroid.pt",
        "identity": output_dir / "prototype_identity.pt",
        "llm_prototypes": output_dir / "llm_prototypes.pt",
        "llm_nodes": output_dir / "prototype_llm_nodes.pt",
        "shuffled": output_dir / "prototype_llm_shuffled.pt",
        "random": output_dir / "prototype_llm_random_matched.pt",
    }


def _has_completed_answers(path: Path) -> bool:
    if not path.is_file():
        return False
    frame = pd.read_csv(path, sep="\t")
    if "answer" not in frame:
        return False
    values = frame["answer"].fillna("").astype(str).str.strip()
    return bool(((values != "") & values.str.casefold().ne("error")).any())


def _prototype_prompt(
    *, dataset: str, prototype: int, count: int, num_nodes: int,
    num_edges: int, raw_means: Sequence[float], z_means: Sequence[float]
) -> str:
    spec = get_prompt_spec(dataset)
    observations = "; ".join(
        f"{name}: raw_mean={raw:.6g}, dataset_z_mean={z:.6g}"
        for name, raw, z in zip(LOCAL_PROPERTY_NAMES, raw_means, z_means, strict=True)
    )
    return (
        f"Analyze one label-free structural prototype in a {spec.graph_type}. "
        f"Nodes are {spec.node_type}s and stored high-order groups are {spec.hyperedge_type}s. "
        f"The processed hypergraph has {num_nodes} nodes and {num_edges} non-singleton groups. "
        f"Prototype {prototype} contains {count} nodes ({count / num_nodes:.3%}). "
        f"Its label-free local statistics are: {observations}. "
        "Singleton cache/self-loop groups were removed. Positive dataset_z_mean means above "
        "the dataset average and negative means below it. Do not infer or predict any class, "
        "label name, identity, demographic attribute, or external fact. Describe only the "
        "supplied high-order structural pattern and its uncertainty. Return only valid JSON "
        "with exactly these keys: "
        '{"structural_role":"short label-free role",'
        '"incident_hyperedge_pattern":"short description",'
        '"neighborhood_density":"short description",'
        '"feature_similarity_profile":"not observed from these statistics",'
        '"uncertainty":"short limitation",'
        '"summary":"one concise structural summary"}.'
    )


def _padded_block(values: torch.Tensor, dim: int) -> torch.Tensor:
    if values.ndim != 2 or values.shape[1] > dim:
        raise ValueError(f"Cannot fit {tuple(values.shape)} into width {dim}")
    result = torch.zeros((values.shape[0], dim), dtype=torch.float32)
    result[:, : values.shape[1]] = values.to(torch.float32)
    return result


def _write_tensor(path: Path, value: torch.Tensor, metadata: Mapping[str, Any]) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Refusing to write non-finite tensor: {path}")
    torch.save(value.detach().cpu().to(torch.float32), path)
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    sidecar.write_text(
        json.dumps(
            {**metadata, "shape": list(value.shape), "sha256": sha256_file(path)},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


def prepare(args: argparse.Namespace) -> dict[str, Path]:
    dataset = normalize_dataset(args.dataset)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(output_dir)
    if _has_completed_answers(paths["answers"]):
        raise RuntimeError(
            f"Refusing to overwrite non-error API answers: {paths['answers']}"
        )
    x, incidence, provenance = load_method_input(dataset, args.snapshot)
    raw = compute_local_properties(incidence, len(x))
    standardized, active = standardize_properties(raw)
    clustering_input = rank_standardize(standardized)
    if args.prototype_method == "kmeans":
        assignments, _ = stable_kmeans(
            clustering_input, args.num_prototypes, iterations=args.iterations
        )
    else:
        assignments, _ = balanced_rank_codebook(
            standardized, args.num_prototypes, iterations=args.iterations
        )
    assignments = assignments.to(torch.long)
    occupancy = occupancy_summary(assignments, args.num_prototypes)
    if (
        occupancy["empty"]
        or occupancy["singleton_fraction"] > args.max_singleton_fraction
        or occupancy["lt5_fraction"] > args.max_lt5_fraction
    ):
        raise RuntimeError(
            f"K={args.num_prototypes} fails the predeclared occupancy gate: {occupancy}"
        )

    active_indices = torch.nonzero(active, as_tuple=False).flatten().tolist()
    active_names = [LOCAL_PROPERTY_NAMES[index] for index in active_indices]
    standardized_centroids = torch.stack(
        [standardized[assignments == cluster].mean(dim=0) for cluster in range(args.num_prototypes)]
    )
    raw_centroids = torch.stack(
        [raw[assignments == cluster].mean(dim=0) for cluster in range(args.num_prototypes)]
    )
    full_z_means = torch.zeros((args.num_prototypes, len(LOCAL_PROPERTY_NAMES)))
    full_z_means[:, active] = standardized_centroids

    rows = []
    for prototype in range(args.num_prototypes):
        count = int(assignments.eq(prototype).sum().item())
        rows.append(
            {
                "question": _prototype_prompt(
                    dataset=dataset,
                    prototype=prototype,
                    count=count,
                    num_nodes=len(x),
                    num_edges=int(incidence[1].max().item()) + 1,
                    raw_means=raw_centroids[prototype].tolist(),
                    z_means=full_z_means[prototype].tolist(),
                ),
                "node_idx": prototype,
            }
        )
    pd.DataFrame(rows, columns=["question", "node_idx"]).to_csv(
        paths["questions"], index=False
    )
    pd.DataFrame(
        {"node_idx": range(args.num_prototypes), "answer": ["Error"] * args.num_prototypes}
    ).to_csv(paths["answers"], sep="\t", index=False)
    pd.DataFrame(
        {"node_idx": range(len(assignments)), "prototype_id": assignments.numpy()}
    ).to_csv(paths["assignments"], index=False)
    torch.save(
        {
            "raw": raw_centroids,
            "standardized_active": standardized_centroids,
            "active_property_indices": active_indices,
        },
        paths["centroids"],
    )

    direct = _padded_block(standardized, args.dim)
    nonllm = _padded_block(standardized_centroids[assignments], args.dim)
    if args.num_prototypes > args.dim:
        raise ValueError("--dim must be at least --num-prototypes for prototype-ID control")
    identity = torch.zeros((len(x), args.dim), dtype=torch.float32)
    identity[torch.arange(len(x)), assignments] = 1.0
    common = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "num_nodes": len(x),
        "num_prototypes": args.num_prototypes,
        "assignment_sha256": tensor_sha256(assignments),
        "uses_labels": False,
        "uses_splits": False,
    }
    _write_tensor(paths["direct"], direct, {**common, "arm": "direct_structural"})
    _write_tensor(paths["nonllm"], nonllm, {**common, "arm": "nonllm_centroid"})
    _write_tensor(paths["identity"], identity, {**common, "arm": "prototype_identity"})

    manifest = {
        **common,
        "method": "Structure-to-Prototype-to-LLM-to-Node",
        "profile": "scalable_local_six",
        "property_names": list(LOCAL_PROPERTY_NAMES),
        "active_property_names": active_names,
        "constant_property_names": [
            name for index, name in enumerate(LOCAL_PROPERTY_NAMES) if not bool(active[index])
        ],
        "prototype_method": args.prototype_method,
        "iterations": args.iterations,
        "occupancy_gate": {
            "max_singleton_fraction": args.max_singleton_fraction,
            "max_lt5_fraction": args.max_lt5_fraction,
        },
        "occupancy": occupancy,
        "input": provenance,
        "num_nontrivial_hyperedges": int(incidence[1].max().item()) + 1,
        "num_nontrivial_incidences": int(incidence.shape[1]),
        "raw_property_sha256": tensor_sha256(raw),
        "standardized_property_sha256": tensor_sha256(standardized),
        "question_file": str(paths["questions"]),
        "question_sha256": sha256_file(paths["questions"]),
        "answer_file": str(paths["answers"]),
        "answer_sha256": sha256_file(paths["answers"]),
        "assignments_file": str(paths["assignments"]),
        "assignments_file_sha256": sha256_file(paths["assignments"]),
        "prompt_uses_class_names": False,
        "prompt_uses_labels": False,
        "new_api_calls": 0,
    }
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    audit(args, require_answers=False)
    print(
        f"[prototype] prepared dataset={dataset}, N={len(x)}, "
        f"K={args.num_prototypes}, occupancy={occupancy}",
        flush=True,
    )
    return paths


def _load_manifest(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    paths = _paths(args.output_dir.expanduser().resolve())
    if not paths["manifest"].is_file():
        raise FileNotFoundError(f"Run prepare first: {paths['manifest']}")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    checks = {
        "question_sha256": sha256_file(paths["questions"]),
        "assignments_file_sha256": sha256_file(paths["assignments"]),
    }
    mismatch = {
        key: {"expected": manifest.get(key), "actual": value}
        for key, value in checks.items()
        if manifest.get(key) != value
    }
    if mismatch:
        raise RuntimeError(f"Prototype provenance mismatch: {mismatch}")
    return manifest, paths


def _validate_answers(
    path: Path, expected: int, dataset: str
) -> tuple[list[str], dict[str, Any]]:
    frame = pd.read_csv(path, sep="\t")
    if list(frame.columns) != ["node_idx", "answer"] or len(frame) != expected:
        raise ValueError(f"Invalid prototype answer table: {path}")
    ids = pd.to_numeric(frame["node_idx"], errors="raise").astype(np.int64).to_numpy()
    if not np.array_equal(ids, np.arange(expected, dtype=np.int64)):
        raise ValueError("Prototype answers must be ordered 0..K-1")
    known_classes = tuple(str(item).casefold() for item in CLASSES.get(dataset, ()))
    canonical: list[str] = []
    class_hits: list[dict[str, Any]] = []
    for row, answer in enumerate(frame["answer"].fillna("").astype(str)):
        if not answer.strip() or answer.strip().casefold() == "error":
            raise ValueError(f"Missing prototype answer at row {row}")
        try:
            payload = json.loads(answer)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON answer at prototype {row}: {exc}") from exc
        if not isinstance(payload, dict) or set(payload) != set(REQUIRED_ANSWER_KEYS):
            raise ValueError(
                f"Prototype {row} must contain exactly {REQUIRED_ANSWER_KEYS}"
            )
        lowered = json.dumps(payload, ensure_ascii=False).casefold()
        hits = [name for name in known_classes if name and name in lowered]
        if hits:
            class_hits.append({"prototype": row, "class_names": hits})
        canonical.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    if class_hits:
        raise ValueError(f"Class-name leakage audit failed: {class_hits}")
    return canonical, {
        "rows": expected,
        "required_keys": list(REQUIRED_ANSWER_KEYS),
        "known_class_names_checked": list(CLASSES.get(dataset, ())),
        "class_name_hits": class_hits,
        "status": "pass",
    }


def audit(args: argparse.Namespace, *, require_answers: bool = True) -> dict[str, Any]:
    manifest, paths = _load_manifest(args)
    questions = pd.read_csv(paths["questions"])
    assignments = pd.read_csv(paths["assignments"])
    k = int(manifest["num_prototypes"])
    n = int(manifest["num_nodes"])
    if list(questions.columns) != ["question", "node_idx"] or len(questions) != k:
        raise ValueError("Question table schema/row count mismatch")
    if list(assignments.columns) != ["node_idx", "prototype_id"] or len(assignments) != n:
        raise ValueError("Assignment table schema/row count mismatch")
    if not np.array_equal(assignments["node_idx"].to_numpy(), np.arange(n)):
        raise ValueError("Assignments must be ordered by node_idx")
    prototype_ids = assignments["prototype_id"].to_numpy(dtype=np.int64)
    if prototype_ids.min() != 0 or prototype_ids.max() != k - 1:
        raise ValueError("Assignments do not cover the declared prototype range")
    question_text = "\n".join(questions["question"].astype(str)).casefold()
    prompt_hits = [name for name in CLASSES.get(manifest["dataset"], ()) if name.casefold() in question_text]
    if prompt_hits:
        raise ValueError(f"Class names found in prototype prompts: {prompt_hits}")
    answer_audit: dict[str, Any] | None = None
    if require_answers:
        _, answer_audit = _validate_answers(paths["answers"], k, manifest["dataset"])
    report = {
        "status": "pass",
        "dataset": manifest["dataset"],
        "num_nodes": n,
        "num_prototypes": k,
        "prompt_class_name_hits": prompt_hits,
        "answer_audit": answer_audit,
        "uses_labels": False,
        "uses_splits": False,
    }
    audit_path = paths["manifest"].with_name("prototype_audit.json")
    audit_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def query(args: argparse.Namespace) -> None:
    if not args.allow_api:
        raise RuntimeError("Paid API is disabled; pass --allow-api explicitly")
    manifest, paths = _load_manifest(args)
    frame = pd.read_csv(paths["answers"], sep="\t")
    completed = int(
        ((frame["answer"].fillna("").astype(str).str.strip() != "")
         & frame["answer"].fillna("").astype(str).str.strip().str.casefold().ne("error")).sum()
    )
    remaining = int(manifest["num_prototypes"]) - completed
    attempted_total = int(manifest.get("new_api_calls", 0))
    hard_budget_remaining = MAX_API_CALLS_PER_DATASET - attempted_total
    if remaining > 0 and hard_budget_remaining <= 0:
        raise RuntimeError(
            f"Per-dataset API hard limit ({MAX_API_CALLS_PER_DATASET}) is exhausted; "
            f"{remaining} prototype answers are still pending"
        )
    budget = min(args.max_api_calls, remaining, hard_budget_remaining)
    if budget <= 0:
        _validate_answers(paths["answers"], int(manifest["num_prototypes"]), manifest["dataset"])
        print("[prototype] all answers already cached; no API call made")
        return
    command = [
        sys.executable,
        "-m",
        "llmHG.query_llms",
        "--dataset",
        manifest["dataset"],
        "--setting",
        "text_free",
        "--model",
        args.model,
        "--question_file",
        str(paths["questions"]),
        "--answer_file",
        str(paths["answers"]),
        "--workers",
        str(args.workers),
        "--limit",
        str(budget),
    ]
    if args.dashscope:
        command.append("--dashscope")
    print("[prototype] " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
    updated = pd.read_csv(paths["answers"], sep="\t")
    updated_completed = int(
        ((updated["answer"].fillna("").astype(str).str.strip() != "")
         & updated["answer"].fillna("").astype(str).str.strip().str.casefold().ne("error")).sum()
    )
    # ``query_llms --limit`` counts attempted requests, including failed
    # responses. Record that cost-bearing upper-bound rather than counting
    # only newly successful answers.
    successful_delta = max(updated_completed - completed, 0)
    manifest["new_api_calls"] = attempted_total + budget
    manifest["api_default_calls"] = DEFAULT_API_CALLS
    manifest["api_hard_limit_per_dataset"] = MAX_API_CALLS_PER_DATASET
    manifest["successful_answers_delta_last_query"] = successful_delta
    manifest["attempted_api_calls_last_query"] = budget
    manifest["answer_sha256"] = sha256_file(paths["answers"])
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if updated_completed == int(manifest["num_prototypes"]):
        audit(args, require_answers=True)


def encode(args: argparse.Namespace) -> dict[str, Path]:
    manifest, paths = _load_manifest(args)
    k = int(manifest["num_prototypes"])
    texts, answer_audit = _validate_answers(paths["answers"], k, manifest["dataset"])
    assignments_frame = pd.read_csv(paths["assignments"])
    assignments = torch.as_tensor(
        assignments_frame["prototype_id"].to_numpy(), dtype=torch.long
    )
    encoder = build_encoder(args)
    prototypes = encoder(texts).detach().cpu().to(torch.float32)
    if prototypes.shape != (k, args.dim) or not bool(torch.isfinite(prototypes).all()):
        raise RuntimeError(f"Unexpected prototype embedding shape: {tuple(prototypes.shape)}")
    prototypes = prototypes / prototypes.norm(dim=1, keepdim=True).clamp_min(1e-12)
    node_embeddings = prototypes[assignments]
    permutation = torch.roll(torch.arange(k), shifts=1)
    shuffled = prototypes[permutation[assignments]]
    generator = torch.Generator().manual_seed(args.control_seed)
    mean = node_embeddings.mean(dim=0, keepdim=True)
    std = node_embeddings.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    random_matched = torch.randn(node_embeddings.shape, generator=generator) * std + mean
    common = {
        "schema_version": SCHEMA_VERSION,
        "dataset": manifest["dataset"],
        "num_nodes": manifest["num_nodes"],
        "num_prototypes": k,
        "assignment_sha256": manifest["assignment_sha256"],
        "answer_sha256": sha256_file(paths["answers"]),
        "encoder": args.enc_model,
        "dim": args.dim,
        "answer_audit": answer_audit,
        "uses_labels": False,
        "uses_splits": False,
    }
    _write_tensor(paths["llm_prototypes"], prototypes, {**common, "arm": "prototype_codebook"})
    _write_tensor(paths["llm_nodes"], node_embeddings, {**common, "arm": "prototype_llm"})
    _write_tensor(
        paths["shuffled"],
        shuffled,
        {
            **common,
            "arm": "shuffled_prototype_assignment",
            "permutation": permutation.tolist(),
            "fixed_points": int((permutation == torch.arange(k)).sum().item()),
        },
    )
    _write_tensor(
        paths["random"], random_matched, {**common, "arm": "random_matched", "seed": args.control_seed}
    )
    manifest["answer_sha256"] = sha256_file(paths["answers"])
    manifest["encoder"] = args.enc_model
    manifest["embedding_dim"] = args.dim
    manifest["prototype_embedding_sha256"] = sha256_file(paths["llm_prototypes"])
    manifest["node_embedding_sha256"] = sha256_file(paths["llm_nodes"])
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    audit(args, require_answers=True)
    print(
        f"[prototype] encoded K={k} answers and expanded to N={len(assignments)} nodes",
        flush=True,
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified label-free Structure-to-Prototype-to-LLM-to-Node pipeline"
    )
    parser.add_argument("--step", choices=["prepare", "audit", "query", "encode"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-prototypes", type=int, default=16)
    parser.add_argument("--prototype-method", choices=["kmeans", "balanced_rank"], default="kmeans")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-singleton-fraction", type=float, default=0.10)
    parser.add_argument("--max-lt5-fraction", type=float, default=0.10)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--model", default="qwen3.6-plus")
    parser.add_argument(
        "--enc-model",
        choices=["albert", "roberta", "minilm", "mpnet", "qwen3", "openai-3-large", "jina-v3"],
        default="qwen3",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--openai-api-key", default=None)
    parser.add_argument("--control-seed", type=int, default=0)
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=DEFAULT_API_CALLS,
        help=(
            f"Attempt budget for this invocation (default: {DEFAULT_API_CALLS}; "
            f"per-dataset cumulative hard limit: {MAX_API_CALLS_PER_DATASET})."
        ),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dashscope", action="store_true")
    args = parser.parse_args()
    args.dataset = normalize_dataset(args.dataset)
    if args.num_prototypes <= 0 or args.iterations <= 0 or args.dim <= 0:
        parser.error("prototype count, iterations, and dim must be positive")
    if not 0 <= args.max_singleton_fraction <= 1 or not 0 <= args.max_lt5_fraction <= 1:
        parser.error("occupancy fractions must be in [0,1]")
    if not 0 <= args.max_api_calls <= MAX_API_CALLS_PER_DATASET or args.workers <= 0:
        parser.error(
            f"API budget must be in [0,{MAX_API_CALLS_PER_DATASET}] and workers must be positive"
        )
    return args


def main() -> None:
    args = parse_args()
    if args.step == "prepare":
        prepare(args)
    elif args.step == "audit":
        report = audit(args, require_answers=False)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.step == "query":
        query(args)
    elif args.step == "encode":
        encode(args)


if __name__ == "__main__":
    main()
