# -*- coding: utf-8 -*-
"""
Run DHG-Bench downstream tasks with an optional llmHG node embedding input.

This file mirrors ``dhgbench/main.py`` and keeps the original DHG-Bench flow
unchanged unless ``--use_emb_data`` is passed.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dhgbench"))

from lib_dataset.data_base import HyperDataset
from lib_dataset.data_perturbation import perturbation
from lib_dataset.preprocessing import data_processing
from lib_models.HNN.preprocessing import algo_preprocessing
from lib_utils.exp_agent import ExpAgent
from lib_utils.experiment_recorder import sha256_file
from lib_utils.utils import fix_seed
from parameter_parser import method_config, parameter_parser, set_task_args

from llmHG.loader import load_emb_data_file, parse_emb_filename, resolve_emb_data_path
from llmHG.paths import response_dir
from llmHG.zero_api_controls import (
    CONTROL_CHOICES,
    STRUCTURAL_FEATURE_PROFILES,
    compute_structural_features,
    extract_nontrivial_v2e_incidence,
    extract_v2e_incidence,
    fuse_control_features,
    load_role_one_hot,
    resolve_role_answer_file,
    select_structural_feature_profile,
    structural_feature_names_for_profile,
    structural_profile_dimension,
    structural_group_masks,
    transform_llm_features,
)

DEFAULT_TEXT_FREE_EMB_ALPHA = 0.5

def _tensor_stats(name: str, tensor: torch.Tensor | None, *, max_feat: int = 8) -> list[str]:
    """Return brief lines describing a tensor's format and a small content sample."""
    if tensor is None:
        return [f"  {name}: None"]

    lines = [
        f"  {name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}",
    ]
    if tensor.numel() == 0:
        lines.append(f"    sample: <empty>")
        return lines

    flat = tensor.detach().cpu()
    if flat.dtype.is_floating_point:
        lines.append(
            f"    stats: min={flat.min().item():.4f}, max={flat.max().item():.4f}, "
            f"mean={flat.float().mean().item():.4f}"
        )
    elif flat.dtype in (torch.int64, torch.int32, torch.long, torch.int):
        uniq = flat.unique()
        preview = uniq[:10].tolist()
        suffix = "..." if uniq.numel() > 10 else ""
        lines.append(f"    unique({uniq.numel()}): {preview}{suffix}")

    if flat.dim() == 1:
        sample = flat[:max_feat].tolist()
        lines.append(f"    head[{max_feat}]: {sample}")
    elif flat.dim() == 2:
        rows = min(flat.shape[0], 3)
        cols = min(flat.shape[1], max_feat)
        for row_idx in range(rows):
            lines.append(f"    row[{row_idx}][: {cols}]: {flat[row_idx, :cols].tolist()}")
    else:
        lines.append(f"    sample: {flat.reshape(-1)[:max_feat].tolist()}")

    return lines


def print_data_snapshot(
    stage: str,
    data: Any,
    *,
    args: argparse.Namespace | None = None,
    max_nodes: int = 3,
    max_edges: int = 5,
    max_feat: int = 8,
) -> None:
    """
    Print hypergraph data format and a small content sample at a pipeline stage.

    Intended for monitoring how ``HyperDataset`` is assembled across steps such as
    ``HyperDataset(...)`` -> ``data_processing`` -> ``_initialization_`` ->
    ``algo_preprocessing`` -> ``ExpAgent.running``.
    """
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"[data snapshot] stage: {stage}")
    print(sep)

    print(f"  object: {type(data).__name__}")
    if args is not None:
        print(
            "  task: "
            f"dname={getattr(args, 'dname', None)}, "
            f"task_type={getattr(args, 'task_type', None)}, "
            f"method={getattr(args, 'method', None)}, "
            f"use_emb_data={getattr(args, 'use_emb_data', None)}"
        )

    if not isinstance(data, HyperDataset):
        print(f"  note: expected HyperDataset, got {type(data)}")
        print(sep)
        return

    scalar_fields = [
        ("name", getattr(data, "name", None)),
        ("device", getattr(data, "device", None)),
        ("num_nodes", getattr(data, "num_nodes", None)),
        ("num_features", getattr(data, "num_features", None)),
        ("num_classes", getattr(data, "num_classes", None)),
        ("num_hyperedges", getattr(data, "num_hyperedges", None)),
    ]
    print("  scalars:")
    for field_name, value in scalar_fields:
        print(f"    {field_name}: {value}")

    for line in _tensor_stats("x", getattr(data, "x", None), max_feat=max_feat):
        print(line)
    for line in _tensor_stats("y", getattr(data, "y", None), max_feat=max_feat):
        print(line)
    for line in _tensor_stats(
        "hyperedge_index", getattr(data, "hyperedge_index", None), max_feat=max_feat
    ):
        print(line)

    y = getattr(data, "y", None)
    if y is not None and y.numel() > 0:
        label_counts = Counter(y.detach().cpu().tolist())
        top_labels = label_counts.most_common(min(max_nodes, len(label_counts)))
        print(f"  label distribution (top {len(top_labels)}): {top_labels}")

    he_index = getattr(data, "hyperedge_index", None)
    if he_index is not None and he_index.numel() > 0:
        cols = min(he_index.shape[1], max_edges)
        print(f"  hyperedge_index sample (first {cols} pairs):")
        for col_idx in range(cols):
            node_id = int(he_index[0, col_idx].item())
            edge_id = int(he_index[1, col_idx].item())
            print(f"    [{col_idx}] node={node_id}, hyperedge={edge_id}")

    pyg_data = getattr(data, "data", None)
    if pyg_data is not None:
        keys = sorted(pyg_data.keys())
        print(f"  data (PyG Data) keys ({len(keys)}): {keys}")
        for key in ("n_x", "num_hyperedges", "totedges", "norm", "edge_index"):
            if hasattr(pyg_data, key):
                value = getattr(pyg_data, key)
                if torch.is_tensor(value):
                    print(f"    data.{key}: shape={tuple(value.shape)}, dtype={value.dtype}")
                else:
                    print(f"    data.{key}: {value!r}")

        if hasattr(pyg_data, "edge_index") and torch.is_tensor(pyg_data.edge_index):
            edge_index = pyg_data.edge_index
            cols = min(edge_index.shape[1], max_edges)
            print(f"  data.edge_index sample (first {cols} pairs):")
            for col_idx in range(cols):
                print(
                    f"    [{col_idx}] "
                    f"({int(edge_index[0, col_idx].item())}, {int(edge_index[1, col_idx].item())})"
                )

    if getattr(data, "sens", None) is not None:
        for line in _tensor_stats("sens", data.sens, max_feat=max_feat):
            print(line)
    if getattr(data, "norm", None) is not None:
        for line in _tensor_stats("norm", data.norm, max_feat=max_feat):
            print(line)

    print(sep)


def parse_llm_emb_args() -> argparse.Namespace:
    """
    Parse llmHG-specific args first, then leave remaining args for DHG-Bench.

    ``dhgbench.parameter_parser`` uses argparse and would reject unknown
    arguments, so this small pre-parser removes only the new train_task flags.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--unified_arm", choices=("raw", "width", "struct", "align", "full"),
        default="raw", help="Unified [raw X | structural semantics | alignment] input arm.",
    )
    parser.add_argument("--unified_struct_emb", default=None)
    parser.add_argument("--unified_text_emb", default=None)
    parser.add_argument("--unified_struct_alpha", type=float, default=1.0)
    parser.add_argument("--unified_align_alpha", type=float, default=1.0)
    parser.add_argument('--unified_block_dim', type=int, choices=(128, 256, 512), default=512)
    parser.add_argument('--unified_control', choices=('none', 'random_prototype', 'shuffle_struct', 'shuffle_align'), default='none')
    parser.add_argument('--unified_control_seed', type=int, default=0)
    parser.add_argument("--report_macro_f1", action="store_true")
    parser.add_argument(
        "--use_emb_data",
        type=str,
        default=None,
        help=(
            "Embedding .pt under llmHG/data/text_emb/{dname}/, e.g. "
            "title_qwen3.6-plus_Qwen-Qwen3-Embedding-0.6B_512.pt"
        ),
    )
    parser.add_argument(
        "--emb_feature_mode",
        type=str,
        default="replace",
        choices=["replace", "concat", "norm_concat"],
        help=(
            "How to combine original features with --use_emb_data: "
            "replace uses X_text, concat uses [X_old || X_text], "
            "norm_concat uses [l2_norm(X_old) || l2_norm(X_text)]."
        ),
    )
    parser.add_argument(
        "--text_free_emb_alpha",
        type=float,
        default=DEFAULT_TEXT_FREE_EMB_ALPHA,
        help="Weight applied to normalized text_free embeddings in norm_concat mode.",
    )
    parser.add_argument(
        "--emb_alpha",
        type=float,
        default=1.0,
        help=(
            "Weight applied to the normalized embedding block in text-rich "
            "norm_concat mode. The default 1.0 preserves existing behavior."
        ),
    )
    parser.add_argument(
        "--append_structural_features",
        action="store_true",
        help=(
            "Append a normalized, label-free hypergraph structural block after "
            "the requested original/text fusion."
        ),
    )
    parser.add_argument(
        "--structure_alpha",
        type=float,
        default=0.25,
        help="Weight applied to --append_structural_features after row normalization.",
    )
    parser.add_argument(
        "--debug_data",
        action="store_true",
        help="Print data snapshots at each pipeline stage for inspection.",
    )
    parser.add_argument(
        "--zero_api_control", choices=CONTROL_CHOICES, default="none"
    )
    parser.add_argument("--control_answer_file", default=None)
    parser.add_argument("--abtt_remove", type=int, default=3)
    parser.add_argument("--control_dim", type=int, default=64)
    parser.add_argument("--control_seed", type=int, default=0)
    parser.add_argument(
        "--structural_profile",
        choices=tuple(STRUCTURAL_FEATURE_PROFILES),
        default="full",
        help="Named B1 structural-property subset; full preserves the original B1 block.",
    )
    parser.add_argument("--dataset_snapshot", default=None)
    parser.add_argument(
        "--prepare_snapshot_only", action="store_true",
        help="Write/validate the processed dataset snapshot and exit before training.",
    )
    parser.add_argument(
        "--snapshot_only",
        action="store_true",
        help=(
            "Load an existing processed --dataset_snapshot directly, without "
            "constructing HyperDataset or repeating raw dataset preprocessing."
        ),
    )
    parser.add_argument("--report_structure_groups", action="store_true")
    parser.add_argument("--pseudo_label_file", type=str, default=None)
    parser.add_argument("--pseudo_label_alpha", type=float, default=0.0)
    parser.add_argument("--pseudo_label_confidence_min", type=float, default=0.95)
    parser.add_argument("--pseudo_label_scope", choices=["all", "unlabeled"], default="all")
    parser.add_argument(
        "--pseudo_label_calibration",
        choices=["none", "train_confusion"],
        default="none",
    )
    parser.add_argument("--pseudo_label_calibration_smoothing", type=float, default=1.0)
    parser.add_argument("--pseudo_eval_file", type=str, default=None)
    parser.add_argument("--pseudo_eval_beta", type=float, default=0.0)
    parser.add_argument(
        "--save_logits_dir",
        default=None,
        help="Optional directory for per-seed CPU node logits and split masks.",
    )

    llm_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    if llm_args.text_free_emb_alpha < 0:
        parser.error("--text_free_emb_alpha must be non-negative")
    if llm_args.emb_alpha < 0:
        parser.error("--emb_alpha must be non-negative")
    if llm_args.structure_alpha < 0:
        parser.error("--structure_alpha must be non-negative")
    if llm_args.pseudo_label_alpha < 0:
        parser.error("--pseudo_label_alpha must be non-negative")
    if not 0 <= llm_args.pseudo_label_confidence_min <= 1:
        parser.error("--pseudo_label_confidence_min must be in [0, 1]")
    if llm_args.pseudo_label_calibration_smoothing < 0:
        parser.error("--pseudo_label_calibration_smoothing must be non-negative")
    if llm_args.pseudo_eval_beta < 0:
        parser.error("--pseudo_eval_beta must be non-negative")
    if llm_args.abtt_remove < 0:
        parser.error("--abtt_remove must be non-negative")
    if llm_args.control_dim <= 0:
        parser.error("--control_dim must be positive")
    if llm_args.unified_struct_alpha < 0 or llm_args.unified_align_alpha < 0:
        parser.error("unified auxiliary scales must be non-negative")
    if llm_args.unified_arm != "raw" and (llm_args.use_emb_data or llm_args.zero_api_control != "none"):
        parser.error("unified input cannot be combined with legacy embedding controls")
    return llm_args


def _apply_emb_data_args(args: argparse.Namespace) -> None:
    """Resolve ``--use_emb_data`` and populate metadata parsed from filename."""
    emb_path = resolve_emb_data_path(args.use_emb_data, dataset=args.dname)
    meta = parse_emb_filename(emb_path.name)

    args.use_emb_data = str(emb_path)
    args.llm_model = meta["llm_model"]
    args.enc_model = meta["enc_model"]
    args.setting = meta["setting"]
    args.emb_dim = meta["dim"]
    args.wo_neigh = meta["wo_neigh"]
    args.emb_dataset = args.dname

    print(f"[llmHG] Using embedding file: {emb_path.name}")
    args.input_mode = "llm_embedding"
    args.embedding_sha256 = sha256_file(emb_path)
    resp_dir = response_dir(meta["setting"], args.dname)
    answer_suffix = "_wo_neigh_json.csv" if meta["wo_neigh"] else "_json.csv"
    answer_path = resp_dir / f"answer_{meta['llm_model']}{answer_suffix}"
    prompt_name = "question_wo_neigh.csv" if meta["wo_neigh"] else "question.csv"
    prompt_path = resp_dir / prompt_name
    args.answer_file = str(answer_path.resolve()) if answer_path.is_file() else None
    args.answer_sha256 = sha256_file(answer_path) if answer_path.is_file() else None
    args.prompt_file = str(prompt_path.resolve()) if prompt_path.is_file() else None
    args.prompt_sha256 = sha256_file(prompt_path) if prompt_path.is_file() else None
    print(
        "[llmHG] Parsed from filename: "
        f"dataset={args.dname}, setting={meta['setting']}, "
        f"llm_model={meta['llm_model']}, enc_model={meta['enc_model']}, "
        f"emb_dim={meta['dim']}, wo_neigh={meta['wo_neigh']}"
    )


def _row_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    norm = x.norm(p=2, dim=1, keepdim=True).clamp_min(eps)
    return x / norm


def _resolve_dataset_snapshot_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _load_or_create_dataset_snapshot(args: argparse.Namespace, data: HyperDataset) -> HyperDataset:
    """Persist the processed graph once and reuse it across all controls."""
    snapshot_value = getattr(args, "dataset_snapshot", None)
    if not snapshot_value:
        return data
    snapshot_path = _resolve_dataset_snapshot_path(snapshot_value)
    if snapshot_path.is_file():
        payload = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        if payload.get("dataset") != args.dname or payload.get("method") != args.method:
            raise ValueError(f"Snapshot metadata mismatch: {snapshot_path}")
        data.x = payload["x"].to(args.device)
        data.y = payload["y"].to(args.device)
        data.hyperedge_index = payload["hyperedge_index"].to(args.device)
        data.data.x = data.x
        data.data.y = data.y
        data.data.edge_index = data.hyperedge_index
        data.data.n_x = int(data.x.shape[0])
        data.data.num_hyperedges = int(data.hyperedge_index[1].max().item()) + 1
        print(f"[llmHG] Loaded shared dataset snapshot: {snapshot_path}")
        return data

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "dataset": args.dname,
            "method": args.method,
            "x": data.x.detach().cpu(),
            "y": data.y.detach().cpu(),
            "hyperedge_index": data.hyperedge_index.detach().cpu(),
        },
        snapshot_path,
    )
    print(f"[llmHG] Created shared dataset snapshot: {snapshot_path}")
    return data


def _load_dataset_snapshot_direct(args: argparse.Namespace) -> HyperDataset:
    """Reconstruct the minimal HyperDataset state from a processed snapshot."""
    snapshot_value = getattr(args, "dataset_snapshot", None)
    if not snapshot_value:
        raise ValueError("--snapshot_only requires --dataset_snapshot.")
    snapshot_path = _resolve_dataset_snapshot_path(snapshot_value)
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Dataset snapshot does not exist: {snapshot_path}")

    payload = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    if payload.get("dataset") != args.dname:
        raise ValueError(f"Snapshot metadata mismatch: {snapshot_path}")
    # A processed dataset snapshot is method-agnostic: it stores only x, y,
    # and incidence tensors.  Preserve the method used to materialize it for
    # provenance, but allow the same frozen tensors to benchmark another
    # downstream model (for example HGNN -> HNHN) without rebuilding data.
    args.dataset_snapshot_source_method = payload.get("method")
    missing = [key for key in ("x", "y", "hyperedge_index") if key not in payload]
    if missing:
        raise ValueError(f"Dataset snapshot is missing tensors {missing}: {snapshot_path}")

    x = torch.as_tensor(payload["x"])
    y = torch.as_tensor(payload["y"])
    hyperedge_index = torch.as_tensor(payload["hyperedge_index"])
    if x.ndim != 2 or y.ndim != 1:
        raise ValueError(
            f"Invalid snapshot tensor ranks: x={tuple(x.shape)}, y={tuple(y.shape)}"
        )
    if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
        raise ValueError(
            "Invalid snapshot hyperedge_index shape: "
            f"{tuple(hyperedge_index.shape)}"
        )
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Snapshot node count mismatch: x={x.shape[0]}, y={y.shape[0]}"
        )
    if hyperedge_index.numel() == 0:
        raise ValueError("Dataset snapshot contains no incidences.")
    if int(hyperedge_index[0].min().item()) < 0 or int(hyperedge_index[0].max().item()) >= x.shape[0]:
        raise ValueError("Dataset snapshot contains an out-of-range node index.")
    if int(hyperedge_index[1].min().item()) < 0:
        raise ValueError("Dataset snapshot contains a negative hyperedge index.")

    x = x.to(args.device)
    y = y.to(args.device)
    hyperedge_index = hyperedge_index.to(args.device).long()
    num_hyperedges = int(hyperedge_index[1].max().item()) + 1

    # Bypass HyperDataset.__init__: the snapshot already contains the output of
    # HyperDataset loading plus data_processing. Preserve its methods while
    # restoring only the fields used by downstream node-classification code.
    data = HyperDataset.__new__(HyperDataset)
    data.device = args.device
    data.args = args
    data.name = args.dname
    data.method = args.method
    data.sens = None
    data.norm = None
    data.x = x
    data.y = y
    data.hyperedge_index = hyperedge_index
    data.data = Data(
        x=x,
        y=y,
        edge_index=hyperedge_index,
        n_x=int(x.shape[0]),
        num_hyperedges=num_hyperedges,
    )
    print(f"[llmHG] Loaded processed dataset snapshot directly: {snapshot_path}")
    return data


def _maybe_replace_x_with_llm_emb(
    args: argparse.Namespace,
    data: HyperDataset,
    *,
    structural_features: torch.Tensor | None = None,
) -> HyperDataset:
    """Apply a requested zero-API control or preserve the legacy embedding path."""
    control = getattr(args, "zero_api_control", "none")
    if control == "b0_baseline":
        args.input_mode = "zero_api_b0_baseline"
        print("[llmHG] Zero-API control B0: original node features only.")
        return data

    x_old = data.x.to(args.device).float()
    if control in {"b0_normpad", "b0_embedpad", "b0_rawembedpad"}:
        pad_dim = (
            structural_profile_dimension(args.structural_profile)
            if control == "b0_normpad"
            else args.control_dim
        )
        padding = torch.zeros((x_old.shape[0], pad_dim), device=args.device)
        base = x_old if control == "b0_rawembedpad" else _row_l2_normalize(x_old)
        x_new = torch.cat((base, padding), dim=1)
        args.input_mode = f"zero_api_{control}"
        args.control_feature_names = ["zero_padding"] * pad_dim
        args.control_feature_dim = pad_dim
        data.x = x_new
        data.data.x = x_new
        print(
            f"[llmHG] Applied {control}: "
            f"profile={args.structural_profile}, old_shape={tuple(x_old.shape)}, "
            f"new_shape={tuple(x_new.shape)}"
        )
        return data
    if control == "b1_struct":
        if structural_features is None:
            raise ValueError("B1 requires precomputed structural features.")
        x_addition = select_structural_feature_profile(
            structural_features, args.structural_profile
        ).to(args.device).float()
        args.input_mode = "zero_api_b1_struct"
        args.control_feature_names = list(
            structural_feature_names_for_profile(args.structural_profile)
        )
        desc = f"standardized topology-only properties ({args.structural_profile})"
    elif control == "b3_role":
        answer_path = resolve_role_answer_file(args.dname, args.control_answer_file)
        x_addition = load_role_one_hot(answer_path, x_old.shape[0]).to(args.device)
        args.answer_file = str(answer_path)
        args.answer_sha256 = sha256_file(answer_path)
        args.input_mode = "zero_api_b3_role"
        desc = "structural_role one-hot parsed from cached LLM JSON"
    elif control in {"a0_raw", "a1_center", "a2_abtt", "c0_shuffle", "c1_random"}:
        if not getattr(args, "use_emb_data", None):
            raise ValueError(f"--zero_api_control {control} requires --use_emb_data.")
        x_llm = load_emb_data_file(args.use_emb_data)
        x_addition = transform_llm_features(
            x_llm,
            control,
            remove_top=args.abtt_remove,
            output_dim=args.control_dim,
            seed=args.control_seed,
        ).to(args.device)
        args.input_mode = f"zero_api_{control}"
        desc = control
    elif control == "none":
        if not getattr(args, "use_emb_data", None):
            return data
        x_addition = load_emb_data_file(args.use_emb_data).to(args.device).float()
        desc = "legacy LLM embedding"
    else:
        raise ValueError(f"Unsupported --zero_api_control: {control}")

    if x_addition.shape[0] != x_old.shape[0]:
        raise ValueError(
            f"Control feature rows ({x_addition.shape[0]}) do not match "
            f"dataset nodes ({x_old.shape[0]})."
        )
    args.control_feature_dim = int(x_addition.shape[1])

    if control != "none":
        x_new = fuse_control_features(x_old, x_addition, alpha=args.text_free_emb_alpha)
        combine_desc = f"[norm(X_old) || {args.text_free_emb_alpha:g} * norm({desc})]"
        data.x = x_new
        data.data.x = x_new
        print(
            f"[llmHG] Applied {control}: {combine_desc}; "
            f"old_shape={tuple(x_old.shape)}, control_shape={tuple(x_addition.shape)}, "
            f"new_shape={tuple(x_new.shape)}"
        )
        return data

    x_llm = x_addition
    if args.emb_dim is None:
        args.emb_dim = x_llm.shape[1]

    mode = getattr(args, "emb_feature_mode", "replace")
    if mode == "replace":
        x_new = x_llm
        desc = "X_text"
    elif mode == "concat":
        x_new = torch.cat([x_old, x_llm], dim=1)
        desc = "[X_old || X_text]"
    elif mode == "norm_concat":
        x_old_norm = _row_l2_normalize(x_old.float())
        x_llm_norm = _row_l2_normalize(x_llm.float())
        if getattr(args, "setting", None) == "text_free":
            alpha = args.text_free_emb_alpha
        else:
            alpha = args.emb_alpha
        x_llm_norm = alpha * x_llm_norm
        desc = f"[norm(X_old) || {alpha:g} * norm(X_text)]"
        x_new = torch.cat([x_old_norm, x_llm_norm], dim=1)
    else:
        raise ValueError(f"Unsupported --emb_feature_mode: {mode}")

    data.x = x_new
    data.data.x = x_new
    print(
        f"[llmHG] Applied feature mode {mode}: {desc}; "
        f"old_shape={tuple(x_old.shape)}, text_shape={tuple(x_llm.shape)}, new_shape={tuple(x_new.shape)}"
    )
    return data


def _maybe_append_structural_features(
    args: argparse.Namespace,
    data: HyperDataset,
    structural_features: torch.Tensor | None,
) -> HyperDataset:
    """Append a bounded structural residual without changing default behavior."""
    if not getattr(args, "append_structural_features", False):
        return data
    if structural_features is None:
        raise ValueError("--append_structural_features requires structural features.")

    structure = select_structural_feature_profile(
        structural_features, args.structural_profile
    ).to(args.device).float()
    if structure.shape[0] != data.x.shape[0]:
        raise ValueError(
            f"Structural rows ({structure.shape[0]}) do not match nodes ({data.x.shape[0]})."
        )
    structure = args.structure_alpha * _row_l2_normalize(structure)
    data.x = torch.cat((data.x.float(), structure), dim=1)
    data.data.x = data.x
    args.input_mode = f"{args.input_mode}+structural_{args.structural_profile}"
    args.control_feature_names = list(
        structural_feature_names_for_profile(args.structural_profile)
    )
    args.control_feature_dim = int(structure.shape[1])
    print(
        "[llmHG] Appended structural residual: "
        f"profile={args.structural_profile}, alpha={args.structure_alpha:g}, "
        f"new_shape={tuple(data.x.shape)}"
    )
    return data

if __name__ == "__main__":
    os.chdir(REPO_ROOT / "dhgbench")

    llm_args = parse_llm_emb_args()

    args = parameter_parser()
    args = method_config(args)
    args = set_task_args(args)

    if llm_args.use_emb_data:
        args.use_emb_data = llm_args.use_emb_data
        _apply_emb_data_args(args)
    else:
        args.use_emb_data = None
        args.input_mode = "original_features"
    args.emb_feature_mode = llm_args.emb_feature_mode
    args.text_free_emb_alpha = llm_args.text_free_emb_alpha
    args.emb_alpha = llm_args.emb_alpha
    args.append_structural_features = llm_args.append_structural_features
    args.structure_alpha = llm_args.structure_alpha
    args.debug_data = llm_args.debug_data
    args.zero_api_control = llm_args.zero_api_control
    args.control_answer_file = llm_args.control_answer_file
    args.abtt_remove = llm_args.abtt_remove
    args.control_dim = llm_args.control_dim
    args.control_seed = llm_args.control_seed
    args.structural_profile = llm_args.structural_profile
    args.dataset_snapshot = llm_args.dataset_snapshot
    args.prepare_snapshot_only = llm_args.prepare_snapshot_only
    args.snapshot_only = llm_args.snapshot_only
    args.report_structure_groups = llm_args.report_structure_groups
    args.pseudo_label_file = llm_args.pseudo_label_file
    args.pseudo_label_alpha = llm_args.pseudo_label_alpha
    args.pseudo_label_confidence_min = llm_args.pseudo_label_confidence_min
    args.pseudo_label_scope = llm_args.pseudo_label_scope
    args.pseudo_label_calibration = llm_args.pseudo_label_calibration
    args.pseudo_label_calibration_smoothing = llm_args.pseudo_label_calibration_smoothing
    args.pseudo_eval_file = llm_args.pseudo_eval_file
    args.pseudo_eval_beta = llm_args.pseudo_eval_beta
    args.save_logits_dir = llm_args.save_logits_dir
    args.unified_arm = llm_args.unified_arm
    args.unified_struct_emb = llm_args.unified_struct_emb
    args.unified_text_emb = llm_args.unified_text_emb
    args.unified_struct_alpha = llm_args.unified_struct_alpha
    args.unified_align_alpha = llm_args.unified_align_alpha
    args.unified_block_dim = llm_args.unified_block_dim
    args.unified_control = llm_args.unified_control
    args.unified_control_seed = llm_args.unified_control_seed
    args.report_macro_f1 = llm_args.report_macro_f1
    if args.method == "EHNN" and args.results_dir and "unified_aux_all_backbones" in str(args.results_dir):
        args.ehnn_sparse_only = True
        args.ehnn_cache_dir = str(
            Path(args.results_dir).resolve().parents[3]
            / "ehnn_cache" / args.dname / args.unified_arm
        )
    if args.method == "HJRL" and args.results_dir and "unified_aux_all_backbones" in str(args.results_dir):
        args.hjrl_max_reconstruction_nodes = 512
    if args.pseudo_eval_file:
        pseudo_eval_path = Path(args.pseudo_eval_file)
        if not pseudo_eval_path.is_file():
            raise FileNotFoundError(f"Pseudo-eval file not found: {pseudo_eval_path}")
        args.pseudo_eval_file = str(pseudo_eval_path.resolve())
        args.pseudo_eval_sha256 = sha256_file(pseudo_eval_path)
    if args.pseudo_label_file:
        pseudo_path = Path(args.pseudo_label_file)
        if not pseudo_path.is_file():
            raise FileNotFoundError(f"Pseudo-label file not found: {pseudo_path}")
        args.pseudo_label_file = str(pseudo_path.resolve())
        args.pseudo_label_sha256 = sha256_file(pseudo_path)

    def _snap(stage: str, payload: Any) -> None:
        if args.debug_data:
            print_data_snapshot(stage, payload, args=args)

    # Dataset loading/preprocessing can sample hyperedges or feature noise.
    # Seed it before construction so separately launched controls share data.
    fix_seed(args.control_seed)
    print(f"[llmHG] Data assembly seed: {args.control_seed}")
    if args.snapshot_only:
        if args.task_type == "hg_cls":
            raise ValueError("--snapshot_only is only supported for single-hypergraph tasks.")
        data = _load_dataset_snapshot_direct(args)
        _snap("1. after direct snapshot load", data)
    else:
        data = HyperDataset(args)
        _snap("1. after HyperDataset(args)", data)
    if args.method == "DPHGNN" and args.task_type == "node_cls" and data.x.shape[0] > 20_000:
        args.chunk_size = 512
    if args.task_type == "hg_cls":
        if args.use_emb_data or args.zero_api_control != "none":
            raise ValueError(
                "llmHG feature controls are only supported for single-hypergraph tasks."
            )
        data = data.multi_hypergraphs
    else:
        if not args.snapshot_only:
            data = data_processing(args, data)
            data = _load_or_create_dataset_snapshot(args, data)
        if args.prepare_snapshot_only:
            if not args.dataset_snapshot:
                raise ValueError("--prepare_snapshot_only requires --dataset_snapshot")
            print(f"[llmHG] Snapshot ready: {args.dataset_snapshot}")
            sys.exit(0)
        _snap("2. after data_processing(args, data)", data)

        structure_groups = {}
        structural_features = None
        needs_incidence = (
            args.report_structure_groups
            or args.zero_api_control == "b1_struct"
            or args.append_structural_features
        )
        if needs_incidence:
            num_raw_nodes = int(data.x.shape[0])
            raw_incidence = extract_nontrivial_v2e_incidence(
                data.hyperedge_index, num_raw_nodes
            )
            if args.report_structure_groups:
                structure_groups = structural_group_masks(raw_incidence, num_raw_nodes)
            if args.zero_api_control == "b1_struct" or args.append_structural_features:
                structural_features, _ = compute_structural_features(raw_incidence, num_raw_nodes)

        if structure_groups:
            data.eval_groups = {
                name: mask.to(args.device)
                for name, mask in structure_groups.items()
            }
            print(
                "[llmHG] Structural evaluation groups: "
                + ", ".join(
                    f"{name}={int(mask.sum().item())}"
                    for name, mask in structure_groups.items()
                )
            )

        data = _maybe_replace_x_with_llm_emb(
            args, data, structural_features=structural_features
        )
        data = _maybe_append_structural_features(args, data, structural_features)
        if args.unified_arm != "raw":
            from llmHG.unified_aux import attach_unified_input

            attach_unified_input(data, args)
        _snap("3. after _maybe_replace_x_with_llm_emb", data)

        data._initialization_()
        _snap("4. after data._initialization_()", data)

        if args.is_perturbed:
            if isinstance(args.pert_p, str):
                args.pert_p = eval(args.pert_p)
            if args.pert_mode not in ["spar_label", "flip_label"]:
                print("Robustness Perturbation for Structure and Feature")
                if args.is_poison:
                    print("Performing Poison Attack!")
                    data = perturbation(data, mode=args.pert_mode, p=args.pert_p, masks=None)
                else:
                    print("Performing Evasion Attack!")
                    evasion_data = perturbation(data, mode=args.pert_mode, p=args.pert_p, masks=None)
            else:
                print("Robustness Perturbation for Supervision Signal")
                if args.is_poison == False:
                    raise ValueError("Label attack is expected to be the poison attack!")

        if args.unified_arm != "raw" and args.method != "HyperGT":
            placeholder_x = data.x
            placeholder_data_x = data.data.x
            data.x = data.unified_raw_x
            data.data.x = data.x
            try:
                data = algo_preprocessing(data, args)
            finally:
                data.x = placeholder_x
                data.data.x = placeholder_data_x
        else:
            data = algo_preprocessing(data, args)
        if args.method == "AllDeepSets" and data.norm is None:
            data.norm = torch.ones(
                data.hyperedge_index.shape[1], dtype=torch.float32,
                device=data.hyperedge_index.device,
            )
        _snap("5. after algo_preprocessing(data, args)", data)

        if args.is_perturbed and not args.is_poison:
            evasion_data = algo_preprocessing(evasion_data, args)
            data.evasion_data = evasion_data
            _snap("6. after evasion_data preprocessing", data)

    _snap("7. before ExpAgent.running", data)
    agent = ExpAgent(args)
    if args.pseudo_label_file and args.pseudo_label_alpha > 0:
        from llmHG.pseudo_label_training import build_pseudo_label_trainer

        agent.trainer = build_pseudo_label_trainer()(args)
    if args.pseudo_eval_file:
        from llmHG.pseudo_label_training import build_pseudo_label_evaluator

        agent.evaluator = build_pseudo_label_evaluator()(args)
    agent.running(args.task_type, data)


'''
鍘熷 DHG-Bench锛堜笉浼?--use_emb_data锛夛細
python -m llmHG.train_task --dname=cora --task_type=node_cls --method=HGNN --is_default=True
python -m dhgbench.main --dname=cora --task_type=node_cls --method=HGNN --is_default=True

甯︽暟鎹揩鐓х洃鎺э細
python -m llmHG.train_task --dname=cora --task_type=node_cls --method=HGNN --is_default=True --debug_data

澧炲己璁粌锛圠LM embedding锛夛細
python -m llmHG.train_task --dname pubmed --task_type node_cls --method HGNN --is_default True --use_emb_data title_abstract_llm-qwen3.6-plus_emb-Qwen-Qwen3-Embedding-0.6B_dim-512.pt
 --debug_data

title_abstract_llm-qwen3.6-plus_emb-jinaai-jina-embeddings-v3_dim-512.pt


瀹屾暣棰勫鐞嗘祦姘寸嚎锛?python -m llmHG.pipeline --step all --dataset cora --setting text_rich --llm_model qwen3.6-plus --enc_model qwen3 --dim 512 --dashscope
'''
