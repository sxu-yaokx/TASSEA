"""Unified raw-feature, prototype-semantic, and content-alignment input."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from llmHG.prototype_pipeline import incidence_from_edge_index, tensor_sha256


BLOCK_DIM = 512
ARMS = ("raw", "width", "struct", "align", "full")
TEXT_DATASETS = frozenset({"cora", "pubmed", "coauthor_cora"})
REPO_ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def _projection_basis() -> torch.Tensor:
    generator = torch.Generator().manual_seed(20261017)
    return torch.linalg.qr(torch.randn(BLOCK_DIM, BLOCK_DIM, generator=generator))[0]


def project_block(value: torch.Tensor | None, dim: int) -> torch.Tensor | None:
    if value is None or dim == BLOCK_DIM:
        return value
    return value @ _projection_basis()[:, :dim].to(value.device)


def controlled_blocks(struct: torch.Tensor | None, align: torch.Tensor | None,
                      rows: int, control: str, seed: int) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(rows, generator=generator)
    if control == 'random_prototype':
        if struct is None:
            raise ValueError('Random prototype control needs a structural block')
        codebook, inverse = torch.unique(struct, dim=0, return_inverse=True)
        random = torch.randn(codebook.shape, generator=generator)
        struct = random[inverse]
    elif control == 'shuffle_struct':
        if struct is None:
            raise ValueError('Structural shuffle needs a structural block')
        struct = struct[permutation]
    elif control == 'shuffle_align' and align is not None:
        align = align[permutation]
    return struct, align, permutation


def _resolve_input_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve(strict=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_block(path: str, rows: int) -> tuple[torch.Tensor, str]:
    source = _resolve_input_path(path)
    try:
        value = torch.load(source, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(source, map_location="cpu")
    if not isinstance(value, torch.Tensor) or value.shape != (rows, BLOCK_DIM):
        raise ValueError(f"Expected [{rows},{BLOCK_DIM}] tensor at {source}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Nonfinite embedding at {source}")
    file_hash = _sha256(source)
    sidecar = source.with_suffix(source.suffix + ".meta.json")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        recorded_hash = metadata.get("sha256", metadata.get("embedding_sha256"))
        if recorded_hash is not None and recorded_hash != file_hash:
            raise ValueError(f"Cache hash mismatch at {source}")
        recorded_shape = metadata.get("shape")
        if recorded_shape is not None and recorded_shape != [rows, BLOCK_DIM]:
            raise ValueError(f"Cache shape metadata mismatch at {source}")
    return value.float(), file_hash


def attach_unified_input(data: object, args: object) -> None:
    """Install shape metadata and verify immutable caches before model creation."""
    arm = args.unified_arm
    if arm == "raw":
        return
    if arm in {"align", "full"}:
        has_text_cache = bool(args.unified_text_emb)
        expects_text_cache = args.dname in TEXT_DATASETS
        if has_text_cache != expects_text_cache:
            raise ValueError(
                f"{args.dname} requires "
                + ("a direct-text cache" if expects_text_cache else "MLP(X), without a text cache")
            )
    raw = data.x.float()
    rows, width = raw.shape
    struct = None
    align = None
    if arm in {"struct", "full"}:
        if not args.unified_struct_emb:
            raise ValueError("Structural-semantic cache is required for this arm")
        source = _resolve_input_path(args.unified_struct_emb)
        args.unified_struct_emb = str(source)
        struct, args.unified_struct_sha256 = _load_block(str(source), rows)
        manifest_path = source.with_name("prototype_manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"Missing structural cache manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_name = getattr(args, "dname")
        if manifest.get("dataset") != expected_name:
            raise ValueError(f"Structural cache dataset {manifest.get('dataset')} != {expected_name}")
        if manifest.get("node_embedding_sha256") != args.unified_struct_sha256:
            raise ValueError("Structural cache hash differs from prototype manifest")
        provenance = manifest.get("input", {})
        actual_x_hash = tensor_sha256(raw.detach().cpu())
        incidence = incidence_from_edge_index(data.hyperedge_index, rows)
        actual_h_hash = tensor_sha256(incidence)
        if provenance.get("feature_sha256") != actual_x_hash:
            raise ValueError("Structural cache X hash differs from current dataset")
        if provenance.get("incidence_sha256") != actual_h_hash:
            raise ValueError("Structural cache H hash differs from current dataset")
        args.unified_assignment_sha256 = manifest.get("assignment_sha256")
        args.unified_prototype_count = manifest.get("num_prototypes")
    if args.unified_text_emb and arm in {"align", "full"}:
        source = _resolve_input_path(args.unified_text_emb)
        args.unified_text_emb = str(source)
        align, args.unified_align_sha256 = _load_block(str(source), rows)
        sidecar = source.with_suffix(".pt.meta.json")
        if not sidecar.is_file():
            raise ValueError(f"Missing text-cache metadata: {sidecar}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("text_control") != "title_abstract_only":
            raise ValueError("Text alignment cache must exclude LLM answers")
        if metadata.get("answer_used_in_text") is not False or metadata.get("enc_model") not in {'qwen3', 'qwen3.7-text-embedding'}:
            raise ValueError("Text cache must use a declared direct-text encoder")
        args.unified_text_encoder = metadata['enc_model']
        if metadata.get("dataset") != args.dname or metadata.get("text_count") != rows:
            raise ValueError("Text alignment cache dataset or row count differs")
        for file_key, hash_key in (("title_file", "title_sha256"), ("abstract_file", "abstract_sha256")):
            if file_key in metadata:
                content_path = _resolve_input_path(metadata[file_key])
                if _sha256(content_path) != metadata.get(hash_key):
                    raise ValueError(f"Text source changed since encoding: {content_path}")
    dim = getattr(args, 'unified_block_dim', BLOCK_DIM)
    control = getattr(args, 'unified_control', 'none')
    struct, align, permutation = controlled_blocks(struct, align, rows, control, getattr(args, 'unified_control_seed', 0))
    struct, align = project_block(struct, dim), project_block(align, dim)
    data.unified_block_dim = dim
    data.unified_align_permutation = permutation.to(raw.device) if control == 'shuffle_align' and align is None else None
    data.unified_raw_x = raw
    data.unified_struct = struct.to(raw.device) if struct is not None else None
    data.unified_align = align.to(raw.device) if align is not None else None
    data.unified_arm = arm
    data.unified_struct_alpha = args.unified_struct_alpha
    data.unified_align_alpha = args.unified_align_alpha
    data.x = torch.cat((raw, raw.new_zeros((rows, 2 * dim))), dim=1)
    data.data.x = data.x
    args.input_mode = f"unified_aux_{arm}"
    args.unified_raw_dim = width


class UnifiedBackbone(nn.Module):
    """Compute MLP alignment inside forward so it trains with the backbone."""

    def __init__(self, backbone: nn.Module, data: object, method: str | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.method = method
        self.arm = data.unified_arm
        self.struct_alpha = data.unified_struct_alpha
        self.align_alpha = data.unified_align_alpha
        self.has_text = data.unified_align is not None
        self.block_dim = getattr(data, 'unified_block_dim', BLOCK_DIM)
        self.mlp = (
            nn.Linear(data.unified_raw_x.shape[1], self.block_dim)
            if self.arm in {"align", "full"} and not self.has_text else None
        )

    def reset_parameters(self) -> None:
        self.backbone.reset_parameters()
        if self.mlp is not None:
            self.mlp.reset_parameters()

    @property
    def reg_params(self) -> list[nn.Parameter]:
        """Keep UniGCNII's original optimizer parameter groups available."""
        return self.backbone.reg_params

    @property
    def non_reg_params(self) -> list[nn.Parameter]:
        result = list(self.backbone.non_reg_params)
        if self.mlp is not None:
            result.extend(self.mlp.parameters())
        return result

    def forward(self, data: object):
        raw = data.unified_raw_x
        zeros = raw.new_zeros((raw.shape[0], self.block_dim))
        struct = zeros
        if self.arm in {"struct", "full"}:
            struct = self.struct_alpha * F.normalize(data.unified_struct, dim=1)
        align = zeros
        if self.arm in {"align", "full"}:
            align_raw = raw if getattr(data, 'unified_align_permutation', None) is None else raw[data.unified_align_permutation]
            value = data.unified_align if self.has_text else F.relu(self.mlp(align_raw))
            align = self.align_alpha * F.normalize(value, dim=1)
        original_x = data.x
        original_data_x = data.data.x
        original_norm_x = getattr(data, "norm_X", None)
        original_norm_e = getattr(data, "norm_E", None)
        features = torch.cat((raw, struct, align), dim=1)
        if original_x.shape[0] > features.shape[0]:
            features = torch.cat(
                (features, features.new_zeros((original_x.shape[0] - features.shape[0], features.shape[1]))),
                dim=0,
            )
        elif original_x.shape[0] < features.shape[0]:
            raise ValueError("Backbone preprocessing removed unified input nodes")
        data.x = features
        data.data.x = data.x
        lookup = getattr(self.backbone, "unified_feature_lookup", None)
        try:
            if self.method == "HJRL":
                sums = features.sum(dim=1, keepdim=True)
                safe_sums = torch.where(sums != 0, sums, torch.ones_like(sums))
                data.norm_X = features / safe_sums
                if data.H_ini.is_sparse:
                    edge_features = torch.sparse.mm(data.H_ini.t(), features)
                else:
                    edge_features = data.H_ini.t() @ features
                edge_binary = (edge_features != 0).to(features.dtype)
                data.norm_E = edge_binary / edge_binary.sum(dim=1, keepdim=True).clamp_min(1e-12)
            if lookup is not None:
                lookup.value = data.x
            return self.backbone(data)
        finally:
            if lookup is not None:
                lookup.value = None
            data.x = original_x
            data.data.x = original_data_x
            if self.method == "HJRL":
                data.norm_X = original_norm_x
                data.norm_E = original_norm_e


class DynamicFeatureLookup(nn.Module):
    """Let TMPHN read the current, differentiable unified node features."""

    def __init__(self) -> None:
        super().__init__()
        self.value: torch.Tensor | None = None

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("TMPHN feature lookup used outside UnifiedBackbone.forward")
        return self.value[indices.to(self.value.device)]


def attach_tmphn_lookup(backbone: nn.Module) -> None:
    """Replace TMPHN's frozen construction-time embedding with a live lookup."""
    leaf = backbone.enc
    while hasattr(leaf, "base_model"):
        leaf = leaf.base_model
    if not isinstance(leaf.features, nn.Embedding):
        raise TypeError("Unexpected TMPHN feature encoder")
    lookup = DynamicFeatureLookup()
    leaf.features = lookup
    leaf.aggregator.features = lookup
    backbone.unified_feature_lookup = lookup
