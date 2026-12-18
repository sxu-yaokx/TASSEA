"""Structured, opt-in experiment records for reproducible node classification."""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle

import numpy as np
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_split(masks: Mapping[str, Any]) -> str:
    """Hash the exact train/validation/test masks used by one seed."""
    digest = hashlib.sha256()
    for name in sorted(masks):
        value = masks[name]
        tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def hash_tensor(value: Any) -> str | None:
    """Hash a tensor's dtype, shape, and exact CPU values for provenance."""
    if value is None:
        return None
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def hash_hyperedge_index(value: Any) -> str | None:
    """Hash an incidence matrix after deterministic lexicographic canonicalization."""
    if value is None:
        return None
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    tensor = tensor.detach().cpu().to(torch.long).contiguous()
    if tensor.ndim != 2 or tensor.shape[0] != 2:
        return hash_tensor(tensor)
    values = tensor.numpy()
    order = np.lexsort((values[1], values[0]))
    return hash_tensor(tensor[:, order])

def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        if value.numel() == 1:
            return _json_safe(value.detach().cpu().item())
        return {"type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _git_state(repo_root: Path) -> dict[str, Any]:
    state: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True, timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, check=True,
            capture_output=True, text=True, timeout=5,
        )
        state["commit"] = commit.stdout.strip()
        state["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return state


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_run_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return cleaned[:80] or "run"


class ExperimentRecorder:
    """Write one manifest plus one JSONL row per seed when explicitly enabled."""

    def __init__(self, args: Any, repo_root: str | Path = REPO_ROOT) -> None:
        self.args = args
        self.repo_root = Path(repo_root).resolve()
        self.enabled = bool(getattr(args, "results_dir", None))
        self.run_dir: Path | None = None
        self.manifest: dict[str, Any] = {}
        self.seed_records: list[dict[str, Any]] = []

    def start(self, data: Any, task_type: str) -> None:
        if not self.enabled:
            return

        results_dir = Path(self.args.results_dir)
        if not results_dir.is_absolute():
            results_dir = self.repo_root / results_dir
        requested_name = getattr(self.args, "run_name", None)
        if requested_name:
            prefix = _safe_run_name(str(requested_name))
        else:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            prefix = _safe_run_name(
                f"{timestamp}-{getattr(self.args, 'dname', 'dataset')}-"
                f"{getattr(self.args, 'method', 'method')}"
            )
        run_id = f"{prefix}-{uuid.uuid4().hex[:8]}"
        self.run_dir = results_dir.resolve() / run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self.manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "status": "running",
            "started_at": _utc_now(),
            "task_type": task_type,
            "git": _git_state(self.repo_root),
            "dataset": {
                "name": getattr(self.args, "dname", None),
                "num_nodes": getattr(data, "num_nodes", None),
                "num_features": getattr(data, "num_features", None),
                "num_classes": getattr(data, "num_classes", None),
                "num_hyperedges": getattr(data, "num_hyperedges", None),
                "hyperedge_index_sha256": hash_hyperedge_index(
                    getattr(data, "hyperedge_index", None)
                ),
            },
            "input": {
                "mode": getattr(
                    self.args, "input_mode",
                    "llm_embedding" if getattr(self.args, "use_emb_data", None)
                    else "original_features",
                ),
                "embedding_file": getattr(self.args, "use_emb_data", None),
                "embedding_sha256": getattr(self.args, "embedding_sha256", None),
                "answer_file": getattr(self.args, "answer_file", None),
                "answer_sha256": getattr(self.args, "answer_sha256", None),
                "prompt_file": getattr(self.args, "prompt_file", None),
                "prompt_sha256": getattr(self.args, "prompt_sha256", None),
            },
            "config": _json_safe(vars(self.args)),
        }
        self._write_json("manifest.json", self.manifest)
        if os.environ.get('DHGBENCH_RESUME_SEEDS') == '1' and task_type == 'node_cls':
            self._resume_seed_records(results_dir, prefix)

    def _resume_seed_records(self, results_dir: Path, prefix: str) -> None:
        """Reuse finished seeds only when config, masks and saved outputs agree."""
        ignored = {'device'}
        expected = {key: value for key, value in self.manifest['config'].items() if key not in ignored}
        records = {}
        sources = {}
        candidates = sorted(results_dir.glob(f'{prefix}-*/manifest.json'), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in candidates:
            if path.parent == self.run_dir:
                continue
            try:
                manifest = json.loads(path.read_text(encoding='utf-8'))
                config = {key: value for key, value in manifest['config'].items() if key not in ignored}
                if config != expected or manifest.get('dataset') != self.manifest['dataset']:
                    continue
                metrics_path = path.parent / 'seed_metrics.jsonl'
                if not metrics_path.is_file():
                    continue
                for line in metrics_path.read_text(encoding='utf-8').splitlines():
                    row = json.loads(line)
                    seed = int(row['seed'])
                    if seed in records or seed not in range(self.args.seed_offset, self.args.seed_offset + self.args.num_seeds):
                        continue
                    logits_path = Path(self.args.save_logits_dir) / self.args.dname / f'seed-{seed}.pt'
                    if not logits_path.is_file():
                        continue
                    saved = torch.load(logits_path, map_location='cpu', weights_only=False)
                    if saved['dataset'] != self.args.dname or int(saved['seed']) != seed:
                        continue
                    if not bool(torch.isfinite(saved['logits']).all()) or hash_split(saved['masks']) != row['split_sha256']:
                        continue
                    same_metrics = all(
                        all(
                            abs(float(splits[key]) - float(saved['metrics'][metric][index])) < 1e-8
                            for key, index in (('train', 0), ('val', 1), ('test', 2))
                        ) for metric, splits in row['metrics'].items() if isinstance(splits, dict)
                    )
                    if not same_metrics:
                        continue
                    records[seed] = row
                    sources[str(seed)] = {'manifest': str(path), 'manifest_sha256': sha256_file(path),
                                          'logits_sha256': sha256_file(logits_path)}
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
                continue
        if records:
            self.seed_records = [records[seed] for seed in sorted(records)]
            target = self.run_dir / 'seed_metrics.jsonl'
            target.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in self.seed_records), encoding='utf-8')
            self.manifest['resumed_seed_sources'] = sources
            self._write_json('manifest.json', self.manifest)
            print(f'[resume-seed] reusing seeds {sorted(records)} with verified config/masks/logits', flush=True)

    def record_seed(
        self, *, seed: int, masks: Mapping[str, Any], result: Mapping[str, Any],
        train_time: float,
    ) -> None:
        if not self.enabled:
            return
        if self.run_dir is None:
            raise RuntimeError("ExperimentRecorder.start() must be called before record_seed().")

        metrics: dict[str, Any] = {}
        for metric, values in result.items():
            safe_values = _json_safe(values)
            if isinstance(safe_values, list) and len(safe_values) == 3:
                metrics[str(metric)] = {
                    "train": safe_values[0], "val": safe_values[1], "test": safe_values[2],
                }
            else:
                metrics[str(metric)] = safe_values

        record = {
            "seed": int(seed),
            "split_sha256": hash_split(masks),
            "train_time_seconds": float(train_time),
            "metrics": metrics,
        }
        self.seed_records.append(record)
        with (self.run_dir / "seed_metrics.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        ) as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def finalize(self, *, status: str, error: str | None = None) -> None:
        if not self.enabled or self.run_dir is None:
            return
        summary = self._build_summary()
        summary["status"] = status
        if error is not None:
            summary["error"] = error
        self._write_json("final_summary.json", summary)
        self.manifest["status"] = status
        self.manifest["finished_at"] = _utc_now()
        self.manifest["num_completed_seeds"] = len(self.seed_records)
        if error is not None:
            self.manifest["error"] = error
        self._write_json("manifest.json", self.manifest)
        print(f"[results] Structured experiment record: {self.run_dir}")

    def _build_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {"num_completed_seeds": len(self.seed_records), "metrics": {}}
        metric_values: dict[str, dict[str, list[float]]] = {}
        for record in self.seed_records:
            for metric, splits in record["metrics"].items():
                if not isinstance(splits, Mapping):
                    continue
                for split, value in splits.items():
                    if isinstance(value, (int, float)):
                        metric_values.setdefault(metric, {}).setdefault(split, []).append(float(value))
        for metric, splits in metric_values.items():
            summary["metrics"][metric] = {}
            for split, values in splits.items():
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / len(values)
                summary["metrics"][metric][split] = {
                    "mean": mean, "std": math.sqrt(variance), "values": values,
                }
        times = [record["train_time_seconds"] for record in self.seed_records]
        summary["train_time_seconds_mean"] = sum(times) / len(times) if times else None
        return summary

    def _write_json(self, filename: str, payload: Mapping[str, Any]) -> None:
        if self.run_dir is None:
            raise RuntimeError("Experiment run directory is not initialized.")
        target = self.run_dir / filename
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
