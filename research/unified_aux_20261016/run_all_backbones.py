"""Run paired raw/full node classification across every registered DHG-Bench backbone."""

from __future__ import annotations

import argparse
import ast
import json
import os
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from research.unified_aux_20261016.run_alpha0p25 import DATASETS, PREVIOUS, ROOT, TEXT_DATASETS


OUTPUT = ROOT / "experiment_artifacts" / "unified_aux_all_backbones_20261016"
SMOKE_OUTPUT = ROOT / "experiment_artifacts" / "unified_aux_all_backbones_smoke_20261016"
GPUS = ("cuda:0", "cuda:1", "cuda:2", "cuda:3")
SEEDS = (400, 401, 402)


def is_oom_failure(method: str, dataset: str, arm: str, output: Path = OUTPUT) -> bool:
    status_path = output / 'status' / method / dataset / f'{arm}.json'
    if not status_path.is_file():
        return False
    status = json.loads(status_path.read_text(encoding='utf-8'))
    if status.get('status') != 'failed':
        return False
    message = str(status.get('error') or '')
    log = output / 'logs' / method / dataset / f'{arm}.log'
    if log.is_file():
        with log.open('rb') as handle:
            handle.seek(max(0, log.stat().st_size - 64_000))
            message += handle.read().decode('utf-8', errors='replace')
    return 'CUDA out of memory' in message or 'torch.OutOfMemoryError' in message


def registered_methods() -> tuple[str, ...]:
    source = ROOT / "dhgbench/lib_models/__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_semi_methods_" for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise ValueError(f"Cannot find node classification methods in {source}")


def completed(directory: Path, stem: str, seeds: tuple[int, ...], logits: Path) -> bool:
    matches = list(directory.glob(f"{stem}-*/manifest.json"))
    if not matches:
        return False
    valid = []
    for path in matches:
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            print(f"[corrupt manifest] {path}: {exc}", flush=True)
            continue
        if manifest.get("status") == "complete":
            valid.append(path)
    if len(valid) > 1:
        raise ValueError(f"Multiple completed runs: {stem}: {valid}")
    if not valid:
        return False
    rows = [json.loads(line) for line in (valid[0].parent / "seed_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return {int(row["seed"]) for row in rows} == set(seeds) and all(
        (logits / f"seed-{seed}.pt").is_file() for seed in seeds
    )


def command_for(
    dataset: str, method: str, arm: str, device: str, output: Path,
    seeds: tuple[int, ...], inventory: dict,
) -> tuple[list[str], Path, Path, str]:
    entry = inventory[dataset]
    snapshot = Path(entry["snapshot"])
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    stem = f"{method}-{dataset}-{arm}-{seeds[0]}to{seeds[-1]}"
    results = output / "runs" / method / dataset / arm
    logits = output / "logits" / method / dataset / arm / dataset
    command = [
        sys.executable, "-m", "llmHG.train_task",
        "--dname", dataset, "--task_type", "node_cls", "--method", method,
        "--is_default", "True", "--num_seeds", str(len(seeds)),
        "--seed_offset", str(seeds[0]), "--device", device,
        "--results_dir", str(results), "--run_name", stem,
        "--dataset_snapshot", str(snapshot), "--snapshot_only", "--report_macro_f1",
        "--save_logits_dir", str(logits.parent),
    ]
    if arm == "full":
        struct = Path(entry["valid"][0]["embedding"])
        if not struct.is_file():
            raise FileNotFoundError(struct)
        command += [
            "--unified_arm", "full", "--unified_struct_emb", str(struct),
            "--unified_struct_alpha", "0.25", "--unified_align_alpha", "1.0",
        ]
        if dataset in TEXT_DATASETS:
            text_emb = ROOT / "llmHG" / "data" / "text_emb" / dataset / (
                "title_abstract_llm-none-title-only_emb-Qwen-Qwen3-Embedding-0.6B_dim-512.pt"
            )
            if not text_emb.is_file():
                raise FileNotFoundError(text_emb)
            command += ["--unified_text_emb", str(text_emb)]
    elif arm != "raw":
        raise ValueError(arm)
    return command, results, logits, stem


def execute_job(
    dataset: str, method: str, arm: str, devices: queue.Queue[str], output: Path,
    seeds: tuple[int, ...], inventory: dict, timeout: int,
) -> dict:
    command, results, logits, stem = command_for(dataset, method, arm, "DEVICE", output, seeds, inventory)
    status_path = output / "status" / method / dataset / f"{arm}.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if completed(results, stem, seeds, logits):
        print(f"[reuse] {method}/{dataset}/{arm}", flush=True)
        return {"method": method, "dataset": dataset, "arm": arm, "status": "complete", "reused": True}
    device = devices.get()
    try:
        command[command.index("--device") + 1] = device
        log = output / "logs" / method / dataset / f"{arm}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        previous_log = None
        if log.is_file():
            history = output / "log_history" / method / dataset
            history.mkdir(parents=True, exist_ok=True)
            stamp = time.time_ns()
            previous_log = history / f"{arm}-{stamp}.log"
            shutil.copy2(log, previous_log)
            if status_path.is_file():
                shutil.copy2(status_path, history / f"{arm}-{stamp}.status.json")
        if logits.is_dir() and any(logits.iterdir()):
            # Keep seed outputs from interrupted attempts before replacing them.
            history = output / 'log_history' / method / dataset
            history.mkdir(parents=True, exist_ok=True)
            shutil.copytree(logits, history / f'{arm}-{time.time_ns()}.partial_logits')
        started = time.time()
        print(f"[start] {method}/{dataset}/{arm} on {device} -> {log}", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            try:
                process = subprocess.run(
                    command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                    check=False, timeout=timeout,
                    env={**os.environ, 'DHGBENCH_RESUME_SEEDS': '1', 'DHGBENCH_EPOCH_CHECKPOINT': '1'},
                )
                code = process.returncode
                error = None
            except subprocess.TimeoutExpired:
                code = None
                error = f"timeout after {timeout}s"
        status = "complete" if code == 0 and completed(results, stem, seeds, logits) else "failed"
        record = {
            "method": method, "dataset": dataset, "arm": arm,
            "status": status, "returncode": code, "error": error,
            "device": device, "seconds": round(time.time() - started, 3),
            "command": command, "log": str(log), "results": str(results),
            "previous_log": str(previous_log) if previous_log else None,
            "logits": str(logits), "seeds": seeds,
        }
        status_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{status}] {method}/{dataset}/{arm} {record['seconds']:.1f}s", flush=True)
        return record
    finally:
        devices.put(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="One Cora seed, full input, separate output.")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--exclude-methods", nargs="*", default=())
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--arms", nargs="*", choices=("raw", "full"), default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--devices", nargs="+", default=None, help="Device list for workers; default first four CUDA devices.")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    policy_path = OUTPUT / 'campaign_decisions.json'
    policy = json.loads(policy_path.read_text(encoding='utf-8')) if policy_path.is_file() else {}
    if not args.smoke and policy.get('scheduling_paused'):
        raise RuntimeError('Campaign scheduling paused after user-requested withdrawal and summary; read campaign_decisions.json')
    methods = registered_methods()
    selected_methods = tuple(args.methods) if args.methods else methods
    if set(selected_methods) - set(methods):
        raise ValueError(f"Unregistered methods: {set(selected_methods) - set(methods)}")
    if set(args.exclude_methods) - set(methods):
        raise ValueError(f"Unregistered exclusions: {set(args.exclude_methods) - set(methods)}")
    selected_methods = tuple(method for method in selected_methods if method not in args.exclude_methods)
    selected_methods = tuple(method for method in selected_methods if method not in policy.get('withdrawn_methods', []))
    selected_datasets = tuple(args.datasets) if args.datasets else (("cora",) if args.smoke else DATASETS)
    if set(selected_datasets) - set(DATASETS):
        raise ValueError(f"Unknown datasets: {set(selected_datasets) - set(DATASETS)}")
    arms = tuple(args.arms) if args.arms else (("full",) if args.smoke else ("raw", "full"))
    seeds = (400,) if args.smoke else SEEDS
    output = SMOKE_OUTPUT if args.smoke else OUTPUT
    inventory = {
        item["dataset"]: item
        for item in json.loads((PREVIOUS / "asset_inventory.json").read_text(encoding="utf-8"))
    }
    selected_devices = tuple(args.devices) if args.devices else GPUS[: args.workers]
    if len(selected_devices) != args.workers:
        raise ValueError("--devices must supply one device per worker")
    devices: queue.Queue[str] = queue.Queue()
    for device in selected_devices:
        devices.put(device)
    jobs = [(dataset, method, arm) for dataset in selected_datasets for method in selected_methods for arm in arms]
    print(f"[campaign] {len(jobs)} jobs, {len(seeds)} seeds/job, methods={len(selected_methods)}, datasets={len(selected_datasets)}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(execute_job, dataset, method, arm, devices, output, seeds, inventory, args.timeout)
            for dataset, method, arm in jobs
        ]
        for future in as_completed(futures):
            results.append(future.result())
    output.mkdir(parents=True, exist_ok=True)
    (output / "campaign_status.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failures = [row for row in results if row["status"] != "complete"]
    print(f"[campaign] complete={len(results)-len(failures)} failed={len(failures)}", flush=True)
    if failures:
        for row in failures:
            print(f"[failed] {row['method']}/{row['dataset']}/{row['arm']}: {row.get('error') or row.get('log')}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
