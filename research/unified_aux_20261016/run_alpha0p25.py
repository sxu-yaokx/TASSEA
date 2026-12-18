"""Train the fixed alpha=0.25 Full arm on all eleven snapshot datasets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "experiment_artifacts" / "unified_aux_v1_20261016"
OUTPUT = ROOT / "experiment_artifacts" / "unified_aux_v1_alpha0p25_tree_llm_20261016"
DATASETS = (
    "cora", "pubmed", "coauthor_cora", "coauthor_dblp", "NTU2012",
    "ModelNet40", "actor", "walmart-trips-100", "pokec", "twitch", "yelp",
)
TEXT_DATASETS = {"cora", "pubmed", "coauthor_cora"}
SEEDS = (400, 401, 402)


def read_run(directory: Path, stem: str) -> dict[int, dict]:
    matches = list(directory.glob(f"{stem}-*/manifest.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one run for {stem}: {matches}")
    manifest = json.loads(matches[0].read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete run: {matches[0]}")
    rows = [
        json.loads(line)
        for line in (matches[0].parent / "seed_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    result = {int(row["seed"]): row for row in rows}
    if set(result) != set(SEEDS):
        raise ValueError(f"Unexpected seeds in {matches[0].parent}: {sorted(result)}")
    return result


def main() -> None:
    inventory = {
        item["dataset"]: item
        for item in json.loads((PREVIOUS / "asset_inventory.json").read_text(encoding="utf-8"))
    }
    if set(DATASETS) - set(inventory):
        raise ValueError(f"Missing assets: {set(DATASETS) - set(inventory)}")
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    comparisons = {}
    for dataset in DATASETS:
        stem = f"{dataset}-full-alpha0p25-400to402"
        logits = [OUTPUT / "logits" / dataset / f"seed-{seed}.pt" for seed in SEEDS]
        matches = list((OUTPUT / "runs").glob(f"{stem}-*/manifest.json"))
        if not matches:
            entry = inventory[dataset]
            snapshot = Path(entry["snapshot"])
            struct = Path(entry["valid"][0]["embedding"])
            for path in (snapshot, struct):
                if not path.is_file():
                    raise FileNotFoundError(path)
            command = [
                sys.executable, "-m", "llmHG.train_task",
                "--dname", dataset, "--task_type", "node_cls", "--method", "HGNN",
                "--is_default", "True", "--num_seeds", "3", "--seed_offset", "400",
                "--results_dir", str(OUTPUT / "runs"), "--run_name", stem,
                "--dataset_snapshot", str(snapshot), "--snapshot_only",
                "--report_macro_f1", "--unified_arm", "full",
                "--unified_struct_emb", str(struct),
                "--unified_struct_alpha", "0.25", "--unified_align_alpha", "1.0",
                "--save_logits_dir", str(OUTPUT / "logits"),
            ]
            if dataset in TEXT_DATASETS:
                text_emb = ROOT / "llmHG" / "data" / "text_emb" / dataset / (
                    "title_abstract_llm-none-title-only_emb-Qwen-Qwen3-Embedding-0.6B_dim-512.pt"
                )
                if not text_emb.is_file():
                    raise FileNotFoundError(text_emb)
                command += ["--unified_text_emb", str(text_emb)]
            log = OUTPUT / "logs" / f"{stem}.log"
            print(f"[run] {dataset} -> {log}", flush=True)
            with log.open("w", encoding="utf-8") as handle:
                done = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
            if done.returncode:
                raise RuntimeError(f"{dataset} failed ({done.returncode}); inspect {log}")
        else:
            print(f"[resume] {dataset}", flush=True)
        old = read_run(PREVIOUS / "pilot_f1", f"{dataset}-full-400to402")
        new = read_run(OUTPUT / "runs", stem)
        comparisons[dataset] = {}
        for seed in SEEDS:
            if old[seed]["split_sha256"] != new[seed]["split_sha256"]:
                raise ValueError(f"Split mismatch: {dataset}/{seed}")
            if not logits[seed - SEEDS[0]].is_file():
                raise FileNotFoundError(logits[seed - SEEDS[0]])
            comparisons[dataset][seed] = {
                "split_sha256": old[seed]["split_sha256"],
                "old": old[seed]["metrics"],
                "alpha0p25": new[seed]["metrics"],
            }
        print(f"[verified] {dataset}: three paired splits and logits", flush=True)
        (OUTPUT / "training_comparison.json").write_text(
            json.dumps(comparisons, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
