# Reproduction guide

## Reproduction levels

| Goal | Required files | Command |
|---|---|---|
| Redraw packaged plots | Included result CSVs | `python -m research.unified_aux_20261017.figures` |
| Rebuild derived score tables and report | Per-seed scores/status/jobs, source logits, masks, probability inputs, run metrics, API usage, profiling data | `python -m research.unified_aux_20261017.analysis` |
| Resume or rerun model jobs | Dataset snapshots, structural/text assets, source probabilities, frozen anchor logits/manifests, training environment | `python -m research.unified_aux_20261017.campaign` |

The figure command is self-contained and was verified from this project copy. The full analysis and training commands have not been verified in a clean environment because their large input artifacts are external.

## Environment

The recorded run used Python 3.10, PyTorch 2.4.0 with CUDA 12.1, PyTorch Geometric 2.6.1, and matching PyG extensions. For figures only, install the minimal `requirements.txt`. For training or full analysis, first provision PyTorch/PyG wheels appropriate to the target OS and CUDA version, then install:

```powershell
python -m pip install -r requirements-training.txt
```

Install `requirements-api.txt` only when regenerating hosted-model assets. Add `requirements-local-encoder.txt` only when using the local Qwen embedding route.

The GPU campaign runner is Windows-oriented (`msvcrt` lock and `nvidia-smi`). Its scheduler uses CUDA devices 1–3 and requires 22 GiB free on a device before assigning a job. Other platforms may need a scheduler/lock adaptation before training.

## Restore and verify external artifacts

The release copy includes 557 records in `config/external_artifact_checksums.json` and four portable snapshot paths in `config/reproduction_inputs.json`. Three snapshots are also recorded in the external inventory under their original paths, so the verifier checks 558 unique paths. Restore the archived files to the listed project-relative paths, then run:

```powershell
python scripts/verify_release_inputs.py
```

The verifier checks all 558 required paths, including four snapshots under `data/snapshots/`. A complete archive must pass every file-size and SHA-256 check. To validate a separate restored root:

```powershell
python scripts/verify_release_inputs.py --root D:\\DHG-Bench-reproduction
```

The external manifest identifies these important groups:

1. Four frozen dataset snapshots: Cora, NTU2012, Twitch, and DBLP-CA.
2. Legacy structural prototype embeddings and manifests.
3. The 72 raw/full anchor logits and manifests used by the main experiment.
4. Original train/validation/test class-probability inputs, tree caches, and split comparison metadata.
5. New prototype, text, and probability assets for the ablation campaign.
6. Per-seed scores, statuses, jobs, run metrics, and profiling records used to recreate the aggregate tables.

Some inputs are large or derived from local/API caches. Keep this archive outside the public repository unless their redistribution rights and size are resolved.

## Commands

From the project root, after restoring and verifying the external files:

```powershell
# Optional: build absent prototype/text/probability assets; may call the configured API.
python -m research.unified_aux_20261017.assets

# Run or resume the campaign manifest; this writes into experiment_artifacts/.
python -m research.unified_aux_20261017.campaign

# Export per-seed results from already completed score files without training.
python -m research.unified_aux_20261017.campaign --report-only

# Rebuild derived analysis tables and report from complete source records.
python -m research.unified_aux_20261017.analysis

# Redraw figures from the packaged or regenerated aggregate CSVs.
python -m research.unified_aux_20261017.figures
```

Training writes run records, statuses, scores, and logits beneath `experiment_artifacts/unified_aux_ablations_20261017/`. The project's `.gitignore` excludes these generated and sensitive inputs from Git by default.

## API configuration

When regenerating API-dependent assets, install `requirements-api.txt`, then set `DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL` in the shell session. The optional local encoder requires `requirements-local-encoder.txt` and the corresponding model weights. Do not commit credentials, `.env` files, raw prompts, responses, or API usage logs. Hosted model versioning and endpoint behavior can change; for exact reuse, restore the archived outputs and verify their hashes instead of regenerating them.

## What is not yet established

- This package has not completed a clean-room end-to-end model rerun.
- Recreated API assets may differ from the cached assets used by the reported experiment.
- Dependency compatibility outside the recorded Windows/Python/CUDA stack has not been tested.
