"""Verify restored reproduction inputs against the packaged size/SHA-256 manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT,
        help="root where archived files have been restored (default: this project directory)",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    reproduction = json.loads((PROJECT / "config/reproduction_inputs.json").read_text(encoding="utf-8"))
    external = json.loads((PROJECT / "config/external_artifact_checksums.json").read_text(encoding="utf-8"))
    expected: dict[str, dict] = {}
    for record in reproduction["datasets"]:
        expected[record["release_path"]] = {
            "bytes": record["bytes"],
            "sha256": record["sha256"],
            "role": f"dataset snapshot: {record['dataset']}",
        }
    for relative, record in external["files"].items():
        # The snapshots are counted at their documented release_path above; the
        # external inventory also records their original source paths, which are
        # aliases for the same four files rather than additional archive inputs.
        if record.get("role") == "frozen_dataset_snapshot":
            continue
        expected[relative] = record

    missing: list[str] = []
    mismatched: list[str] = []
    verified = 0
    for relative, record in sorted(expected.items()):
        path = root / Path(relative)
        if not path.is_file():
            missing.append(relative)
            continue
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            mismatched.append(relative)
            continue
        verified += 1

    print(f"Archive root: {root}")
    print(f"Verified: {verified}/{len(expected)} expected paths")
    print(f"Missing: {len(missing)}; mismatched: {len(mismatched)}")
    for relative in missing[:20]:
        print(f"MISSING  {relative}")
    for relative in mismatched[:20]:
        print(f"MISMATCH {relative}")
    if len(missing) > 20:
        print(f"... {len(missing) - 20} additional missing paths")
    if len(mismatched) > 20:
        print(f"... {len(mismatched) - 20} additional mismatched paths")
    return 0 if not missing and not mismatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
