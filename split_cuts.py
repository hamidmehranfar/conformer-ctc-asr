#!/usr/bin/env python3
"""Split a Lhotse CutSet manifest lazily into fixed-size shards.

This is a storage/preprocessing operation, not a data-selection operation.
Every input cut is written to exactly one shard. The original cut IDs and
supervisions are preserved.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path


def iter_jsonl_ids(path: Path):
    """Yield the top-level Lhotse cut IDs from a JSONL/JSONL.GZ manifest."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            cut_id = record.get("id")
            if not isinstance(cut_id, str) or not cut_id:
                raise ValueError(
                    f"Missing/non-string top-level 'id' in {path} at line {line_number}"
                )
            yield cut_id


def count_jsonl_records(path: Path) -> int:
    return sum(1 for _ in iter_jsonl_ids(path))


def natural_shard_key(path: Path) -> tuple[str, int]:
    # Lhotse split-lazy emits names such as cuts_train.0.jsonl.gz.
    match = re.search(r"(?:\.|^)(\d+)\.jsonl\.gz$", path.name)
    if match is None:
        return path.name, 0
    return path.name[: match.start()], int(match.group(1))


def verify_shard_ids(source: Path, shards: list[Path]) -> None:
    """Verify exact ID preservation, not merely an equal record count."""
    source_ids = list(iter_jsonl_ids(source))
    if len(source_ids) != len(set(source_ids)):
        raise RuntimeError(f"Source manifest contains duplicate cut IDs: {source}")

    shard_ids: list[str] = []
    for shard in shards:
        shard_ids.extend(iter_jsonl_ids(shard))

    if len(shard_ids) != len(set(shard_ids)):
        raise RuntimeError("The shard manifests contain duplicate cut IDs.")

    source_set = set(source_ids)
    shard_set = set(shard_ids)
    if source_set != shard_set:
        missing = sorted(source_set - shard_set)[:5]
        unexpected = sorted(shard_set - source_set)[:5]
        raise RuntimeError(
            "Shard ID verification failed. "
            f"Missing examples={missing}; unexpected examples={unexpected}. "
            "Remove the shard directory and rerun with --overwrite."
        )


def split_manifest(
    manifest: Path,
    output_dir: Path,
    chunk_size: int,
    overwrite: bool = False,
) -> list[Path]:
    manifest = manifest.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not manifest.is_file():
        raise FileNotFoundError(f"Cut manifest not found: {manifest}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(output_dir.glob("*.jsonl.gz"), key=natural_shard_key)
    if not shards:
        lhotse_cli = shutil.which("lhotse")
        if lhotse_cli is None:
            raise RuntimeError(
                "Could not find the 'lhotse' command. Install the project requirements "
                "in the active Python environment before running split_cuts.py."
            )
        command = [
            lhotse_cli,
            "split-lazy",
            str(manifest),
            str(output_dir),
            str(chunk_size),
        ]
        logging.info("Running: %s", " ".join(command))
        subprocess.run(command, check=True)
        shards = sorted(output_dir.glob("*.jsonl.gz"), key=natural_shard_key)

    if not shards:
        raise RuntimeError(f"Lhotse did not create any shards in {output_dir}")

    source_count = count_jsonl_records(manifest)
    shard_counts = [count_jsonl_records(p) for p in shards]
    total_shard_count = sum(shard_counts)
    if total_shard_count != source_count:
        raise RuntimeError(
            "Shard verification failed: source has "
            f"{source_count:,} cuts but shards contain {total_shard_count:,}. "
            "Remove the shard directory and rerun with --overwrite."
        )
    verify_shard_ids(manifest, shards)

    logging.info(
        "Split %s into %d shards (chunk_size=%d, total_cuts=%d)",
        manifest.name,
        len(shards),
        chunk_size,
        source_count,
    )
    for path, count in zip(shards, shard_counts):
        logging.info("  %s: %d cuts", path.name, count)

    return shards


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split a large Lhotse CutSet with lhotse split-lazy."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Number of cuts per shard; this does not change the dataset or selection.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    split_manifest(
        args.manifest,
        args.output_dir,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
