#!/usr/bin/env python3
"""Precompute Kaldi-style Fbank features for Lhotse CutSet shards.

Supports two backends via --extractor:
  - kaldifeat: KaldifeatFbank + compute_and_store_features_batch
  - lhotse:    Lhotse built-in Fbank using spawn-based multiprocessing (avoids PyTorch fork deadlocks)
  - auto:      uses kaldifeat if installed, otherwise falls back cleanly to lhotse.Fbank
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import multiprocessing as mp
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def _worker_init(duration_mismatch_tolerance: float) -> None:
    """Cleanly initialize each spawned worker without inherited PyTorch/OpenMP locks."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE"] = str(
        duration_mismatch_tolerance
    )

    import torch
    from lhotse import set_audio_duration_mismatch_tolerance, set_caching_enabled

    torch.set_num_threads(1)
    set_audio_duration_mismatch_tolerance(duration_mismatch_tolerance)
    set_caching_enabled(False)


def natural_shard_key(path: Path) -> tuple[str, int]:
    import re

    match = re.search(r"(?:\.|^)(\d+)\.jsonl\.gz$", path.name)
    if match is None:
        return path.name, 0
    return path.name[: match.start()], int(match.group(1))


def resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is not available")
    return device


def make_fbank_extractor(
    backend: str, device_name: str, num_mel_bins: int
) -> tuple[object, str, str]:
    """Build either KaldifeatFbank or standard Lhotse Fbank without touching CUDA unnecessarily."""
    if backend in ("auto", "kaldifeat"):
        try:
            import kaldifeat  # noqa: F401
            from lhotse import KaldifeatFbank, KaldifeatFbankConfig

            device = resolve_device(device_name)
            config = KaldifeatFbankConfig(device=str(device))
            config.mel_opts.num_bins = int(num_mel_bins)
            config.frame_opts.sampling_rate = 16000
            extractor = KaldifeatFbank(config)
            actual_dim = extractor.feature_dim(16000)
            if actual_dim != num_mel_bins:
                raise RuntimeError(
                    f"Kaldifeat Fbank has {actual_dim} bins, expected {num_mel_bins}."
                )
            logging.info("Using KaldifeatFbank extractor on device=%s", device)
            return extractor, "kaldifeat", str(device)
        except Exception as exc:
            if backend == "kaldifeat":
                raise RuntimeError(
                    "Requested --extractor kaldifeat, but KaldifeatFbank could not be initialized."
                ) from exc
            logging.warning(
                "KaldifeatFbank unavailable (%s); falling back to Lhotse built-in Fbank (CPU, spawn).",
                exc,
            )

    from lhotse import Fbank, FbankConfig

    extractor = Fbank(
        FbankConfig(
            sampling_rate=16000,
            num_mel_bins=int(num_mel_bins),
        )
    )
    actual_dim = extractor.feature_dim(16000)
    if actual_dim != num_mel_bins:
        raise RuntimeError(
            f"Lhotse Fbank has {actual_dim} bins, expected {num_mel_bins}."
        )
    logging.info("Using Lhotse built-in Fbank extractor (CPU, spawn multiprocessing)")
    return extractor, "lhotse", "cpu"


def run_lhotse_combine(manifests: list[Path], output_manifest: Path) -> None:
    lhotse_cli = shutil.which("lhotse")
    if lhotse_cli is None:
        raise RuntimeError("The 'lhotse' command is not available in PATH")
    command = [
        lhotse_cli,
        "combine",
        *[str(p) for p in manifests],
        str(output_manifest),
    ]
    logging.info("Combining %d feature manifests", len(manifests))
    subprocess.run(command, check=True)


def compute_split(
    split: str,
    manifest_dir: Path,
    shard_dir: Path,
    feature_storage_dir: Path,
    feature_parts_dir: Path,
    output_manifest: Path,
    chunk_size: int,
    batch_duration: float,
    num_workers: int,
    num_mel_bins: int,
    device_name: str,
    extractor_backend: str,
    duration_mismatch_tolerance: float,
    overwrite: bool,
) -> Path:
    from lhotse import (
        CutSet,
        LilcomChunkyWriter,
        set_audio_duration_mismatch_tolerance,
        set_caching_enabled,
    )
    from split_cuts import count_jsonl_records, split_manifest, verify_shard_ids

    os.environ["LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE"] = str(
        duration_mismatch_tolerance
    )
    raw_manifest = manifest_dir / f"cuts_{split}.jsonl.gz"
    if not raw_manifest.is_file():
        raise FileNotFoundError(raw_manifest)

    shard_dir.mkdir(parents=True, exist_ok=True)
    feature_storage_dir.mkdir(parents=True, exist_ok=True)
    feature_parts_dir.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    if output_manifest.exists() and not overwrite:
        verify_shard_ids(raw_manifest, [output_manifest])
        logging.info(
            "Verified existing feature manifest; skipping: %s", output_manifest
        )
        return output_manifest

    if overwrite:
        output_manifest.unlink(missing_ok=True)
        for path in feature_parts_dir.glob("*.jsonl.gz"):
            path.unlink()
        if feature_storage_dir.exists():
            shutil.rmtree(feature_storage_dir)
        feature_storage_dir.mkdir(parents=True, exist_ok=True)

    shards = split_manifest(
        manifest=raw_manifest,
        output_dir=shard_dir,
        chunk_size=chunk_size,
        overwrite=overwrite,
    )

    extractor, active_backend, active_device = make_fbank_extractor(
        extractor_backend, device_name, num_mel_bins
    )
    set_audio_duration_mismatch_tolerance(duration_mismatch_tolerance)
    set_caching_enabled(False)

    # Create ONE spawn-based pool for all shards to avoid fork deadlocks and spawn overhead.
    executor = None
    if active_backend == "lhotse" and num_workers > 1:
        mp_ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp_ctx,
            initializer=_worker_init,
            initargs=(duration_mismatch_tolerance,),
        )

    output_parts: list[Path] = []
    try:
        for index, shard_path in enumerate(shards):
            part_manifest = (
                feature_parts_dir / f"cuts_{split}.fbank.part-{index:05d}.jsonl.gz"
            )
            part_storage = feature_storage_dir / f"part-{index:05d}"

            if part_manifest.is_file() and not part_storage.exists() and not overwrite:
                logging.warning(
                    "Feature manifest exists but feature storage is missing; rebuilding %s",
                    part_manifest.name,
                )
                part_manifest.unlink()
            if not part_manifest.exists() and part_storage.exists() and not overwrite:
                shutil.rmtree(part_storage)

            logging.info(
                "Fbank %s shard %d/%d (%s): %s",
                split,
                index + 1,
                len(shards),
                active_backend,
                shard_path.name,
            )

            if active_backend == "kaldifeat":
                cuts = CutSet.from_file(shard_path)
                cuts.compute_and_store_features_batch(
                    extractor=extractor,
                    storage_path=str(part_storage.resolve()),
                    manifest_path=part_manifest,
                    num_workers=num_workers,
                    batch_duration=batch_duration,
                    storage_type=LilcomChunkyWriter,
                    overwrite=overwrite,
                    collate=False,
                )
            else:
                if part_manifest.is_file() and part_storage.exists() and not overwrite:
                    try:
                        verify_shard_ids(shard_path, [part_manifest])
                        logging.info(
                            "Verified completed shard; skipping: %s", part_manifest.name
                        )
                        output_parts.append(part_manifest)
                        continue
                    except RuntimeError:
                        logging.warning(
                            "Incomplete shard manifest detected; recomputing %s",
                            part_manifest.name,
                        )
                        part_manifest.unlink(missing_ok=True)
                        if part_storage.exists():
                            shutil.rmtree(part_storage)

                cuts = CutSet.from_file(shard_path)
                num_chunks = (
                    min(len(cuts), num_workers * 4)
                    if (executor is not None and len(cuts) > 1)
                    else 1
                )
                cuts_with_feats = cuts.compute_and_store_features(
                    extractor=extractor,
                    storage_path=str(part_storage.resolve()),
                    num_jobs=num_chunks,
                    storage_type=LilcomChunkyWriter,
                    executor=executor,
                )
                tmp_part = part_manifest.with_name(
                    part_manifest.name.replace(".jsonl.gz", ".tmp.jsonl.gz")
                )
                tmp_part.unlink(missing_ok=True)
                cuts_with_feats.to_file(tmp_part)
                verify_shard_ids(shard_path, [tmp_part])
                tmp_part.replace(part_manifest)

            if not part_manifest.is_file():
                raise RuntimeError(
                    f"Lhotse did not write the expected feature manifest: {part_manifest}"
                )
            output_parts.append(part_manifest)
            logging.info("Saved feature-bearing cuts: %s", part_manifest)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if not output_parts:
        raise RuntimeError(f"No feature parts were produced for split={split}")

    temporary_manifest = output_manifest.with_name(
        output_manifest.name.replace(".jsonl.gz", ".tmp.jsonl.gz")
    )
    temporary_manifest.unlink(missing_ok=True)
    run_lhotse_combine(output_parts, temporary_manifest)

    expected_cuts = sum(count_jsonl_records(path) for path in shards)
    actual_cuts = count_jsonl_records(temporary_manifest)
    if actual_cuts != expected_cuts:
        temporary_manifest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Combined feature manifest has {actual_cuts:,} cuts; expected {expected_cuts:,}."
        )
    verify_shard_ids(raw_manifest, [temporary_manifest])
    temporary_manifest.replace(output_manifest)

    config = {
        "split": split,
        "raw_manifest": str(raw_manifest.resolve()),
        "output_manifest": str(output_manifest.resolve()),
        "num_shards": len(shards),
        "chunk_size": chunk_size,
        "batch_duration_s": batch_duration,
        "num_workers": num_workers,
        "num_mel_bins": num_mel_bins,
        "sampling_rate": 16000,
        "extractor": (
            "Lhotse KaldifeatFbank" if active_backend == "kaldifeat" else "Lhotse Fbank"
        ),
        "storage_type": "LilcomChunkyWriter",
        "device": active_device,
        "duration_mismatch_tolerance": duration_mismatch_tolerance,
    }
    config_path = output_manifest.with_suffix(".config.json")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    logging.info("Completed Fbank preparation for %s: %s", split, output_manifest)
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute and persist Lhotse Fbank features shard by shard."
    )
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument(
        "--split", required=True, help="e.g. train, dev, test, validated"
    )
    parser.add_argument("--shard-dir", type=Path, default=None)
    parser.add_argument("--feature-storage-dir", type=Path, default=None)
    parser.add_argument("--feature-parts-dir", type=Path, default=None)
    parser.add_argument("--output-manifest", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--batch-duration", type=float, default=200.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-mel-bins", type=int, default=80)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument(
        "--extractor",
        choices=("auto", "kaldifeat", "lhotse"),
        default="auto",
    )
    parser.add_argument("--duration-mismatch-tolerance", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(process)d] %(message)s",
    )
    if args.chunk_size < 1 or args.batch_duration <= 0 or args.num_workers < 0:
        raise ValueError(
            "chunk-size/batch-duration must be positive and num-workers non-negative"
        )

    manifest_dir = args.manifest_dir.expanduser().resolve()
    shard_dir = (args.shard_dir or (manifest_dir / "shards" / args.split)).resolve()
    feature_storage_dir = (
        args.feature_storage_dir or (manifest_dir / "fbank_storage" / args.split)
    ).resolve()
    feature_parts_dir = (
        args.feature_parts_dir or (manifest_dir / "fbank_parts" / args.split)
    ).resolve()
    output_manifest = (
        args.output_manifest or (manifest_dir / f"cuts_{args.split}_fbank.jsonl.gz")
    ).resolve()

    compute_split(
        split=args.split,
        manifest_dir=manifest_dir,
        shard_dir=shard_dir,
        feature_storage_dir=feature_storage_dir,
        feature_parts_dir=feature_parts_dir,
        output_manifest=output_manifest,
        chunk_size=args.chunk_size,
        batch_duration=args.batch_duration,
        num_workers=args.num_workers,
        num_mel_bins=args.num_mel_bins,
        device_name=args.device,
        extractor_backend=args.extractor,
        duration_mismatch_tolerance=args.duration_mismatch_tolerance,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
