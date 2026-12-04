from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from lhotse import (
    CutSet,
    Recording,
    RecordingSet,
    SupervisionSegment,
    SupervisionSet,
    fix_manifests,
    validate_recordings_and_supervisions,
)

from commonvoice_dataset import stable_sample_id
from persian_text import (
    NORMALIZATION_VERSION,
    UnsupportedTranscriptError,
    normalize_persian_for_training,
)


def read_commonvoice_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype=str,
        encoding="utf-8-sig",
    )


def resolve_audio_path(data_root: Path, clips_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = [data_root / path, clips_dir / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Preserve the most likely location in the error message.
    return candidates[-1]


def detect_clips_dir(data_root: Path, clips_dir: Optional[str]) -> Path:
    if clips_dir:
        path = Path(clips_dir)
        return path if path.is_absolute() else data_root / path
    for name in ("clips", "clip"):
        candidate = data_root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Expected clips/ or clip/ under {data_root}")


def find_split_tsv(data_root: Path, split: str) -> Optional[Path]:
    candidates = {
        "train": ["train.tsv"],
        "dev": ["dev.tsv", "validation.tsv"],
        "test": ["test.tsv"],
    }[split]
    for name in candidates:
        path = data_root / name
        if path.is_file():
            return path
    return None


def _inspect_audio_worker(
    task: tuple[str, str, str, str, int],
) -> tuple[Optional[Recording], str, Optional[str]]:
    data_root_str, clips_dir_str, rel_path, sample_id, sampling_rate = task
    audio_path = resolve_audio_path(Path(data_root_str), Path(clips_dir_str), rel_path)
    if not audio_path.is_file():
        return None, str(audio_path), "audio file not found"
    try:
        recording = Recording.from_file(str(audio_path), recording_id=sample_id)
        # Match the original pipeline's 16 kHz model input. Lhotse records this
        # as a lazy ResampledSource, so the source file is not copied or rewritten.
        if recording.sampling_rate != sampling_rate:
            recording = recording.resample(sampling_rate)
        return recording, str(audio_path), None
    except Exception as exc:
        return None, str(audio_path), f"audio metadata/read error: {exc}"


def prepare_split(
    data_root: Path,
    clips_dir: Path,
    source_tsv: Path,
    split: str,
    output_dir: Path,
    min_duration_s: float = 0.0,
    max_duration_s: float = 0.0,
    sampling_rate: int = 16000,
    num_jobs: int = 4,
    log_every: int = 1000,
) -> dict:
    t0 = time.monotonic()
    df = read_commonvoice_tsv(source_tsv)
    required = {"path", "sentence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_tsv} missing columns: {sorted(missing)}")

    total_rows = len(df)
    print(
        f"[{split}] Loaded {source_tsv.name}: {total_rows:,} rows. Running text validation...",
        flush=True,
    )

    recordings = []
    supervisions = []
    metadata_rows = []
    rejected_rows = []
    seen_ids: set[str] = set()
    candidates: list[dict] = []

    # Phase 1: Fast in-memory text normalization & deduplication
    for row_index, row in df.iterrows():
        rel_path = str(row["path"]).strip()
        client_id = str(row.get("client_id", "")).strip()
        raw_text = str(row["sentence"]).strip()
        sample_id = stable_sample_id(rel_path, client_id)
        if not rel_path or not raw_text:
            rejected_rows.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "path": rel_path,
                    "sentence": raw_text,
                    "reason": "empty path or transcript",
                }
            )
            continue
        if sample_id in seen_ids:
            rejected_rows.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "path": rel_path,
                    "sentence": raw_text,
                    "reason": "duplicate sample_id",
                }
            )
            continue
        seen_ids.add(sample_id)

        try:
            normalized_text = normalize_persian_for_training(raw_text)
            if not normalized_text:
                raise UnsupportedTranscriptError("empty after normalization")
        except UnsupportedTranscriptError as exc:
            rejected_rows.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "path": rel_path,
                    "sentence": raw_text,
                    "reason": str(exc),
                }
            )
            continue

        candidates.append(
            {
                "row_index": row_index,
                "sample_id": sample_id,
                "rel_path": rel_path,
                "client_id": client_id,
                "raw_text": raw_text,
                "normalized_text": normalized_text,
            }
        )

    num_candidates = len(candidates)
    print(
        f"[{split}] Text check done in {time.monotonic() - t0:.1f}s -> "
        f"{num_candidates:,} audio files to scan ({len(rejected_rows):,} text-rejected). "
        f"Starting audio scan with num_jobs={num_jobs}...",
        flush=True,
    )

    # Phase 2: Audio metadata inspection (parallelized if num_jobs > 1)
    scan_start = time.monotonic()
    data_root_str = str(data_root)
    clips_dir_str = str(clips_dir)
    tasks = [
        (
            data_root_str,
            clips_dir_str,
            item["rel_path"],
            item["sample_id"],
            sampling_rate,
        )
        for item in candidates
    ]

    def _consume(results_iter):
        for idx, (item, (recording, audio_path_str, err)) in enumerate(
            zip(candidates, results_iter), start=1
        ):
            if err is not None or recording is None:
                rejected_rows.append(
                    {
                        "row_index": item["row_index"],
                        "sample_id": item["sample_id"],
                        "path": audio_path_str,
                        "sentence": item["raw_text"],
                        "reason": err or "unknown audio error",
                    }
                )
            else:
                duration = float(recording.duration)
                if min_duration_s > 0 and duration < min_duration_s:
                    rejected_rows.append(
                        {
                            "row_index": item["row_index"],
                            "sample_id": item["sample_id"],
                            "path": audio_path_str,
                            "sentence": item["raw_text"],
                            "reason": f"duration {duration:.3f}s below minimum",
                        }
                    )
                elif max_duration_s > 0 and duration > max_duration_s:
                    rejected_rows.append(
                        {
                            "row_index": item["row_index"],
                            "sample_id": item["sample_id"],
                            "path": audio_path_str,
                            "sentence": item["raw_text"],
                            "reason": f"duration {duration:.3f}s above maximum",
                        }
                    )
                else:
                    recordings.append(recording)
                    supervisions.append(
                        SupervisionSegment(
                            id=item["sample_id"],
                            recording_id=item["sample_id"],
                            start=0.0,
                            duration=duration,
                            channel=recording.channel_ids[0],
                            text=item["normalized_text"],
                            language="fa",
                            speaker=item["client_id"] or None,
                        )
                    )
                    audio_path = Path(audio_path_str)
                    try:
                        audio_path_stored = str(audio_path.relative_to(data_root))
                    except ValueError:
                        audio_path_stored = audio_path_str
                    metadata_rows.append(
                        {
                            "sample_id": item["sample_id"],
                            "split": split,
                            "audio_path": audio_path_stored,
                            "duration_s": duration,
                            "sampling_rate": int(recording.sampling_rate),
                            "num_channels": int(recording.num_channels),
                            "audio_channel_policy": "first_channel",
                            "selected_channel": int(recording.channel_ids[0]),
                            "client_id": item["client_id"],
                            "text_raw": item["raw_text"],
                            "text_normalized": item["normalized_text"],
                            "normalization_version": NORMALIZATION_VERSION,
                        }
                    )

            if (log_every > 0 and idx % log_every == 0) or idx == num_candidates:
                elapsed = max(time.monotonic() - scan_start, 1e-6)
                rate = idx / elapsed
                eta_min = ((num_candidates - idx) / rate) / 60.0 if rate > 0 else 0.0
                pct = 100.0 * idx / max(num_candidates, 1)
                print(
                    f"[{split}] {idx:,}/{num_candidates:,} ({pct:5.1f}%) | "
                    f"accepted={len(recordings):,} rejected={len(rejected_rows):,} | "
                    f"{rate:5.1f} files/s | elapsed={elapsed/60.0:.1f}m | ETA={eta_min:.1f}m",
                    flush=True,
                )

    if num_jobs > 1 and num_candidates > 0:
        with mp.Pool(processes=num_jobs) as pool:
            _consume(pool.imap(_inspect_audio_worker, tasks, chunksize=16))
    else:
        _consume((_inspect_audio_worker(t) for t in tasks))

    if not recordings:
        raise RuntimeError(
            f"No valid recordings were prepared for split={split} from {source_tsv}"
        )

    print(
        f"[{split}] Building and validating Lhotse manifests ({len(recordings):,} recordings)...",
        flush=True,
    )
    recording_set = RecordingSet.from_recordings(recordings)
    supervision_set = SupervisionSet.from_segments(supervisions)
    recording_set, supervision_set = fix_manifests(recording_set, supervision_set)
    validate_recordings_and_supervisions(recording_set, supervision_set)
    cuts = CutSet.from_manifests(recordings=recording_set, supervisions=supervision_set)

    recording_to_cut_id = {cut.recording_id: cut.id for cut in cuts}
    for item in metadata_rows:
        item["cut_id"] = recording_to_cut_id[item["sample_id"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    recording_set.to_file(output_dir / f"recordings_{split}.jsonl.gz")
    supervision_set.to_file(output_dir / f"supervisions_{split}.jsonl.gz")
    cuts.to_file(output_dir / f"cuts_{split}.jsonl.gz")
    pd.DataFrame(metadata_rows).to_csv(
        output_dir / f"metadata_{split}.tsv",
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )
    pd.DataFrame(
        rejected_rows, columns=["row_index", "sample_id", "path", "sentence", "reason"]
    ).to_csv(
        output_dir / f"rejected_{split}.tsv",
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )

    print(
        f"[{split}] Saved manifests successfully in {(time.monotonic() - t0)/60.0:.1f}m total.",
        flush=True,
    )
    return {
        "split": split,
        "source_tsv": str(source_tsv),
        "source_rows": int(len(df)),
        "accepted_rows": len(recordings),
        "rejected_rows": len(rejected_rows),
        "total_duration_hours": round(sum(r.duration for r in recordings) / 3600.0, 4),
        "cuts_manifest": str(output_dir / f"cuts_{split}.jsonl.gz"),
        "metadata_manifest": str(output_dir / f"metadata_{split}.tsv"),
        "normalization_version": NORMALIZATION_VERSION,
        "target_sampling_rate": sampling_rate,
        "multichannel_recordings_using_first_channel": sum(
            1 for recording in recordings if recording.num_channels > 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Common Voice Persian into Lhotse manifests for icefall."
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Common Voice language directory containing train/dev/test TSVs and clips/.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--min-duration", type=float, default=0.0)
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="0 disables duration filtering; avoid filtering eval data unless policy requires it.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=16000,
        help="Target sampling rate expected by the Fbank frontend.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "dev", "test"),
        default=["train", "dev", "test"],
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=4,
        help="Number of parallel CPU workers for audio metadata inspection.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1000,
        help="Print progress every N audio files.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.sampling_rate <= 0:
        raise ValueError("sampling-rate must be positive")
    if args.min_duration < 0 or args.max_duration < 0:
        raise ValueError("duration limits cannot be negative")
    if args.max_duration > 0 and args.min_duration > args.max_duration:
        raise ValueError("min-duration cannot exceed max-duration")
    if args.num_jobs < 1:
        raise ValueError("num-jobs must be >= 1")

    data_root = args.data_root.resolve()
    clips_dir = detect_clips_dir(data_root, args.clips_dir)
    output_dir = args.output_dir.resolve()
    summaries = []
    for split in args.splits:
        source = find_split_tsv(data_root, split)
        if source is None:
            logging.warning("No TSV found for split=%s; skipping", split)
            continue
        summary = prepare_split(
            data_root,
            clips_dir,
            source,
            split,
            output_dir,
            args.min_duration,
            args.max_duration,
            args.sampling_rate,
            num_jobs=args.num_jobs,
            log_every=args.log_every,
        )
        summaries.append(summary)
        logging.info("%s", json.dumps(summary, ensure_ascii=False))

    if not summaries:
        raise RuntimeError("No Common Voice split was prepared.")

    speaker_sets = {}
    for split in ("train", "dev", "test"):
        metadata = output_dir / f"metadata_{split}.tsv"
        if metadata.exists():
            part = pd.read_csv(metadata, sep="\t", keep_default_na=False)
            speaker_sets[split] = set(
                part.loc[part.client_id.ne(""), "client_id"].astype(str)
            )
    overlap = {}
    names = list(speaker_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap[f"{left}__{right}"] = len(speaker_sets[left] & speaker_sets[right])
    report = {"summaries": summaries, "speaker_overlap_counts": overlap}
    with open(output_dir / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
