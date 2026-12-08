from __future__ import annotations

import argparse
from collections import Counter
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

REQUIRED_AUDIO_COLUMNS = {"path", "sentence"}

KNOWN_AUDIO_SPLITS = (
    "train",
    "dev",
    "test",
    "validated",
    "invalidated",
    "other",
)

SPLIT_TSV_CANDIDATES: dict[str, list[str]] = {
    "train": ["train.tsv"],
    "dev": ["dev.tsv", "validation.tsv"],
    "test": ["test.tsv"],
    "validated": ["validated.tsv"],
    "invalidated": ["invalidated.tsv"],
    "other": ["other.tsv"],
}

GENERATED_TSV_NAMES = {
    "validated_clean.tsv",
    "validated_removed_overlaps.tsv",
}
GENERATED_TSV_PREFIXES = ("metadata_", "rejected_")


def read_commonvoice_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype=str,
        encoding="utf-8-sig",
    )


def write_commonvoice_tsv(df: pd.DataFrame, path: Path) -> None:
    """Write a TSV compatible with read_commonvoice_tsv (QUOTE_NONE) without csv quote escaping issues."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [str(col) for col in df.columns]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(columns) + "\n")
        for row in df.itertuples(index=False, name=None):
            cells = [
                str(val).replace("\t", " ").replace("\r", " ").replace("\n", " ")
                for val in row
            ]
            f.write("\t".join(cells) + "\n")


def inspect_tsv_columns(path: Path) -> set[str]:
    try:
        header = pd.read_csv(
            path,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            nrows=0,
            dtype=str,
            encoding="utf-8-sig",
        )
        return set(header.columns)
    except pd.errors.EmptyDataError:
        return set()


def normalize_clip_name(raw_path: str) -> str:
    cleaned = str(raw_path).strip()
    return Path(cleaned).name if cleaned else ""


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
    candidates = SPLIT_TSV_CANDIDATES.get(split, [f"{split}.tsv"])
    for name in candidates:
        path = data_root / name
        if path.is_file():
            return path
    return None


def _is_generated_tsv(path: Path) -> bool:
    name = path.name
    return name in GENERATED_TSV_NAMES or name.startswith(GENERATED_TSV_PREFIXES)


def discover_audio_splits(
    data_root: Path,
    requested_splits: list[str],
) -> tuple[list[tuple[str, Path]], list[dict[str, str]]]:
    selected: list[tuple[str, Path]] = []
    skipped: list[dict[str, str]] = []
    seen_paths: set[Path] = set()

    def _try_add(split_name: str, tsv_path: Path) -> None:
        resolved = tsv_path.resolve()
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        cols = inspect_tsv_columns(tsv_path)
        missing = sorted(REQUIRED_AUDIO_COLUMNS - cols)
        if missing:
            reason = f"non-audio TSV (missing required columns: {', '.join(missing)})"
            logging.info("Skipping %s: %s", tsv_path.name, reason)
            skipped.append(
                {"tsv": str(tsv_path), "split": split_name, "reason": reason}
            )
            return
        selected.append((split_name, tsv_path))

    if "all" in requested_splits:
        # 1) Known official audio splits in deterministic order
        for split in KNOWN_AUDIO_SPLITS:
            path = find_split_tsv(data_root, split)
            if path is not None:
                _try_add(split, path)
        # 2) Any other TSV files in data_root (custom splits or non-audio TSVs)
        for tsv_path in sorted(data_root.glob("*.tsv")):
            if _is_generated_tsv(tsv_path):
                continue
            _try_add(tsv_path.stem, tsv_path)
    else:
        for split in dict.fromkeys(requested_splits):
            path = find_split_tsv(data_root, split)
            if path is None:
                logging.warning("No TSV found for split=%s; skipping", split)
                skipped.append(
                    {"tsv": f"{split}.tsv", "split": split, "reason": "file not found"}
                )
                continue
            _try_add(split, path)

    return selected, skipped


def build_clean_validated_tsv(
    data_root: Path,
    validated_tsv: Path,
    output_dir: Path,
    exclude_eval_speakers: bool = False,
    exclude_eval_sentences: bool = False,
) -> tuple[Path, dict]:
    """Remove dev/test overlapping clips (and optionally speakers/sentences) from validated.tsv."""
    t0 = time.monotonic()
    validated_df = read_commonvoice_tsv(validated_tsv)
    missing = REQUIRED_AUDIO_COLUMNS - set(validated_df.columns)
    if missing:
        raise ValueError(f"{validated_tsv} missing columns: {sorted(missing)}")

    eval_clips: dict[str, set[str]] = {"dev": set(), "test": set()}
    eval_speakers: dict[str, set[str]] = {"dev": set(), "test": set()}
    eval_sentences: dict[str, set[str]] = {"dev": set(), "test": set()}
    eval_sentence_ids: dict[str, set[str]] = {"dev": set(), "test": set()}
    eval_tsvs_used: dict[str, Optional[str]] = {"dev": None, "test": None}

    for eval_split in ("dev", "test"):
        eval_path = find_split_tsv(data_root, eval_split)
        if eval_path is None:
            logging.warning(
                "Eval TSV for split=%s not found under %s; cannot filter its overlaps from validated.tsv",
                eval_split,
                data_root,
            )
            continue
        eval_tsvs_used[eval_split] = str(eval_path)
        eval_df = read_commonvoice_tsv(eval_path)
        if "path" in eval_df.columns:
            eval_clips[eval_split] = {
                clip
                for clip in (normalize_clip_name(p) for p in eval_df["path"])
                if clip
            }
        if "client_id" in eval_df.columns:
            eval_speakers[eval_split] = {
                cid for cid in (str(c).strip() for c in eval_df["client_id"]) if cid
            }
        if "sentence" in eval_df.columns:
            eval_sentences[eval_split] = {
                s for s in (str(x).strip() for x in eval_df["sentence"]) if s
            }
        if "sentence_id" in eval_df.columns:
            eval_sentence_ids[eval_split] = {
                sid for sid in (str(x).strip() for x in eval_df["sentence_id"]) if sid
            }

    paths = validated_df["path"].tolist()
    client_ids = (
        validated_df["client_id"].tolist()
        if "client_id" in validated_df.columns
        else [""] * len(validated_df)
    )
    sentences = (
        validated_df["sentence"].tolist()
        if "sentence" in validated_df.columns
        else [""] * len(validated_df)
    )
    sentence_ids = (
        validated_df["sentence_id"].tolist()
        if "sentence_id" in validated_df.columns
        else [""] * len(validated_df)
    )

    keep_mask: list[bool] = []
    removed_records: list[dict[str, object]] = []
    reason_counts: Counter[str] = Counter()

    for idx, (raw_path, raw_client, raw_sent, raw_sent_id) in enumerate(
        zip(paths, client_ids, sentences, sentence_ids)
    ):
        clip_name = normalize_clip_name(raw_path)
        client_id = str(raw_client).strip()
        sentence = str(raw_sent).strip()
        sentence_id = str(raw_sent_id).strip()

        reasons: list[str] = []
        if clip_name and clip_name in eval_clips["dev"]:
            reasons.append("overlap_clip:dev")
        if clip_name and clip_name in eval_clips["test"]:
            reasons.append("overlap_clip:test")

        if exclude_eval_speakers and client_id:
            if client_id in eval_speakers["dev"]:
                reasons.append("overlap_speaker:dev")
            if client_id in eval_speakers["test"]:
                reasons.append("overlap_speaker:test")

        if exclude_eval_sentences:
            in_dev_sent = (sentence_id and sentence_id in eval_sentence_ids["dev"]) or (
                sentence and sentence in eval_sentences["dev"]
            )
            in_test_sent = (
                sentence_id and sentence_id in eval_sentence_ids["test"]
            ) or (sentence and sentence in eval_sentences["test"])
            if in_dev_sent:
                reasons.append("overlap_sentence:dev")
            if in_test_sent:
                reasons.append("overlap_sentence:test")

        if reasons:
            keep_mask.append(False)
            reason_str = ";".join(reasons)
            reason_counts[reason_str] += 1
            removed_records.append(
                {
                    "row_index": idx,
                    "path": str(raw_path).strip(),
                    "clip_name": clip_name,
                    "client_id": client_id,
                    "sentence": sentence,
                    "reason": reason_str,
                }
            )
        else:
            keep_mask.append(True)

    clean_df = validated_df.loc[keep_mask].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    clean_tsv_path = output_dir / "validated_clean.tsv"
    removed_tsv_path = output_dir / "validated_removed_overlaps.tsv"

    write_commonvoice_tsv(clean_df, clean_tsv_path)
    pd.DataFrame(
        removed_records,
        columns=["row_index", "path", "clip_name", "client_id", "sentence", "reason"],
    ).to_csv(
        removed_tsv_path,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )

    dedup_report = {
        "original_validated_tsv": str(validated_tsv),
        "clean_validated_tsv": str(clean_tsv_path),
        "removed_overlaps_tsv": str(removed_tsv_path),
        "eval_tsvs_used": eval_tsvs_used,
        "exclude_eval_speakers": exclude_eval_speakers,
        "exclude_eval_sentences": exclude_eval_sentences,
        "original_rows": int(len(validated_df)),
        "removed_rows": int(len(removed_records)),
        "remaining_rows": int(len(clean_df)),
        "removed_by_reason": dict(sorted(reason_counts.items())),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    print(
        f"[validated] Built {clean_tsv_path.name} in {dedup_report['elapsed_s']:.2f}s: "
        f"original={dedup_report['original_rows']:,} -> "
        f"removed={dedup_report['removed_rows']:,} -> "
        f"remaining={dedup_report['remaining_rows']:,}",
        flush=True,
    )
    return clean_tsv_path, dedup_report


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
    recording_cache: Optional[
        dict[tuple[str, str, int], tuple[Optional[Recording], str, Optional[str]]]
    ] = None,
) -> dict:
    t0 = time.monotonic()
    df = read_commonvoice_tsv(source_tsv)
    missing = REQUIRED_AUDIO_COLUMNS - set(df.columns)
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
    data_root_str = str(data_root)
    clips_dir_str = str(clips_dir)

    tasks: list[tuple[str, str, str, str, int]] = []
    cache_hits = 0
    for item in candidates:
        cache_key = (item["rel_path"], item["sample_id"], sampling_rate)
        if recording_cache is not None and cache_key in recording_cache:
            cache_hits += 1
        else:
            tasks.append(
                (
                    data_root_str,
                    clips_dir_str,
                    item["rel_path"],
                    item["sample_id"],
                    sampling_rate,
                )
            )

    print(
        f"[{split}] Text check done in {time.monotonic() - t0:.1f}s -> "
        f"{num_candidates:,} audio candidates ({len(rejected_rows):,} text-rejected, "
        f"{cache_hits:,} cached, {len(tasks):,} to scan). "
        f"Starting audio scan with num_jobs={num_jobs}...",
        flush=True,
    )

    # Phase 2: Audio metadata inspection (parallelized if num_jobs > 1)
    scan_start = time.monotonic()

    def _iter_results(pool_iter):
        for item in candidates:
            cache_key = (item["rel_path"], item["sample_id"], sampling_rate)
            if recording_cache is not None and cache_key in recording_cache:
                yield recording_cache[cache_key]
            else:
                result = next(pool_iter)
                if recording_cache is not None:
                    recording_cache[cache_key] = result
                yield result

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

    if num_jobs > 1 and tasks:
        with mp.Pool(processes=num_jobs) as pool:
            _consume(
                _iter_results(pool.imap(_inspect_audio_worker, tasks, chunksize=16))
            )
    else:
        _consume(_iter_results((_inspect_audio_worker(t) for t in tasks)))

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rejected_rows, columns=["row_index", "sample_id", "path", "sentence", "reason"]
    ).to_csv(
        output_dir / f"rejected_{split}.tsv",
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )

    if not recordings:
        logging.warning(
            "No valid recordings were prepared for split=%s from %s (rejected=%d)",
            split,
            source_tsv,
            len(rejected_rows),
        )
        return {
            "split": split,
            "source_tsv": str(source_tsv),
            "source_rows": int(len(df)),
            "accepted_rows": 0,
            "rejected_rows": len(rejected_rows),
            "total_duration_hours": 0.0,
            "cuts_manifest": None,
            "metadata_manifest": None,
            "normalization_version": NORMALIZATION_VERSION,
            "target_sampling_rate": sampling_rate,
            "multichannel_recordings_using_first_channel": 0,
        }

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
        description="Prepare Common Voice Persian TSVs into Lhotse manifests for icefall."
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Common Voice language directory containing TSV files and clips/.",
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
        default=["all"],
        help=(
            "Splits to prepare (e.g. train dev test validated invalidated other) "
            "or 'all' to prepare every audio-clip TSV found under --data-root."
        ),
    )
    parser.add_argument(
        "--keep-eval-in-validated",
        action="store_true",
        help="Disable removing dev/test overlapping clips from validated.tsv.",
    )
    parser.add_argument(
        "--exclude-eval-speakers",
        action="store_true",
        help="When cleaning validated.tsv, also remove all clips from speakers (client_id) present in dev/test.",
    )
    parser.add_argument(
        "--exclude-eval-sentences",
        action="store_true",
        help="When cleaning validated.tsv, also remove all clips whose sentence/sentence_id appears in dev/test.",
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

    selected_splits, skipped_tsvs = discover_audio_splits(data_root, args.splits)
    if not selected_splits:
        raise RuntimeError(
            f"No audio-clip TSVs with columns {sorted(REQUIRED_AUDIO_COLUMNS)} found under {data_root}"
        )

    logging.info(
        "Audio splits queued for preparation: %s",
        [split for split, _ in selected_splits],
    )

    recording_cache: dict[
        tuple[str, str, int], tuple[Optional[Recording], str, Optional[str]]
    ] = {}
    summaries = []
    validated_dedup_report: Optional[dict] = None

    for split, source in selected_splits:
        effective_source = source
        if split == "validated" and not args.keep_eval_in_validated:
            effective_source, validated_dedup_report = build_clean_validated_tsv(
                data_root=data_root,
                validated_tsv=source,
                output_dir=output_dir,
                exclude_eval_speakers=args.exclude_eval_speakers,
                exclude_eval_sentences=args.exclude_eval_sentences,
            )

        summary = prepare_split(
            data_root,
            clips_dir,
            effective_source,
            split,
            output_dir,
            args.min_duration,
            args.max_duration,
            args.sampling_rate,
            num_jobs=args.num_jobs,
            log_every=args.log_every,
            recording_cache=recording_cache,
        )
        summaries.append(summary)
        logging.info("%s", json.dumps(summary, ensure_ascii=False))

    if not any(s["accepted_rows"] > 0 for s in summaries):
        raise RuntimeError("No Common Voice split produced any valid recordings.")

    speaker_sets: dict[str, set[str]] = {}
    sample_sets: dict[str, set[str]] = {}
    clip_sets: dict[str, set[str]] = {}
    all_report_splits = list(KNOWN_AUDIO_SPLITS) + [
        s["split"] for s in summaries if s["split"] not in KNOWN_AUDIO_SPLITS
    ]
    for split in dict.fromkeys(all_report_splits):
        metadata = output_dir / f"metadata_{split}.tsv"
        if metadata.exists():
            part = pd.read_csv(
                metadata,
                sep="\t",
                usecols=["sample_id", "client_id", "audio_path"],
                dtype=str,
                keep_default_na=False,
            )
            speaker_sets[split] = set(
                part.loc[part.client_id.ne(""), "client_id"].astype(str)
            )
            sample_sets[split] = set(
                part.loc[part.sample_id.ne(""), "sample_id"].astype(str)
            )
            clip_sets[split] = {
                clip
                for clip in (normalize_clip_name(p) for p in part["audio_path"])
                if clip
            }

    speaker_overlap = {}
    sample_overlap = {}
    clip_overlap = {}
    names = list(speaker_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            key = f"{left}__{right}"
            speaker_overlap[key] = len(speaker_sets[left] & speaker_sets[right])
            sample_overlap[key] = len(sample_sets[left] & sample_sets[right])
            clip_overlap[key] = len(clip_sets[left] & clip_sets[right])

    report = {
        "summaries": summaries,
        "validated_deduplication": validated_dedup_report,
        "skipped_non_audio_tsvs": skipped_tsvs,
        "clip_overlap_counts": clip_overlap,
        "sample_overlap_counts": sample_overlap,
        "speaker_overlap_counts": speaker_overlap,
    }
    with open(output_dir / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
