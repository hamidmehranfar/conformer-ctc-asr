from __future__ import annotations

import argparse
import csv
import json
import logging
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
from persian_text import NORMALIZATION_VERSION, UnsupportedTranscriptError, normalize_persian_for_training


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


def prepare_split(
    data_root: Path,
    clips_dir: Path,
    source_tsv: Path,
    split: str,
    output_dir: Path,
    min_duration_s: float = 0.0,
    max_duration_s: float = 0.0,
    sampling_rate: int = 16000,
) -> dict:
    df = read_commonvoice_tsv(source_tsv)
    required = {"path", "sentence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_tsv} missing columns: {sorted(missing)}")

    recordings = []
    supervisions = []
    metadata_rows = []
    rejected_rows = []
    seen_ids: set[str] = set()

    for row_index, row in df.iterrows():
        rel_path = str(row["path"]).strip()
        client_id = str(row.get("client_id", "")).strip()
        raw_text = str(row["sentence"]).strip()
        sample_id = stable_sample_id(rel_path, client_id)
        if not rel_path or not raw_text:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": rel_path, "sentence": raw_text, "reason": "empty path or transcript"})
            continue
        if sample_id in seen_ids:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": rel_path, "sentence": raw_text, "reason": "duplicate sample_id"})
            continue
        seen_ids.add(sample_id)

        try:
            normalized_text = normalize_persian_for_training(raw_text)
            if not normalized_text:
                raise UnsupportedTranscriptError("empty after normalization")
        except UnsupportedTranscriptError as exc:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": rel_path, "sentence": raw_text, "reason": str(exc)})
            continue

        audio_path = resolve_audio_path(data_root, clips_dir, rel_path)
        if not audio_path.is_file():
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": str(audio_path), "sentence": raw_text, "reason": "audio file not found"})
            continue

        try:
            recording = Recording.from_file(str(audio_path), recording_id=sample_id)
        except Exception as exc:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": str(audio_path), "sentence": raw_text, "reason": f"audio metadata/read error: {exc}"})
            continue

        # Match the original pipeline's 16 kHz model input. Lhotse records this
        # as a lazy ResampledSource, so the source file is not copied or rewritten.
        if recording.sampling_rate != sampling_rate:
            recording = recording.resample(sampling_rate)

        duration = float(recording.duration)
        if min_duration_s > 0 and duration < min_duration_s:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": str(audio_path), "sentence": raw_text, "reason": f"duration {duration:.3f}s below minimum"})
            continue
        if max_duration_s > 0 and duration > max_duration_s:
            rejected_rows.append({"row_index": row_index, "sample_id": sample_id, "path": str(audio_path), "sentence": raw_text, "reason": f"duration {duration:.3f}s above maximum"})
            continue

        recordings.append(recording)
        supervisions.append(
            SupervisionSegment(
                id=sample_id,
                recording_id=sample_id,
                start=0.0,
                duration=duration,
                channel=recording.channel_ids[0],
                text=normalized_text,
                language="fa",
                speaker=client_id or None,
            )
        )
        try:
            audio_path_stored = str(audio_path.relative_to(data_root))
        except ValueError:
            audio_path_stored = str(audio_path)
        metadata_rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "audio_path": audio_path_stored,
                "duration_s": duration,
                "sampling_rate": int(recording.sampling_rate),
                "num_channels": int(recording.num_channels),
                "audio_channel_policy": "first_channel",
                "selected_channel": int(recording.channel_ids[0]),
                "client_id": client_id,
                "text_raw": raw_text,
                "text_normalized": normalized_text,
                "normalization_version": NORMALIZATION_VERSION,
            }
        )

    if not recordings:
        raise RuntimeError(f"No valid recordings were prepared for split={split} from {source_tsv}")

    recording_set = RecordingSet.from_recordings(recordings)
    supervision_set = SupervisionSet.from_segments(supervisions)
    # Follow Lhotse recipe convention: repair and validate manifest consistency
    # before creating CutSets consumed by K2SpeechRecognitionDataset.
    recording_set, supervision_set = fix_manifests(recording_set, supervision_set)
    validate_recordings_and_supervisions(recording_set, supervision_set)
    cuts = CutSet.from_manifests(recordings=recording_set, supervisions=supervision_set)
    # Lhotse's default MonoCut ID is derived from recording ID, cut index and
    # channel (typically "<recording-id>-0-0"). Store the actual Cut ID rather
    # than assuming it equals the recording/sample ID.
    recording_to_cut_id = {cut.recording_id: cut.id for cut in cuts}
    for item in metadata_rows:
        item["cut_id"] = recording_to_cut_id[item["sample_id"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    recording_set.to_file(output_dir / f"recordings_{split}.jsonl.gz")
    supervision_set.to_file(output_dir / f"supervisions_{split}.jsonl.gz")
    cuts.to_file(output_dir / f"cuts_{split}.jsonl.gz")
    pd.DataFrame(metadata_rows).to_csv(output_dir / f"metadata_{split}.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    pd.DataFrame(rejected_rows, columns=["row_index", "sample_id", "path", "sentence", "reason"]).to_csv(
        output_dir / f"rejected_{split}.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8"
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
    parser = argparse.ArgumentParser(description="Prepare Common Voice Persian into Lhotse manifests for icefall.")
    parser.add_argument("--data-root", required=True, type=Path, help="Common Voice language directory containing train/dev/test TSVs and clips/.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--min-duration", type=float, default=0.0)
    parser.add_argument("--max-duration", type=float, default=0.0, help="0 disables duration filtering; avoid filtering eval data unless policy requires it.")
    parser.add_argument("--sampling-rate", type=int, default=16000, help="Target sampling rate expected by the Fbank frontend.")
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["train", "dev", "test"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.sampling_rate <= 0:
        raise ValueError("sampling-rate must be positive")
    if args.min_duration < 0 or args.max_duration < 0:
        raise ValueError("duration limits cannot be negative")
    if args.max_duration > 0 and args.min_duration > args.max_duration:
        raise ValueError("min-duration cannot exceed max-duration")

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
        )
        summaries.append(summary)
        logging.info("%s", json.dumps(summary, ensure_ascii=False))

    if not summaries:
        raise RuntimeError("No Common Voice split was prepared.")

    # Record speaker overlap as an audit report. Do not silently alter the official splits.
    speaker_sets = {}
    for split in ("train", "dev", "test"):
        metadata = output_dir / f"metadata_{split}.tsv"
        if metadata.exists():
            part = pd.read_csv(metadata, sep="\t", keep_default_na=False)
            speaker_sets[split] = set(part.loc[part.client_id.ne(""), "client_id"].astype(str))
    overlap = {}
    names = list(speaker_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap[f"{left}__{right}"] = len(speaker_sets[left] & speaker_sets[right])
    report = {"summaries": summaries, "speaker_overlap_counts": overlap}
    with open(output_dir / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
