#!/usr/bin/env python3
"""Utilities for Dynamic Data Pruning (DDP-ASR) on Lhotse/icefall batches.

The paper applies temporal dropping to raw waveform samples. This recipe consumes
precomputed/on-the-fly Fbank features, so the optional point/chunk dropping is an
explicit adaptation to Fbank time frames (10 ms per frame by default), not a
bit-for-bit reproduction of waveform-sample dropping.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch


@dataclass
class TimeDropStats:
    utterances: int = 0
    original_frames: int = 0
    kept_frames: int = 0
    constrained_utterances: int = 0

    @property
    def keep_ratio(self) -> float:
        if self.original_frames <= 0:
            return 1.0
        return float(self.kept_frames / self.original_frames)

    def add(self, original: int, kept: int, constrained: bool) -> None:
        self.utterances += 1
        self.original_frames += int(original)
        self.kept_frames += int(kept)
        self.constrained_utterances += int(bool(constrained))

    def as_dict(self) -> dict:
        return {
            "utterances": self.utterances,
            "original_frames": self.original_frames,
            "kept_frames": self.kept_frames,
            "dropped_frames": self.original_frames - self.kept_frames,
            "realized_keep_ratio": self.keep_ratio,
            "ctc_constrained_utterances": self.constrained_utterances,
        }


class UtteranceLossCollector:
    """Accumulate detached per-utterance CTC losses with a single epoch-end D2H copy."""

    def __init__(self) -> None:
        self.sample_ids: list[str] = []
        self.target_token_counts: list[int] = []
        self.loss_tensors: list[torch.Tensor] = []

    def add(
        self,
        sample_ids: Sequence[str],
        losses: torch.Tensor,
        target_token_counts: Sequence[int],
    ) -> None:
        if len(sample_ids) != losses.numel() or len(sample_ids) != len(
            target_token_counts
        ):
            raise ValueError(
                "Per-utterance score dimensions do not match: "
                f"ids={len(sample_ids)}, losses={losses.numel()}, "
                f"targets={len(target_token_counts)}"
            )
        self.sample_ids.extend(str(x) for x in sample_ids)
        self.target_token_counts.extend(int(x) for x in target_token_counts)
        # detach() prevents retaining the training graph. The score tensors are
        # tiny (one scalar per utterance), so keep them on device until epoch end.
        self.loss_tensors.append(losses.detach().float())

    def to_dataframe(self, normalization: str = "raw") -> pd.DataFrame:
        if normalization not in {"raw", "per_token"}:
            raise ValueError("normalization must be 'raw' or 'per_token'")
        if not self.sample_ids:
            return pd.DataFrame(
                columns=[
                    "sample_id",
                    "ctc_loss_nats",
                    "target_tokens",
                    "selection_score",
                ]
            )
        losses = torch.cat(self.loss_tensors).detach().float().cpu().numpy()
        tokens = np.asarray(self.target_token_counts, dtype=np.int64)
        per_token = losses / np.maximum(tokens, 1)
        scores = losses if normalization == "raw" else per_token
        return pd.DataFrame(
            {
                "sample_id": self.sample_ids,
                "ctc_loss_nats": losses,
                "target_tokens": tokens,
                "ctc_loss_nats_per_token": per_token,
                "selection_score": scores,
            }
        )


def cut_ids_in_encoded_order(
    supervisions: dict, encoded_segments: torch.Tensor
) -> list[str]:
    """Map encode_supervisions()' sorted segments back to their Lhotse Cut IDs."""
    sequence_indices = supervisions["sequence_idx"].detach().cpu().tolist()
    cuts = supervisions.get("cut")
    if cuts is None:
        raise RuntimeError(
            "DDP loss-based selection requires K2SpeechRecognitionDataset(return_cuts=True)"
        )
    if len(cuts) != len(sequence_indices):
        raise RuntimeError(
            "Expected one Lhotse Cut per Common Voice supervision: "
            f"cuts={len(cuts)}, supervisions={len(sequence_indices)}"
        )

    sequence_to_id: dict[int, str] = {}
    for sequence_idx, cut in zip(sequence_indices, cuts):
        sequence_idx = int(sequence_idx)
        if sequence_idx in sequence_to_id:
            raise RuntimeError(
                "Multiple supervisions refer to one Cut. The DDP-ASR score collector "
                "currently expects one utterance supervision per Common Voice Cut."
            )
        sequence_to_id[sequence_idx] = str(cut.id)

    encoded_sequence_indices = encoded_segments[:, 0].detach().cpu().tolist()
    try:
        return [sequence_to_id[int(idx)] for idx in encoded_sequence_indices]
    except KeyError as exc:
        raise RuntimeError(
            f"No Cut ID found for encoded sequence_idx={exc.args[0]}"
        ) from exc


def _encoder_output_length(input_frames: int, subsampling_factor: int) -> int:
    """Conservative output-length estimate matching train.py CTC-feasibility filtering."""
    # The existing recipe conservatively removes two boundary frames before
    # applying the two stride-2 Conv2dSubsampling operations.
    t = max(0, int(input_frames) - 2)
    if subsampling_factor == 4:
        if t <= 0:
            return 0
        t = (t - 1) // 2
        if t <= 0:
            return 0
        t = (t - 1) // 2
        return max(0, t)
    return max(0, t // subsampling_factor)


def _minimum_input_frames(token_ids: Sequence[int], subsampling_factor: int) -> int:
    """Find the minimum Fbank length that can still align the CTC target.

    This is the inverse of _encoder_output_length(). For the recipe's factor-4
    two-stage stride-2 subsampling, the conservative minimum is 4 * (L + R) + 5.
    """
    if not token_ids:
        return 1
    repeated = sum(a == b for a, b in zip(token_ids, token_ids[1:]))
    required_output = len(token_ids) + repeated
    if subsampling_factor == 4:
        return 4 * required_output + 5
    return subsampling_factor * required_output + 5


def _point_keep_indices(
    length: int, keep_length: int, device: torch.device
) -> torch.Tensor:
    if keep_length >= length:
        return torch.arange(length, device=device)
    return torch.randperm(length, device=device)[:keep_length].sort().values


def _chunk_keep_indices(
    length: int,
    keep_length: int,
    chunk_frames: int,
    device: torch.device,
) -> torch.Tensor:
    """Drop random non-overlapping contiguous frame chunks, preserving order."""
    if keep_length >= length:
        return torch.arange(length, device=device)
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")

    keep_mask = torch.ones(length, dtype=torch.bool, device=device)
    remaining_to_drop = length - keep_length
    num_chunks = (length + chunk_frames - 1) // chunk_frames
    chunk_order = np.random.permutation(num_chunks).tolist()

    for chunk_index in chunk_order:
        if remaining_to_drop <= 0:
            break
        block_start = chunk_index * chunk_frames
        block_end = min(length, block_start + chunk_frames)
        block_length = block_end - block_start
        drop_length = min(block_length, remaining_to_drop)
        if drop_length == block_length:
            drop_start = block_start
        else:
            max_offset = block_length - drop_length
            offset = int(np.random.randint(max_offset + 1))
            drop_start = block_start + offset
        keep_mask[drop_start : drop_start + drop_length] = False
        remaining_to_drop -= drop_length

    indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    if indices.numel() != keep_length:
        raise RuntimeError(
            f"Chunk dropping kept {indices.numel()} frames; expected {keep_length}"
        )
    return indices


def apply_time_wise_dropping(
    features: torch.Tensor,
    supervisions: dict,
    *,
    method: str,
    keep_ratio: float,
    chunk_frames: int,
    graph_compiler,
    subsampling_factor: int = 4,
) -> tuple[torch.Tensor, dict, TimeDropStats]:
    """Apply point- or chunk-wise dropping to Fbank frames for each audio Cut.

    Input features have shape (B, T, F). A single Common Voice supervision is
    expected per Cut. Removed frames are physically compacted out (not merely
    zero-masked), so the Conformer processes a genuinely shorter sequence.
    Supervision start_frame/num_frames are adjusted accordingly.

    CTC feasibility is preserved conservatively: no utterance is shortened below
    the input length required for its target tokens after Conformer subsampling.
    """
    if method not in {"point", "chunk"}:
        raise ValueError("method must be 'point' or 'chunk'")
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1]")
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    if features.ndim != 3:
        raise ValueError(
            f"Expected features with shape (B,T,F), got {tuple(features.shape)}"
        )

    sequence_indices = supervisions["sequence_idx"].detach().cpu().tolist()
    starts = supervisions["start_frame"].detach().cpu().tolist()
    lengths = supervisions["num_frames"].detach().cpu().tolist()
    texts = list(supervisions["text"])
    batch_size, padded_time, feature_dim = features.shape

    if not (
        len(sequence_indices) == len(starts) == len(lengths) == len(texts) == batch_size
    ):
        raise RuntimeError(
            "Time-wise dropping expects exactly one supervision per Cut: "
            f"batch={batch_size}, sequence_idx={len(sequence_indices)}, "
            f"start_frame={len(starts)}, num_frames={len(lengths)}, texts={len(texts)}"
        )
    if len(set(int(x) for x in sequence_indices)) != batch_size:
        raise RuntimeError(
            "Time-wise dropping does not support multiple supervisions per Cut"
        )

    # Tokenization order here matches the original supervision order, before
    # encode_supervisions() sorts by duration for k2.
    token_ids = graph_compiler.texts_to_ids(texts)
    if len(token_ids) != batch_size:
        raise RuntimeError(
            "Tokenizer returned a different number of targets than supervisions"
        )

    seq_info: dict[int, tuple[int, int, int]] = {}
    for seq_idx, start, length, ids in zip(
        sequence_indices, starts, lengths, token_ids
    ):
        seq_idx = int(seq_idx)
        start = int(start)
        length = int(length)
        if seq_idx < 0 or seq_idx >= batch_size:
            raise RuntimeError(
                f"Invalid sequence_idx={seq_idx} for batch size {batch_size}"
            )
        if start < 0 or length <= 0 or start + length > padded_time:
            raise RuntimeError(
                f"Invalid supervision segment for sequence {seq_idx}: "
                f"start={start}, length={length}, padded_time={padded_time}"
            )
        seq_info[seq_idx] = (
            start,
            length,
            _minimum_input_frames(ids, subsampling_factor),
        )

    kept_by_sequence: dict[int, torch.Tensor] = {}
    stats = TimeDropStats()
    for seq_idx in range(batch_size):
        start, length, min_required = seq_info[seq_idx]
        # Do not let a temporal pruning operation make the CTC target infeasible.
        feasible_min = min(length, min_required)
        requested_keep = max(feasible_min, int(round(length * keep_ratio)))
        requested_keep = min(length, requested_keep)
        constrained = requested_keep > int(round(length * keep_ratio))

        if method == "point":
            local_indices = _point_keep_indices(length, requested_keep, features.device)
        else:
            local_indices = _chunk_keep_indices(
                length, requested_keep, chunk_frames, features.device
            )
        kept_by_sequence[seq_idx] = local_indices + start
        stats.add(length, requested_keep, constrained)

    max_kept = max(int(idx.numel()) for idx in kept_by_sequence.values())
    compacted = features.new_zeros((batch_size, max_kept, feature_dim))
    new_lengths = supervisions["num_frames"].clone()
    new_starts = supervisions["start_frame"].clone()

    # `sequence_idx` maps a supervision to a row of the feature tensor.
    for sup_index, seq_idx in enumerate(sequence_indices):
        seq_idx = int(seq_idx)
        indices = kept_by_sequence[seq_idx]
        kept = features[seq_idx].index_select(0, indices)
        compacted[seq_idx, : kept.size(0)] = kept
        new_lengths[sup_index] = int(kept.size(0))
        new_starts[sup_index] = 0

    updated_supervisions = dict(supervisions)
    updated_supervisions["num_frames"] = new_lengths
    updated_supervisions["start_frame"] = new_starts
    return compacted, updated_supervisions, stats


def save_rank_loss_scores(
    collector: UtteranceLossCollector,
    output_path: Path,
    normalization: str,
) -> int:
    """Write one rank's per-utterance loss scores and return number of rows."""
    frame = collector.to_dataframe(normalization=normalization)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, sep="\t", index=False)
    return len(frame)


def merge_and_update_loss_scores(
    rank_paths: Sequence[Path],
    latest_path: Path,
    snapshot_path: Path,
) -> dict:
    """Merge this epoch's rank scores into the persistent latest score table.

    The newest score replaces the previous score for a sample. Samples not
    selected in the current epoch retain their latest known score (stale score),
    which is necessary for pruning a full dataset while only scoring the selected
    subset in each epoch.
    """
    frames = []
    for path in rank_paths:
        if path.is_file() and path.stat().st_size > 0:
            df = pd.read_csv(
                path,
                sep="\t",
                dtype={"sample_id": str},
            )
            if not df.empty:
                frames.append(df)
    if not frames:
        raise RuntimeError("No per-utterance CTC loss scores were written by any rank")

    current = pd.concat(frames, ignore_index=True)
    current["selection_score"] = pd.to_numeric(
        current["selection_score"], errors="coerce"
    )
    current = current[np.isfinite(current["selection_score"].to_numpy(dtype=float))]
    current = current.groupby("sample_id", as_index=False).agg(
        {
            "ctc_loss_nats": "mean",
            "target_tokens": "mean",
            "ctc_loss_nats_per_token": "mean",
            "selection_score": "mean",
        }
    )
    if current.empty:
        raise RuntimeError(
            "All collected per-utterance CTC loss scores were non-finite"
        )

    if latest_path.is_file():
        previous = pd.read_csv(
            latest_path,
            sep="\t",
            dtype={"sample_id": str},
        )
        if not previous.empty:
            previous = previous.set_index("sample_id")
            current = current.set_index("sample_id")
            previous.update(current)
            new_ids = current.index.difference(previous.index)
            if len(new_ids):
                previous = pd.concat([previous, current.loc[new_ids]], axis=0)
            merged = previous.reset_index()
        else:
            merged = current.reset_index(drop=True)
    else:
        merged = current.reset_index(drop=True)

    merged = merged.sort_values("sample_id", kind="stable").reset_index(drop=True)
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = latest_path.with_suffix(latest_path.suffix + ".tmp")
    merged.to_csv(tmp_path, sep="\t", index=False)
    tmp_path.replace(latest_path)

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(snapshot_path, sep="\t", index=False)
    return {
        "updated_samples": int(current.shape[0]),
        "known_samples": int(merged.shape[0]),
        "latest_scores": str(latest_path),
        "snapshot": str(snapshot_path),
    }


def load_loss_scores(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t", keep_default_na=False)
    if not {"sample_id", "selection_score"}.issubset(df.columns):
        raise ValueError(f"Invalid DDP score table: {path}")
    scores = pd.to_numeric(df["selection_score"], errors="coerce")
    result = {
        str(sample_id): float(score)
        for sample_id, score in zip(df["sample_id"], scores)
        if np.isfinite(score)
    }
    if not result:
        raise RuntimeError(f"No finite loss scores in {path}")
    return result
