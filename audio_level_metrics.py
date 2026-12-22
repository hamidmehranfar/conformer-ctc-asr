#!/usr/bin/env python3
"""Per-utterance (per audio file) diagnostics for the Persian icefall CTC recipe.

The main training objective in train.py remains frame-normalized for optimization.
This module computes separate, audio-level diagnostics: each Cut contributes one
observation, regardless of its duration or number of encoder frames.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Optional

import k2
import numpy as np
import torch
import torch.distributed as dist
from jiwer import process_words
from sentencepiece import SentencePieceProcessor

from icefall.utils import encode_supervisions, torch_autocast
from persian_text import normalize_persian_for_metric

_METRIC_FIELDS = (
    "num_audio",
    "ctc_count",
    "ctc_loss_sum",
    "ctc_loss_per_token_sum",
    "ctc_loss_per_frame_sum",
    "ctc_non_finite",
    "prob_count",
    "non_blank_prob_count",
    "entropy_sum",
    "non_blank_entropy_sum",
    "max_posterior_sum",
    "blank_posterior_sum",
    "blank_frame_ratio_sum",
    "wer_count",
    "wer_errors",
    "wer_ref_words",
    "wer_utterance_rate_sum",
    "wer_substitutions",
    "wer_deletions",
    "wer_insertions",
    "wer_hits",
)


def _greedy_decode_ids(frame_ids: list[int], blank_id: int) -> list[int]:
    """Collapse a single CTC path; a blank resets the repeat condition."""
    result: list[int] = []
    previous: Optional[int] = None
    for token_id in frame_ids:
        token_id = int(token_id)
        if token_id != blank_id and token_id != previous:
            result.append(token_id)
        previous = token_id
    return result


def _cut_metadata_by_sequence_idx(supervisions: dict) -> dict[int, dict[str, Any]]:
    """Map Lhotse batch sequence_idx to audio identity and metadata.

    K2SpeechRecognitionDataset(return_cuts=True) returns one Cut per supervision.
    Common Voice manifests contain one supervision per Cut; validate this so a
    score is never silently attached to the wrong audio file.
    """
    seq = supervisions["sequence_idx"].detach().cpu().tolist()
    cuts = supervisions.get("cut")
    if cuts is None:
        return {
            int(i): {
                "sample_id": f"sequence-{int(i)}",
                "audio_path": "",
                "speaker_id": "",
                "duration_s": "",
            }
            for i in seq
        }
    if len(cuts) != len(seq):
        raise RuntimeError(
            "Expected one returned Lhotse Cut per supervision: "
            f"len(cut)={len(cuts)}, len(sequence_idx)={len(seq)}. "
            "This evaluator is for Common Voice single-utterance Cuts."
        )
    mapping: dict[int, dict[str, Any]] = {}
    for sequence_idx, cut in zip(seq, cuts):
        key = int(sequence_idx)
        if key in mapping:
            raise RuntimeError(
                "A batch contains multiple supervisions for one Cut/sequence_idx. "
                "This per-audio evaluator expects one utterance supervision per Cut."
            )
        recording = getattr(cut, "recording", None)
        sources = getattr(recording, "sources", []) if recording is not None else []
        audio_path = ""
        if sources:
            audio_path = str(getattr(sources[0], "source", "") or "")
        cut_supervisions = getattr(cut, "supervisions", [])
        speaker_id = ""
        if cut_supervisions:
            speaker_id = str(getattr(cut_supervisions[0], "speaker", "") or "")
        mapping[key] = {
            "sample_id": str(cut.id),
            "audio_path": audio_path,
            "speaker_id": speaker_id,
            "duration_s": float(getattr(cut, "duration", 0.0) or 0.0),
        }
    return mapping


def _make_output_dir(base_dir: Path, phase: str, split_name: str) -> Path:
    path = base_dir / phase / split_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _merge_rank_shards(
    out_dir: Path, world_size: int, remove_shards: bool = True
) -> Optional[Path]:
    """Merge per-rank utterance TSV shards into one utterances.tsv file on rank 0."""
    shard_paths = [
        out_dir / f"utterances.rank-{r:05d}.tsv"
        for r in range(world_size)
        if (out_dir / f"utterances.rank-{r:05d}.tsv").is_file()
    ]
    if not shard_paths:
        return None
    merged_path = out_dir / "utterances.tsv"
    with open(merged_path, "w", encoding="utf-8", newline="") as out_f:
        for shard_idx, shard_path in enumerate(shard_paths):
            with open(shard_path, "r", encoding="utf-8", newline="") as in_f:
                header = in_f.readline()
                if shard_idx == 0 and header:
                    out_f.write(header)
                for line in in_f:
                    out_f.write(line)
    if remove_shards:
        for shard_path in shard_paths:
            shard_path.unlink(missing_ok=True)
    return merged_path


def _add_scalar_if_valid(writer, tag: str, value: Any, step: int) -> None:
    if writer is None or value is None:
        return
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return
    if np.isfinite(numeric):
        writer.add_scalar(tag, numeric, step)


def evaluate_audio_level(
    *,
    model: torch.nn.Module,
    loader,
    graph_compiler,
    sp: SentencePieceProcessor,
    device: torch.device,
    split_name: str,
    phase: str,
    output_dir: Path,
    rank: int = 0,
    world_size: int = 1,
    subsampling_factor: int = 4,
    output_beam: float = 20.0,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    compute_probability: bool = False,
    compute_ctc_loss: bool = False,
    compute_wer: bool = False,
    probability_top_k: int = 5,
    save_per_utterance: bool = True,
    remove_rank_shards: bool = True,
    normalize_metric_text: bool = True,
    tensorboard_writer=None,
    tensorboard_step: int = 0,
) -> dict[str, Any]:
    """Evaluate requested diagnostics with one output record per audio Cut.

    probability:
        For each audio, average frame posterior distributions over its valid output
        frames. Save top-k class probabilities per audio and aggregate the full
        vocabulary distribution by giving every audio one equal vote. Also report
        safe all-frame entropy, non-blank frame entropy, confidence, and
        blank-posterior summaries averaged per audio.

    ctc_loss:
        Run k2 CTC with reduction='none'. Report raw negative log-likelihood per
        audio, normalized per target SentencePiece token, and normalized per valid
        output encoder frame. Dataset means are arithmetic means over audio files.

    wer:
        Greedy CTC decode each audio and compute standard corpus WER from the sums
        of per-utterance substitutions/deletions/insertions and reference words.
        The mean utterance WER is also reported as a separate diagnostic.
    """
    if not any((compute_probability, compute_ctc_loss, compute_wer)):
        raise ValueError("At least one audio-level metric must be enabled.")
    if probability_top_k < 1:
        raise ValueError("probability_top_k must be >= 1")

    eval_model = model.module if hasattr(model, "module") else model
    was_training = eval_model.training
    eval_model.eval()

    blank_id = int(sp.piece_to_id("<blk>"))
    vocab_size = int(sp.get_piece_size())
    probability_distribution_sum = (
        torch.zeros(vocab_size, dtype=torch.float64, device=device)
        if compute_probability
        else None
    )
    totals = {key: 0.0 for key in _METRIC_FIELDS}

    out_dir = _make_output_dir(output_dir, phase, split_name)
    rank_path = out_dir / f"utterances.rank-{rank:05d}.tsv"
    fieldnames = [
        "sample_id",
        "audio_path",
        "speaker_id",
        "duration_s",
        "num_output_frames",
        "reference",
    ]
    if compute_ctc_loss:
        fieldnames += [
            "num_target_tokens",
            "ctc_loss_nats",
            "ctc_loss_nats_per_target_token",
            "ctc_loss_nats_per_frame",
        ]
    if compute_probability:
        fieldnames += [
            "mean_entropy_nats",
            "mean_non_blank_entropy_nats",
            "mean_max_posterior",
            "mean_blank_posterior",
            "blank_frame_ratio",
            "posterior_topk",
        ]
    if compute_wer:
        fieldnames += [
            "prediction",
            "reference_normalized",
            "prediction_normalized",
            "utterance_wer",
        ]

    writer_context = (
        open(rank_path, "w", encoding="utf-8", newline="")
        if save_per_utterance
        else None
    )
    csv_writer = None
    if writer_context is not None:
        csv_writer = csv.DictWriter(
            writer_context,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        csv_writer.writeheader()

    try:
        with torch.no_grad():
            for batch in loader:
                features = batch["inputs"].to(device, non_blocking=True)
                supervisions = batch["supervisions"]

                with torch_autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=bool(amp_enabled and device.type == "cuda"),
                ):
                    nnet_output, _, _ = eval_model(features, supervisions)

                # The official icefall Conformer returns log probabilities. Applying
                # log_softmax again is numerically safe and also supports a model
                # variant that returns unnormalized logits.
                log_probs = torch.log_softmax(nnet_output.float(), dim=-1)

                # encode_supervisions sorts segments and texts in the same order.
                segments, sorted_texts = encode_supervisions(
                    supervisions, subsampling_factor=subsampling_factor
                )
                segment_rows = segments.detach().cpu().tolist()
                if len(segment_rows) != len(sorted_texts):
                    raise RuntimeError(
                        "encode_supervisions returned inconsistent segment/text counts: "
                        f"{len(segment_rows)} vs {len(sorted_texts)}"
                    )
                cut_metadata_map = _cut_metadata_by_sequence_idx(supervisions)

                sorted_token_ids = None
                utt_losses_cpu: Optional[list[float]] = None
                target_token_lengths: Optional[list[int]] = None
                if compute_ctc_loss:
                    sorted_token_ids = graph_compiler.texts_to_ids(sorted_texts)
                    decoding_graph = graph_compiler.compile(sorted_token_ids)
                    dense_fsa_vec = k2.DenseFsaVec(
                        log_probs,
                        segments,
                        allow_truncate=subsampling_factor - 1,
                    )
                    utt_losses = k2.ctc_loss(
                        decoding_graph=decoding_graph,
                        dense_fsa_vec=dense_fsa_vec,
                        output_beam=output_beam,
                        reduction="none",
                        use_double_scores=True,
                    )
                    if utt_losses.numel() != len(sorted_texts):
                        raise RuntimeError(
                            "k2 returned a different number of CTC losses than utterances: "
                            f"{utt_losses.numel()} vs {len(sorted_texts)}"
                        )
                    utt_losses_cpu = utt_losses.detach().float().cpu().tolist()
                    target_token_lengths = [len(ids) for ids in sorted_token_ids]

                # One device->host transfer of argmax paths per batch, only when WER
                # is requested. This avoids one .item() synchronization per frame.
                argmax_cpu = (
                    log_probs.argmax(dim=-1).detach().cpu() if compute_wer else None
                )

                # Compute per-audio posterior summaries. These reduce the frame
                # axis within each audio before any dataset-level averaging.
                probability_rows: list[dict[str, Any]] = []
                if compute_probability:
                    batch_prob_stats: list[torch.Tensor] = []
                    batch_top_values: list[torch.Tensor] = []
                    batch_top_indices: list[torch.Tensor] = []
                    batch_mean_posteriors: list[torch.Tensor] = []
                    top_k = min(probability_top_k, vocab_size)

                    for seg_row in segment_rows:
                        sequence_idx, start_frame, num_frames = map(int, seg_row)
                        start = max(0, start_frame)
                        end = min(log_probs.size(1), start + max(0, num_frames))
                        frame_log_probs = log_probs[sequence_idx, start:end]
                        if frame_log_probs.numel() == 0:
                            nan = torch.full((), float("nan"), device=device)
                            batch_prob_stats.append(
                                torch.stack((nan, nan, nan, nan, nan))
                            )
                            batch_top_values.append(torch.zeros(top_k, device=device))
                            batch_top_indices.append(
                                torch.zeros(top_k, dtype=torch.long, device=device)
                            )
                            batch_mean_posteriors.append(
                                torch.zeros(vocab_size, device=device)
                            )
                            continue

                        probs = frame_log_probs.exp()
                        mean_probs = probs.mean(dim=0)
                        batch_mean_posteriors.append(mean_probs)
                        top_values, top_indices = torch.topk(mean_probs, k=top_k)
                        batch_top_values.append(top_values)
                        batch_top_indices.append(top_indices)

                        # Numerically safe Shannon entropy: avoid 0.0 * (-inf) = NaN.
                        entropy_terms = torch.where(
                            probs > 0,
                            probs * frame_log_probs,
                            torch.zeros_like(probs),
                        )
                        frame_entropies = -entropy_terms.sum(dim=-1)
                        entropy = frame_entropies.mean()

                        argmax_frames = frame_log_probs.argmax(dim=-1)
                        non_blank_mask = argmax_frames.ne(blank_id)
                        if non_blank_mask.any():
                            non_blank_entropy = frame_entropies[non_blank_mask].mean()
                        else:
                            non_blank_entropy = torch.full(
                                (), float("nan"), device=device
                            )

                        max_posterior = probs.max(dim=-1).values.mean()
                        blank_posterior = probs[:, blank_id].mean()
                        blank_frame_ratio = argmax_frames.eq(blank_id).float().mean()
                        batch_prob_stats.append(
                            torch.stack(
                                (
                                    entropy,
                                    non_blank_entropy,
                                    max_posterior,
                                    blank_posterior,
                                    blank_frame_ratio,
                                )
                            )
                        )

                    # Reduce all per-audio posterior vectors in one GPU operation,
                    # and perform only one host transfer for the batch diagnostics.
                    if batch_mean_posteriors:
                        means = torch.stack(batch_mean_posteriors)
                        probability_distribution_sum += means.sum(dim=0).to(
                            torch.float64
                        )
                        stats_cpu = (
                            torch.stack(batch_prob_stats).detach().cpu().tolist()
                        )
                        top_values_cpu = (
                            torch.stack(batch_top_values).detach().cpu().tolist()
                        )
                        top_indices_cpu = (
                            torch.stack(batch_top_indices).detach().cpu().tolist()
                        )
                    else:
                        stats_cpu, top_values_cpu, top_indices_cpu = [], [], []

                    for stats, token_values, token_indices in zip(
                        stats_cpu, top_values_cpu, top_indices_cpu
                    ):
                        (
                            entropy,
                            non_blank_entropy,
                            max_posterior,
                            blank_posterior,
                            blank_frame_ratio,
                        ) = map(float, stats)
                        topk = [
                            {
                                "token_id": int(token_id),
                                "token": sp.id_to_piece(int(token_id)),
                                "probability": float(probability),
                            }
                            for token_id, probability in zip(
                                token_indices, token_values
                            )
                        ]
                        probability_rows.append(
                            {
                                "entropy": entropy,
                                "non_blank_entropy": non_blank_entropy,
                                "max_posterior": max_posterior,
                                "blank_posterior": blank_posterior,
                                "blank_frame_ratio": blank_frame_ratio,
                                "topk": json.dumps(topk, ensure_ascii=False),
                            }
                        )

                for idx, (segment, reference) in enumerate(
                    zip(segment_rows, sorted_texts)
                ):
                    sequence_idx, start_frame, num_frames = map(int, segment)
                    start = max(0, start_frame)
                    end = min(log_probs.size(1), start + max(0, num_frames))
                    valid_out_frames = max(0, end - start)

                    cut_metadata = cut_metadata_map.get(
                        sequence_idx,
                        {
                            "sample_id": f"sequence-{sequence_idx}",
                            "audio_path": "",
                            "speaker_id": "",
                            "duration_s": "",
                        },
                    )
                    row: dict[str, Any] = {
                        **cut_metadata,
                        "num_output_frames": valid_out_frames,
                        "reference": reference,
                    }
                    totals["num_audio"] += 1

                    if compute_ctc_loss:
                        raw_loss = float(utt_losses_cpu[idx])
                        token_count = int(target_token_lengths[idx])
                        row["num_target_tokens"] = token_count
                        if np.isfinite(raw_loss):
                            per_token_loss = raw_loss / max(1, token_count)
                            per_frame_loss = raw_loss / max(1, valid_out_frames)
                            totals["ctc_count"] += 1
                            totals["ctc_loss_sum"] += raw_loss
                            totals["ctc_loss_per_token_sum"] += per_token_loss
                            totals["ctc_loss_per_frame_sum"] += per_frame_loss
                            row["ctc_loss_nats"] = raw_loss
                            row["ctc_loss_nats_per_target_token"] = per_token_loss
                            row["ctc_loss_nats_per_frame"] = per_frame_loss
                        else:
                            totals["ctc_non_finite"] += 1
                            row["ctc_loss_nats"] = ""
                            row["ctc_loss_nats_per_target_token"] = ""
                            row["ctc_loss_nats_per_frame"] = ""

                    if compute_probability:
                        prob_row = probability_rows[idx]
                        for source, target in (
                            ("entropy", "mean_entropy_nats"),
                            ("non_blank_entropy", "mean_non_blank_entropy_nats"),
                            ("max_posterior", "mean_max_posterior"),
                            ("blank_posterior", "mean_blank_posterior"),
                            ("blank_frame_ratio", "blank_frame_ratio"),
                        ):
                            value = float(prob_row[source])
                            row[target] = value if np.isfinite(value) else ""
                        row["posterior_topk"] = prob_row["topk"]
                        if np.isfinite(prob_row["entropy"]):
                            totals["prob_count"] += 1
                            totals["entropy_sum"] += prob_row["entropy"]
                            totals["max_posterior_sum"] += prob_row["max_posterior"]
                            totals["blank_posterior_sum"] += prob_row["blank_posterior"]
                            totals["blank_frame_ratio_sum"] += prob_row[
                                "blank_frame_ratio"
                            ]
                        if np.isfinite(prob_row["non_blank_entropy"]):
                            totals["non_blank_prob_count"] += 1
                            totals["non_blank_entropy_sum"] += prob_row[
                                "non_blank_entropy"
                            ]

                    if compute_wer:
                        frame_ids = (
                            argmax_cpu[sequence_idx, start:end].tolist()
                            if end > start
                            else []
                        )
                        predicted_ids = _greedy_decode_ids(frame_ids, blank_id)
                        prediction = sp.decode(predicted_ids).strip()
                        if normalize_metric_text:
                            reference_norm = normalize_persian_for_metric(reference)
                            prediction_norm = normalize_persian_for_metric(prediction)
                        else:
                            reference_norm = " ".join(str(reference).split())
                            prediction_norm = " ".join(str(prediction).split())
                        if reference_norm.strip():
                            word_result = process_words(reference_norm, prediction_norm)
                            substitutions = int(word_result.substitutions)
                            deletions = int(word_result.deletions)
                            insertions = int(word_result.insertions)
                            hits = int(word_result.hits)
                            reference_words = hits + substitutions + deletions
                            errors = substitutions + deletions + insertions
                            utterance_wer = (
                                float(errors) / reference_words
                                if reference_words > 0
                                else float("nan")
                            )
                        else:
                            substitutions = 0
                            deletions = 0
                            insertions = 0
                            hits = 0
                            reference_words = 0
                            errors = 0
                            utterance_wer = float("nan")

                        if reference_words > 0:
                            totals["wer_count"] += 1
                            totals["wer_errors"] += errors
                            totals["wer_ref_words"] += reference_words
                            totals["wer_utterance_rate_sum"] += utterance_wer
                            totals["wer_substitutions"] += substitutions
                            totals["wer_deletions"] += deletions
                            totals["wer_insertions"] += insertions
                            totals["wer_hits"] += hits
                        row["prediction"] = prediction
                        row["reference_normalized"] = reference_norm
                        row["prediction_normalized"] = prediction_norm
                        row["utterance_wer"] = (
                            100.0 * utterance_wer if np.isfinite(utterance_wer) else ""
                        )

                    if csv_writer is not None:
                        csv_writer.writerow(row)

    finally:
        if writer_context is not None:
            writer_context.close()
        eval_model.train(was_training)

    # Reduce scalar statistics across ranks. All ranks evaluate the same split
    # using Lhotse's distributed sampler; each Cut is assigned to one rank.
    scalar_values = torch.tensor(
        [totals[key] for key in _METRIC_FIELDS], dtype=torch.float64, device=device
    )
    if world_size > 1:
        dist.all_reduce(scalar_values, op=dist.ReduceOp.SUM)
        if compute_probability:
            dist.all_reduce(probability_distribution_sum, op=dist.ReduceOp.SUM)
        # Ensure all ranks have flushed and closed their per-rank TSV shards before merging.
        dist.barrier()

    reduced = {
        key: float(value)
        for key, value in zip(_METRIC_FIELDS, scalar_values.detach().cpu().tolist())
    }

    summary: dict[str, Any] = {
        "phase": phase,
        "split": split_name,
        "num_audio": int(reduced["num_audio"]),
        "metrics_are_audio_level": True,
        "metric_definition": "Each Cut/audio contributes one observation; frame values are averaged within each audio first.",
        "requested_metrics": {
            "probability": compute_probability,
            "ctc_loss": compute_ctc_loss,
            "wer": compute_wer,
        },
    }

    if compute_ctc_loss:
        count = reduced["ctc_count"]
        summary["ctc_loss"] = {
            "mean_per_audio_nats": (
                reduced["ctc_loss_sum"] / count if count > 0 else None
            ),
            "mean_per_target_token_nats": (
                reduced["ctc_loss_per_token_sum"] / count if count > 0 else None
            ),
            "mean_per_frame_nats": (
                reduced["ctc_loss_per_frame_sum"] / count if count > 0 else None
            ),
            "valid_audio_count": int(count),
            "non_finite_audio_count": int(reduced["ctc_non_finite"]),
            "definition": "k2 CTC negative log-likelihood, reduction=none; dataset means are unweighted averages over audio utterances.",
        }

    if compute_probability:
        count = reduced["prob_count"]
        non_blank_count = reduced["non_blank_prob_count"]
        summary["probability_distribution"] = {
            "mean_entropy_nats_per_audio": (
                reduced["entropy_sum"] / count if count > 0 else None
            ),
            "mean_non_blank_entropy_nats_per_audio": (
                reduced["non_blank_entropy_sum"] / non_blank_count
                if non_blank_count > 0
                else None
            ),
            "mean_max_posterior_per_audio": (
                reduced["max_posterior_sum"] / count if count > 0 else None
            ),
            "mean_blank_posterior_per_audio": (
                reduced["blank_posterior_sum"] / count if count > 0 else None
            ),
            "mean_blank_frame_ratio_per_audio": (
                reduced["blank_frame_ratio_sum"] / count if count > 0 else None
            ),
            "audio_count": int(count),
            "audio_with_non_blank_frames_count": int(non_blank_count),
            "definition": "For each audio, average frame posteriors/entropies over valid encoder frames (and separately over argmax non-blank frames); then average across audios with equal weight.",
        }
        if is_rank_zero(rank):
            class_distribution = (
                (probability_distribution_sum / count).detach().cpu().tolist()
                if count > 0
                else []
            )
            summary["probability_distribution"]["mean_class_distribution"] = [
                {
                    "token_id": token_id,
                    "token": sp.id_to_piece(token_id),
                    "probability": float(probability),
                }
                for token_id, probability in enumerate(class_distribution)
            ]

    if compute_wer:
        ref_words = reduced["wer_ref_words"]
        wer_errors = reduced["wer_errors"]
        summary["wer"] = {
            "corpus_wer_percent": (
                100.0 * wer_errors / ref_words if ref_words > 0 else None
            ),
            "mean_utterance_wer_percent": (
                100.0 * reduced["wer_utterance_rate_sum"] / reduced["wer_count"]
                if reduced["wer_count"] > 0
                else None
            ),
            "substitutions": int(reduced["wer_substitutions"]),
            "deletions": int(reduced["wer_deletions"]),
            "insertions": int(reduced["wer_insertions"]),
            "hits": int(reduced["wer_hits"]),
            "reference_words": int(reduced["wer_ref_words"]),
            "audio_with_reference_words": int(reduced["wer_count"]),
            "definition": "Corpus WER = (S + D + I) / reference words. Mean utterance WER is reported separately.",
            "metric_text_normalized": bool(normalize_metric_text),
        }

    if is_rank_zero(rank):
        merged_path = (
            _merge_rank_shards(
                out_dir, world_size=world_size, remove_shards=remove_rank_shards
            )
            if save_per_utterance
            else None
        )
        summary["utterances_file"] = (
            str(merged_path) if merged_path is not None else None
        )
        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if compute_probability:
            # Keep a separate compact, machine-readable distribution file as well.
            distribution_path = out_dir / "mean_output_class_distribution.json"
            distribution_path.write_text(
                json.dumps(
                    summary["probability_distribution"]["mean_class_distribution"],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        logging.info(
            "Audio-level metrics (%s/%s): %s",
            phase,
            split_name,
            json.dumps(
                {k: v for k, v in summary.items() if k != "probability_distribution"},
                ensure_ascii=False,
            ),
        )

    if world_size > 1:
        dist.barrier()

    if tensorboard_writer is not None and is_rank_zero(rank):
        step_prefix = f"audio_metrics/{phase}/{split_name}"
        if compute_ctc_loss:
            _add_scalar_if_valid(
                tensorboard_writer,
                f"{step_prefix}/mean_ctc_loss_per_audio",
                summary["ctc_loss"]["mean_per_audio_nats"],
                tensorboard_step,
            )
            _add_scalar_if_valid(
                tensorboard_writer,
                f"{step_prefix}/mean_ctc_loss_per_target_token",
                summary["ctc_loss"]["mean_per_target_token_nats"],
                tensorboard_step,
            )
            _add_scalar_if_valid(
                tensorboard_writer,
                f"{step_prefix}/mean_ctc_loss_per_frame",
                summary["ctc_loss"]["mean_per_frame_nats"],
                tensorboard_step,
            )
        if compute_probability:
            for key, value in summary["probability_distribution"].items():
                if key.endswith("_per_audio"):
                    _add_scalar_if_valid(
                        tensorboard_writer,
                        f"{step_prefix}/{key}",
                        value,
                        tensorboard_step,
                    )
        if compute_wer:
            _add_scalar_if_valid(
                tensorboard_writer,
                f"{step_prefix}/corpus_wer_percent",
                summary["wer"]["corpus_wer_percent"],
                tensorboard_step,
            )

    return summary


def is_rank_zero(rank: int) -> bool:
    return rank == 0
