#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
import math
import os
import random
import time
from pathlib import Path
from typing import Optional

import k2
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter
from lhotse import load_manifest_lazy
from sentencepiece import SentencePieceProcessor
from icefall.bpe_graph_compiler import BpeCtcTrainingGraphCompiler
from icefall.utils import create_grad_scaler, encode_supervisions, torch_autocast

from asr_datamodule import CommonVoiceAsrDataModule
from audio_level_metrics import evaluate_audio_level
from data_selection import select_ddp_sample_ids, select_sample_ids
from ddp_asr import (
    TimeDropStats,
    UtteranceLossCollector,
    apply_time_wise_dropping,
    cut_ids_in_encoded_order,
    load_loss_scores,
    merge_and_update_loss_scores,
    save_rank_loss_scores,
)
from model import PersianConformerCTC


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train an icefall Conformer-CTC recipe on Persian Common Voice using Lhotse.",
    )
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument(
        "--train-split",
        type=str,
        default="validated",
        help="Manifest split name to use for training (e.g. validated or train).",
    )
    parser.add_argument(
        "--valid-split",
        type=str,
        default="dev",
        help="Manifest split name to use for validation (e.g. dev).",
    )
    parser.add_argument("--lang-dir", type=Path, default=Path("data/lang_bpe_1024"))
    parser.add_argument("--exp-dir", type=Path, default=Path("conformer_ctc/exp"))
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=-1,
        help="Optional early stop epoch index for stability tests without distorting the LR schedule.",
    )
    parser.add_argument(
        "--save-checkpoint-every-epochs",
        type=int,
        default=1,
        help="Save numbered epoch-{epoch}.pt every N completed epochs; 0 disables it (does not affect best-valid-loss.pt).",
    )
    parser.add_argument(
        "--save-last-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save/overwrite last.pt after each completed epoch (use --no-save-last-checkpoint to disable).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-duration",
        type=float,
        default=60.0,
        help="Maximum total audio duration per Lhotse batch, in seconds.",
    )
    parser.add_argument("--num-buckets", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--feature-mode",
        choices=("precomputed", "on_the_fly"),
        default="precomputed",
        help="Use precomputed Fbank manifests (recommended) or extract Fbank on the fly.",
    )
    parser.add_argument(
        "--reuse-static-dataloader",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Build the training DataLoader once and reuse it across epochs when "
            "dynamic selection is disabled. Use --no-reuse-static-dataloader to opt out."
        ),
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep DataLoader workers alive between epochs when num-workers > 0.",
    )
    parser.add_argument("--enable-spec-aug", action="store_true")
    parser.add_argument(
        "--use-amp",
        action="store_true",
        help="Enable automatic mixed precision for the Conformer forward pass.",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("fp16", "bf16"),
        default="fp16",
        help="AMP dtype. fp16 is the recommended option for NVIDIA T4 GPUs.",
    )
    parser.add_argument(
        "--finite-check-interval",
        type=int,
        default=200,
        help=(
            "Check model log-probs for NaN/Inf every N optimizer steps. "
            "Per-utterance CTC losses are masked without CPU synchronization. "
            "Set 0 to disable the periodic model-output check."
        ),
    )

    # Optional audio-level diagnostics. These are separate from the training
    # objective/validation loss, which remains normalized by encoder frames.
    parser.add_argument(
        "--audio-metrics-before-training",
        action="store_true",
        help="Evaluate requested audio-level metrics once before the first optimizer update.",
    )
    parser.add_argument(
        "--audio-metrics-every-epochs",
        type=int,
        default=0,
        help="Evaluate requested audio-level metrics every N completed epochs; 0 disables periodic evaluation.",
    )
    parser.add_argument(
        "--audio-metrics-splits",
        type=str,
        default="train",
        help="Comma-separated split names: train, valid/dev, test, or another cuts_<split> manifest.",
    )
    parser.add_argument(
        "--audio-metric-probability",
        action="store_true",
        help="Measure per-audio output posterior distribution (entropy, confidence, blank posterior, class distribution).",
    )
    parser.add_argument(
        "--audio-metric-ctc-loss",
        action="store_true",
        help="Compute k2 CTC negative log-likelihood per audio (also normalized per target token).",
    )
    parser.add_argument(
        "--audio-metric-wer",
        action="store_true",
        help="Greedy-decode each audio and compute per-utterance and corpus WER.",
    )
    parser.add_argument(
        "--audio-metrics-save-per-utterance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save one TSV row per audio file and rank (use --no-audio-metrics-save-per-utterance to disable).",
    )
    parser.add_argument(
        "--audio-metrics-max-samples",
        type=int,
        default=0,
        help="Optional deterministic cap per split for diagnostics; 0 evaluates the full split.",
    )
    parser.add_argument(
        "--audio-probability-top-k",
        type=int,
        default=5,
        help="Number of highest mean posterior token probabilities saved per audio.",
    )

    parser.add_argument(
        "--normalize-metric-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply normalize_persian_for_metric before computing audio-level WER (use --no-normalize-metric-text for pre-cleaned labels).",
    )

    # Small Conformer settings; all values are explicit and saved in checkpoints.
    parser.add_argument("--encoder-dim", type=int, default=144)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=576)
    parser.add_argument("--num-encoder-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cnn-module-kernel", type=int, default=31)
    parser.add_argument("--subsampling-factor", type=int, default=4)
    parser.add_argument("--feature-dim", type=int, default=80)
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=16000,
        help="Must match the rate used when preparing Lhotse recordings.",
    )
    parser.add_argument(
        "--min-sample-duration",
        type=float,
        default=0.5,
        help="Optional per-utterance filtering threshold applied to TRAIN only; 0 disables it.",
    )
    parser.add_argument(
        "--max-sample-duration",
        type=float,
        default=30.0,
        help="Optional per-utterance filtering threshold applied to TRAIN only; 0 disables it.",
    )

    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="Linear warmup steps before cosine decay; automatically capped for very short runs.",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.01,
        help="Final LR as a fraction of peak --lr at the end of cosine decay.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--output-beam", type=float, default=20.0)

    parser.add_argument(
        "--selection-strategy",
        choices=("none", "random", "audio_length"),
        default="none",
    )
    parser.add_argument("--selection-fraction", type=float, default=1.0)
    parser.add_argument("--selection-seed", type=int, default=42)

    # Dynamic Data Pruning for ASR (DDP-ASR), adapted from Xiao et al. (2024).
    parser.add_argument(
        "--ddp-method",
        choices=("none", "static", "random", "easy", "hard", "easy2hard"),
        default="none",
        help=(
            "Instance-wise pruning: none=full data, static=fixed random subset, "
            "random=new random subset each epoch, easy=lowest CTC loss, "
            "hard=highest CTC loss, easy2hard=curriculum mixture."
        ),
    )
    parser.add_argument(
        "--ddp-keep-ratio",
        type=float,
        default=0.7,
        help="Fraction of utterances retained by the DDP instance-wise strategy.",
    )
    parser.add_argument(
        "--ddp-score-warmup-epochs",
        type=int,
        default=1,
        help=(
            "For easy/hard/easy2hard, train on the full training set for this many "
            "initial epochs to collect per-utterance CTC loss scores without an "
            "extra scoring pass. Must be >= 1."
        ),
    )
    parser.add_argument(
        "--ddp-score-update-every-epochs",
        type=int,
        default=1,
        help="Refresh per-utterance loss scores every N epochs after warm-up (paper default: 1).",
    )
    parser.add_argument(
        "--ddp-full-score-refresh-every-epochs",
        type=int,
        default=0,
        help=(
            "If > 0, run a fast no-grad pass over 100%% of eligible training cuts "
            "every N epochs (and at the end of score warm-up) to eliminate stale scores. "
            "0 keeps paper-faithful training-pass-only updates."
        ),
    )
    parser.add_argument(
        "--ddp-score-normalization",
        choices=("raw", "per_token"),
        default="raw",
        help=(
            "Score used for sorting: raw per-utterance CTC negative log-likelihood "
            "(paper-faithful) or CTC loss divided by target-token count."
        ),
    )
    parser.add_argument(
        "--ddp-easy2hard-final-random-fraction",
        type=float,
        default=1.0 / 3.0,
        help="Easy2hard random fraction at the final epoch; 1/3 gives the paper's final hard:random ratio of 2:1.",
    )
    parser.add_argument(
        "--ddp-time-drop-method",
        choices=("none", "point", "chunk"),
        default="none",
        help=(
            "Optional time-wise dropping. Since this recipe consumes Fbank features, "
            "point/chunk operates on Fbank frames (not raw waveform samples)."
        ),
    )
    parser.add_argument(
        "--ddp-time-keep-ratio",
        type=float,
        default=1.0,
        help="Fraction of Fbank frames retained within each selected utterance.",
    )
    parser.add_argument(
        "--ddp-time-chunk-frames",
        type=int,
        default=10,
        help="Consecutive Fbank frames per dropped chunk; 10 frames are approximately 100 ms at a 10 ms frame shift.",
    )
    parser.add_argument(
        "--length-mode", choices=("shortest", "longest", "balanced"), default="balanced"
    )
    parser.add_argument(
        "--dynamic-selection",
        action="store_true",
        help="Re-sample a subset at each epoch.",
    )
    parser.add_argument(
        "--selected-ids",
        type=Path,
        default=None,
        help="Optional text file with one preselected Lhotse cut_id per line.",
    )
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--tensorboard", action="store_true")
    return parser.parse_args()


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        if world_size > 1:
            raise RuntimeError(
                "Distributed CPU training is not supported by this recipe."
            )
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    return rank, world_size, local_rank, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def format_seconds_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def load_previous_cumulative_wall_time(
    exp_dir: Path, start_epoch: int, rank: int
) -> float:
    """Load completed wall time when resuming; a fresh run starts from zero."""
    if start_epoch <= 0:
        return 0.0
    path = exp_dir / "timing_state.json"
    if not path.is_file():
        if is_main_process(rank):
            logging.warning(
                "Resuming from epoch %d but no timing_state.json exists; "
                "cumulative wall time will cover this invocation only.",
                start_epoch,
            )
        return 0.0
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return max(0.0, float(state.get("cumulative_wall_time_seconds", 0.0)))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        if is_main_process(rank):
            logging.warning("Could not read previous timing state %s: %s", path, exc)
        return 0.0


def write_timing_state(
    exp_dir: Path,
    *,
    previous_cumulative_seconds: float,
    invocation_elapsed_seconds: float,
    last_completed_epoch: int,
) -> None:
    """Persist cumulative time after each completed epoch for resumable runs."""
    path = exp_dir / "timing_state.json"
    state = {
        "cumulative_wall_time_seconds": previous_cumulative_seconds
        + invocation_elapsed_seconds,
        "cumulative_wall_time_hms": format_seconds_hms(
            previous_cumulative_seconds + invocation_elapsed_seconds
        ),
        "last_completed_epoch": int(last_completed_epoch),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Includes train.py setup, epoch data selection, data-loader construction, "
            "training, score updates, validation, diagnostics, and checkpoint I/O. "
            "Excludes external Common Voice/manifest preparation and Fbank precomputation."
        ),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp_path.replace(path)


def is_main_process(rank: int) -> bool:
    return rank == 0


def build_model(args: argparse.Namespace, vocab_size: int) -> PersianConformerCTC:
    return PersianConformerCTC(
        vocab_size=vocab_size,
        encoder_dim=args.encoder_dim,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        num_encoder_layers=args.num_encoder_layers,
        dropout=args.dropout,
        cnn_module_kernel=args.cnn_module_kernel,
        subsampling_factor=args.subsampling_factor,
        feature_dim=args.feature_dim,
    )


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1)) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def is_ctc_feasible(
    cut, sp: SentencePieceProcessor, subsampling_factor: int = 4
) -> bool:
    """Check whether an utterance has enough encoder output frames for CTC alignment.

    For CTC, output frames T_out must satisfy T_out >= L + R, where L is the
    number of BPE tokens and R is the number of adjacent identical tokens.
    """
    if not cut.supervisions:
        return False
    text = (cut.supervisions[0].text or "").strip()
    if not text:
        return False
    token_ids = sp.encode(text, out_type=int)
    if not token_ids:
        return False

    repeats = sum(1 for a, b in zip(token_ids, token_ids[1:]) if a == b)
    min_needed_frames = len(token_ids) + repeats

    # Lhotse Fbank uses 10ms frame shift (~100 frames/s) and 25ms window.
    # Icefall's Conv2dSubsampling (factor=4) applies two stride-2, kernel-3 convs:
    # T_out = ((T_in - 1) // 2 - 1) // 2. Subtract 2 frames as window-edge margin.
    approx_in_frames = max(0, int(cut.duration * 100.0) - 2)
    if subsampling_factor == 4:
        approx_out_frames = ((approx_in_frames - 1) // 2 - 1) // 2
    else:
        approx_out_frames = approx_in_frames // subsampling_factor
    return approx_out_frames > 0 and approx_out_frames >= min_needed_frames


def _autocast_context(device: torch.device, enabled: bool, amp_dtype: torch.dtype):
    """Use icefall's version-compatible autocast context manager."""
    return torch_autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=enabled,
    )


def compute_ctc_loss(
    model: torch.nn.Module,
    batch: dict,
    graph_compiler: BpeCtcTrainingGraphCompiler,
    subsampling_factor: int,
    output_beam: float,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    check_model_finite: bool = False,
    utterance_loss_collector: Optional[UtteranceLossCollector] = None,
    time_drop_method: str = "none",
    time_keep_ratio: float = 1.0,
    time_chunk_frames: int = 10,
    time_drop_stats: Optional[TimeDropStats] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute CTC loss without per-batch CPU synchronization.

    Important performance details:
    - The Conformer forward pass can use autocast; k2 receives FP32 log-probs.
    - Per-utterance non-finite CTC losses are masked with tensor operations.
    - Loss sum, valid frame count and skipped count remain device tensors.
      They are copied to CPU only at logging/epoch boundaries.
    - The expensive Python-side finite check of the full model output is
      performed periodically (controlled by --finite-check-interval).
    """
    device = graph_compiler.device
    features = batch["inputs"].to(device, non_blocking=True)
    supervisions = batch["supervisions"]

    if time_drop_method != "none" and time_keep_ratio < 1.0:
        features, supervisions, local_time_stats = apply_time_wise_dropping(
            features,
            supervisions,
            method=time_drop_method,
            keep_ratio=time_keep_ratio,
            chunk_frames=time_chunk_frames,
            graph_compiler=graph_compiler,
            subsampling_factor=subsampling_factor,
        )
        if time_drop_stats is not None:
            time_drop_stats.utterances += local_time_stats.utterances
            time_drop_stats.original_frames += local_time_stats.original_frames
            time_drop_stats.kept_frames += local_time_stats.kept_frames
            time_drop_stats.constrained_utterances += (
                local_time_stats.constrained_utterances
            )

    with _autocast_context(device, amp_enabled, amp_dtype):
        nnet_output, _, _ = model(features, supervisions)

    # k2 DenseFsaVec/CTC is deliberately kept in FP32 for numerical safety.
    nnet_output = nnet_output.float()

    if check_model_finite:
        # One explicit synchronization at the configured interval, not every batch.
        if not bool(torch.isfinite(nnet_output).all()):
            raise FloatingPointError(
                "Model produced non-finite log-probs (nnet_output). "
                "The periodic finite check caught NaN/Inf."
            )

    # Icefall sorts supervision segments by duration for k2's CTC intersection.
    supervision_segments, texts = encode_supervisions(
        supervisions, subsampling_factor=subsampling_factor
    )
    token_ids = graph_compiler.texts_to_ids(texts)
    decoding_graph = graph_compiler.compile(token_ids)
    dense_fsa_vec = k2.DenseFsaVec(
        nnet_output,
        supervision_segments,
        allow_truncate=subsampling_factor - 1,
    )
    utt_losses = k2.ctc_loss(
        decoding_graph=decoding_graph,
        dense_fsa_vec=dense_fsa_vec,
        output_beam=output_beam,
        reduction="none",
        use_double_scores=True,
    )

    if utterance_loss_collector is not None:
        encoded_segments_cpu = supervision_segments.detach().cpu()
        cut_ids = cut_ids_in_encoded_order(supervisions, encoded_segments_cpu)
        target_lengths = [len(ids) for ids in token_ids]
        utterance_loss_collector.add(cut_ids, utt_losses, target_lengths)

    # Do not call .item(), bool(tensor), or .cpu() for ordinary batches.
    # torch.where keeps all counters and reductions on the current GPU.
    finite_mask = torch.isfinite(utt_losses)
    safe_utt_losses = torch.where(finite_mask, utt_losses, torch.zeros_like(utt_losses))
    loss_sum = safe_utt_losses.sum()

    supervision_frame_counts = supervision_segments[:, 2].to(
        device=utt_losses.device, dtype=torch.float32
    )
    valid_frames = torch.where(
        finite_mask,
        supervision_frame_counts,
        torch.zeros_like(supervision_frame_counts),
    ).sum()
    num_skipped = (~finite_mask).sum()

    # If all CTC losses in this batch are invalid, clamp_min gives a graph-safe
    # zero loss. CTC feasibility filtering should make this an exceptional case.
    loss = loss_sum / valid_frames.clamp_min(1.0)
    return loss, loss_sum.detach(), valid_frames.detach(), num_skipped.detach()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    graph_compiler: BpeCtcTrainingGraphCompiler,
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    # Unwrap DDP during eval so buffer broadcasts cannot deadlock when
    # validation ranks receive unequal batch counts (drop_last=False).
    eval_model = model.module if isinstance(model, DDP) else model
    eval_model.eval()
    total_stats = torch.zeros(3, device=device, dtype=torch.float64)

    for batch_idx, batch in enumerate(loader):
        should_check = (
            args.finite_check_interval > 0
            and batch_idx % args.finite_check_interval == 0
        )
        _, loss_sum, num_frames, num_skipped = compute_ctc_loss(
            eval_model,
            batch,
            graph_compiler,
            args.subsampling_factor,
            args.output_beam,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            check_model_finite=should_check,
        )
        total_stats[0] += loss_sum.to(torch.float64)
        total_stats[1] += num_frames.to(torch.float64)
        total_stats[2] += num_skipped.to(torch.float64)

    if world_size > 1:
        dist.all_reduce(total_stats, op=dist.ReduceOp.SUM)

    model.train()
    if is_main_process(rank) and total_stats[2].item() > 0:
        logging.warning(
            "Validation skipped %d utterance(s) with non-finite CTC loss",
            int(total_stats[2].item()),
        )
    if total_stats[1].item() <= 0:
        return float("inf")
    return float((total_stats[0] / total_stats[1]).item())


@torch.no_grad()
def refresh_all_ddp_loss_scores(
    model: torch.nn.Module,
    loader,
    graph_compiler: BpeCtcTrainingGraphCompiler,
    args: argparse.Namespace,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> UtteranceLossCollector:
    """Collect fresh, non-augmented CTC loss scores over 100% of eligible train cuts."""
    eval_model = model.module if isinstance(model, DDP) else model
    eval_model.eval()
    collector = UtteranceLossCollector()
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(0)
    for batch in loader:
        compute_ctc_loss(
            eval_model,
            batch,
            graph_compiler,
            args.subsampling_factor,
            args.output_beam,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            check_model_finite=False,
            utterance_loss_collector=collector,
        )
    model.train()
    return collector


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_valid_loss: float,
    args: argparse.Namespace,
    rank: int,
    scaler,
) -> None:
    if rank != 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if isinstance(model, DDP) else model
    payload = {
        "model": unwrapped.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_valid_loss": best_valid_loss,
        "model_config": unwrapped.config,
        "training_config": vars(args),
    }
    # Store Paths as strings so the checkpoint is portable/loadable.
    payload["training_config"] = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in payload["training_config"].items()
    }
    torch.save(payload, path)


def read_selected_ids(path: Path) -> set[str]:
    values = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not values:
        raise ValueError(f"Selection file is empty: {path}")
    return values


def parse_audio_metric_splits(value: str) -> list[str]:
    """Parse a comma-separated list while preserving the user's split labels."""
    splits = [part.strip() for part in value.split(",") if part.strip()]
    if not splits:
        raise ValueError("--audio-metrics-splits must contain at least one split name")
    # Remove duplicates without changing the order.
    return list(dict.fromkeys(splits))


def first_n_cuts(cuts, max_samples: int):
    """Return a deterministic manifest-order prefix without materializing all Cuts."""
    if max_samples <= 0:
        return cuts
    selected_ids: set[str] = set()
    for index, cut in enumerate(cuts):
        if index >= max_samples:
            break
        selected_ids.add(str(cut.id))
    if not selected_ids:
        raise RuntimeError("The requested audio-metrics subset is empty")
    return cuts.filter(lambda cut: str(cut.id) in selected_ids)


def build_audio_metric_loaders(
    split_names: list[str],
    *,
    train_cuts,
    valid_cuts,
    manifest_dir: Path,
    feature_suffix: str,
    data_module: CommonVoiceAsrDataModule,
    train_split_name: str,
    valid_split_name: str,
    max_samples: int,
) -> dict[str, object]:
    """Create deterministic, non-augmented evaluation loaders for requested splits.

    The `train` loader covers all eligible training Cuts after the normal duration
    and CTC-feasibility filters. It is intentionally not restricted to the
    currently selected subset, so its score remains comparable across epochs of
    dynamic data selection.
    """
    loaders: dict[str, object] = {}
    for requested_name in split_names:
        if requested_name == "train" or requested_name == train_split_name:
            cuts = train_cuts
            output_name = requested_name
        elif requested_name in {"valid", "validation", valid_split_name}:
            cuts = valid_cuts
            output_name = requested_name
        else:
            cuts_path = manifest_dir / f"cuts_{requested_name}{feature_suffix}.jsonl.gz"
            if not cuts_path.is_file():
                raise FileNotFoundError(
                    f"Audio-metric split '{requested_name}' was requested, but its Cut manifest does not exist: {cuts_path}"
                )
            cuts = load_manifest_lazy(cuts_path)
            output_name = requested_name

        cuts = first_n_cuts(cuts, max_samples)
        loader = data_module.valid_dataloaders(cuts)
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(0)
        loaders[output_name] = loader
    return loaders


def run_requested_audio_metrics(
    *,
    phase: str,
    loaders: dict[str, object],
    model: torch.nn.Module,
    graph_compiler: BpeCtcTrainingGraphCompiler,
    sp: SentencePieceProcessor,
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    writer: Optional[SummaryWriter],
    tensorboard_step: int,
) -> None:
    """Run each requested audio-level diagnostic split on all DDP ranks."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        for split_name, loader in loaders.items():
            evaluate_audio_level(
                model=model,
                loader=loader,
                graph_compiler=graph_compiler,
                sp=sp,
                device=device,
                split_name=split_name,
                phase=phase,
                output_dir=args.exp_dir / "audio_metrics",
                rank=rank,
                world_size=world_size,
                subsampling_factor=args.subsampling_factor,
                output_beam=args.output_beam,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                compute_probability=args.audio_metric_probability,
                compute_ctc_loss=args.audio_metric_ctc_loss,
                compute_wer=args.audio_metric_wer,
                probability_top_k=args.audio_probability_top_k,
                save_per_utterance=args.audio_metrics_save_per_utterance,
                normalize_metric_text=args.normalize_metric_text,
                tensorboard_writer=writer,
                tensorboard_step=tensorboard_step,
            )
    random.setstate(py_state)
    np.random.set_state(np_state)

    # for split_name, loader in loaders.items():
    #     evaluate_audio_level(
    #         model=model,
    #         loader=loader,
    #         graph_compiler=graph_compiler,
    #         sp=sp,
    #         device=device,
    #         split_name=split_name,
    #         phase=phase,
    #         output_dir=args.exp_dir / "audio_metrics",
    #         rank=rank,
    #         world_size=world_size,
    #         subsampling_factor=args.subsampling_factor,
    #         output_beam=args.output_beam,
    #         amp_enabled=amp_enabled,
    #         amp_dtype=amp_dtype,
    #         compute_probability=args.audio_metric_probability,
    #         compute_ctc_loss=args.audio_metric_ctc_loss,
    #         compute_wer=args.audio_metric_wer,
    #         probability_top_k=args.audio_probability_top_k,
    #         save_per_utterance=args.audio_metrics_save_per_utterance,
    #         normalize_metric_text=args.normalize_metric_text,
    #         tensorboard_writer=writer,
    #         tensorboard_step=tensorboard_step,
    #     )


def update_ddp_loss_score_table(
    *,
    collector: UtteranceLossCollector,
    exp_dir: Path,
    epoch: int,
    normalization: str,
    rank: int,
    world_size: int,
) -> Optional[dict]:
    """Persist rank-local scores and merge them into the shared latest score table."""
    score_dir = exp_dir / "ddp_scores"
    rank_path = score_dir / f"epoch-{epoch:04d}.rank-{rank:05d}.tsv"
    local_count = save_rank_loss_scores(collector, rank_path, normalization)
    if world_size > 1:
        dist.barrier()

    merged_summary = None
    if is_main_process(rank):
        rank_paths = [
            score_dir / f"epoch-{epoch:04d}.rank-{r:05d}.tsv" for r in range(world_size)
        ]
        merged_summary = merge_and_update_loss_scores(
            rank_paths=rank_paths,
            latest_path=score_dir / "scores_latest.tsv",
            snapshot_path=score_dir / f"scores-after-epoch-{epoch:04d}.tsv",
        )
        merged_summary["local_rank_rows"] = local_count
        logging.info("DDP per-utterance score update: %s", merged_summary)

    if world_size > 1:
        dist.barrier()
    return merged_summary


def main() -> None:
    run_start_time = time.perf_counter()
    args = get_args()
    if not args.train_split.strip() or not args.valid_split.strip():
        raise ValueError("train-split and valid-split must be non-empty")
    if args.num_epochs < 1 or args.start_epoch < 0:
        raise ValueError("num-epochs must be >= 1 and start-epoch must be >= 0")
    if args.save_checkpoint_every_epochs < 0:
        raise ValueError("save-checkpoint-every-epochs cannot be negative")
    if args.max_duration <= 0:
        raise ValueError("max-duration must be positive")
    if args.num_buckets < 1:
        raise ValueError("num-buckets must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative")
    if args.finite_check_interval < 0:
        raise ValueError("finite-check-interval cannot be negative")
    if args.audio_metrics_every_epochs < 0:
        raise ValueError("audio-metrics-every-epochs cannot be negative")
    if args.audio_metrics_max_samples < 0:
        raise ValueError("audio-metrics-max-samples cannot be negative")
    if args.audio_probability_top_k < 1:
        raise ValueError("audio-probability-top-k must be >= 1")
    audio_metric_types_enabled = any(
        (
            args.audio_metric_probability,
            args.audio_metric_ctc_loss,
            args.audio_metric_wer,
        )
    )
    audio_metrics_scheduled = (
        args.audio_metrics_before_training or args.audio_metrics_every_epochs > 0
    )
    if audio_metrics_scheduled and not audio_metric_types_enabled:
        raise ValueError(
            "Enable at least one metric: --audio-metric-probability, "
            "--audio-metric-ctc-loss, or --audio-metric-wer."
        )
    if audio_metric_types_enabled and not audio_metrics_scheduled:
        raise ValueError(
            "You enabled an audio metric but did not schedule it. Add "
            "--audio-metrics-before-training and/or --audio-metrics-every-epochs N."
        )
    audio_metric_split_names = (
        parse_audio_metric_splits(args.audio_metrics_splits)
        if audio_metrics_scheduled
        else []
    )
    if args.sampling_rate <= 0:
        raise ValueError("sampling-rate must be positive")
    if args.min_sample_duration < 0 or args.max_sample_duration < 0:
        raise ValueError("sample duration thresholds cannot be negative")
    if (
        args.max_sample_duration > 0
        and args.min_sample_duration > args.max_sample_duration
    ):
        raise ValueError("min-sample-duration cannot exceed max-sample-duration")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps cannot be negative")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("min-lr-ratio must be in [0, 1]")
    if args.selection_strategy != "none" and not 0 < args.selection_fraction <= 1:
        raise ValueError("selection-fraction must be in (0, 1]")
    if args.dynamic_selection and args.selection_strategy == "none":
        raise ValueError(
            "--dynamic-selection requires --selection-strategy random or audio_length"
        )
    if not 0.0 < args.ddp_keep_ratio <= 1.0:
        raise ValueError("ddp-keep-ratio must be in (0, 1]")
    if args.ddp_score_warmup_epochs < 1:
        raise ValueError("ddp-score-warmup-epochs must be >= 1")
    if args.ddp_score_update_every_epochs < 1:
        raise ValueError("ddp-score-update-every-epochs must be >= 1")
    if not 0.0 <= args.ddp_easy2hard_final_random_fraction <= 1.0:
        raise ValueError("ddp-easy2hard-final-random-fraction must be in [0, 1]")
    if not 0.0 < args.ddp_time_keep_ratio <= 1.0:
        raise ValueError("ddp-time-keep-ratio must be in (0, 1]")
    if args.ddp_time_chunk_frames < 1:
        raise ValueError("ddp-time-chunk-frames must be positive")
    if args.ddp_method != "none":
        if (
            args.selection_strategy != "none"
            or args.dynamic_selection
            or args.selected_ids is not None
        ):
            raise ValueError(
                "--ddp-method cannot be combined with legacy --selection-strategy, "
                "--dynamic-selection, or --selected-ids. Use the DDP-ASR options instead."
            )
        if (
            args.ddp_method in {"easy", "hard", "easy2hard"}
            and args.ddp_score_warmup_epochs >= args.num_epochs
        ):
            logging.warning(
                "DDP loss-based method has no pruned epoch: score warm-up (%d) >= num-epochs (%d).",
                args.ddp_score_warmup_epochs,
                args.num_epochs,
            )
    if args.num_heads < 1:
        raise ValueError("num-heads must be positive")
    if args.encoder_dim < 1 or args.ffn_dim < 1 or args.num_encoder_layers < 1:
        raise ValueError(
            "encoder-dim, ffn-dim, and num-encoder-layers must be positive"
        )
    if args.encoder_dim % args.num_heads != 0:
        raise ValueError("encoder-dim must be divisible by num-heads")
    if args.subsampling_factor != 4:
        raise ValueError(
            "The upstream icefall LibriSpeech Conformer currently supports subsampling-factor=4 only"
        )
    if args.cnn_module_kernel < 1 or args.cnn_module_kernel % 2 == 0:
        raise ValueError("cnn-module-kernel must be a positive odd integer")

    rank, world_size, local_rank, device = setup_distributed()
    amp_enabled = bool(args.use_amp)
    if amp_enabled and device.type != "cuda":
        raise RuntimeError("--use-amp requires CUDA")
    if args.amp_dtype == "bf16" and amp_enabled:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "This GPU does not support BF16 autocast. Use --amp-dtype fp16 "
                "(recommended for NVIDIA T4)."
            )
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    # Use icefall's helper to stay compatible with both older PyTorch versions
    # and PyTorch >= 2.3, which changed the GradScaler constructor.
    scaler = create_grad_scaler(device="cuda", enabled=scaler_enabled)
    fix_seed(args.seed + rank)
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process(rank):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(process)d] %(message)s",
            handlers=[
                logging.FileHandler(args.exp_dir / "train.log"),
                logging.StreamHandler(),
            ],
        )
    else:
        logging.basicConfig(level=logging.WARNING)

    previous_cumulative_wall_seconds = load_previous_cumulative_wall_time(
        args.exp_dir, args.start_epoch, rank
    )
    if is_main_process(rank) and args.start_epoch == 0:
        # A new experiment invocation (not a resume) resets cumulative timing.
        timing_state = args.exp_dir / "timing_state.json"
        if timing_state.exists():
            timing_state.unlink()

    # Validate required Lhotse manifests and tokenizer artifacts.
    feature_suffix = "_fbank" if args.feature_mode == "precomputed" else ""
    train_cuts_path = (
        args.manifest_dir / f"cuts_{args.train_split}{feature_suffix}.jsonl.gz"
    )
    valid_cuts_path = (
        args.manifest_dir / f"cuts_{args.valid_split}{feature_suffix}.jsonl.gz"
    )
    metadata_path = args.manifest_dir / f"metadata_{args.train_split}.tsv"
    for path in (
        train_cuts_path,
        valid_cuts_path,
        metadata_path,
        args.lang_dir / "bpe.model",
        args.lang_dir / "words.txt",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    if is_main_process(rank):
        logging.info(
            "Using splits: train_split=%s (%s), valid_split=%s (%s), feature_mode=%s",
            args.train_split,
            train_cuts_path,
            args.valid_split,
            valid_cuts_path,
            args.feature_mode,
        )

    sp = SentencePieceProcessor(model_file=str(args.lang_dir / "bpe.model"))
    if sp.piece_to_id("<blk>") != 0 or sp.piece_to_id("<sos/eos>") != 1:
        raise RuntimeError("Expected icefall BPE IDs: <blk>=0 and <sos/eos>=1")

    train_cuts = load_manifest_lazy(train_cuts_path)
    valid_cuts = load_manifest_lazy(valid_cuts_path)
    metadata = pd.read_csv(metadata_path, sep="\t", keep_default_na=False)
    if "cut_id" not in metadata or "duration_s" not in metadata:
        raise ValueError(
            f"metadata_{args.train_split}.tsv must contain cut_id and duration_s"
        )
    if "sampling_rate" in metadata:
        observed_rates = set(
            pd.to_numeric(metadata["sampling_rate"], errors="raise")
            .astype(int)
            .tolist()
        )
        if observed_rates != {args.sampling_rate}:
            raise ValueError(
                f"Prepared {args.train_split} sampling rates {sorted(observed_rates)} do not match "
                f"--sampling-rate={args.sampling_rate}; re-run prepare_commonvoice.py with the same rate."
            )

    # 1) Duration-based filtering (TRAIN split only).
    original_train_rows = len(metadata)
    durations = pd.to_numeric(metadata["duration_s"], errors="raise")
    eligible = pd.Series(True, index=metadata.index)
    if args.min_sample_duration > 0:
        eligible &= durations >= args.min_sample_duration
    if args.max_sample_duration > 0:
        eligible &= durations <= args.max_sample_duration
    metadata = metadata.loc[eligible].reset_index(drop=True)
    if metadata.empty:
        raise RuntimeError(
            f"No {args.train_split} samples remain after duration filtering"
        )
    duration_eligible_ids = set(metadata["cut_id"].astype(str).tolist())
    duration_filtered_count = original_train_rows - len(metadata)

    # 2) CTC length-feasibility filtering (TRAIN split only): drop cuts where T_out < L + R.
    feasible_cut_ids: set[str] = set()
    for cut in train_cuts:
        if cut.id in duration_eligible_ids and is_ctc_feasible(
            cut, sp, args.subsampling_factor
        ):
            feasible_cut_ids.add(cut.id)

    ctc_infeasible_count = len(metadata) - len(feasible_cut_ids)
    metadata = metadata.loc[
        metadata["cut_id"].astype(str).isin(feasible_cut_ids)
    ].reset_index(drop=True)
    if metadata.empty:
        raise RuntimeError(
            f"No {args.train_split} samples remain after CTC feasibility filtering"
        )
    train_cuts = train_cuts.filter(lambda cut: cut.id in feasible_cut_ids)

    if (
        args.ddp_method in {"random", "easy", "hard", "easy2hard"}
        or args.dynamic_selection
    ):
        # Materialize lightweight Cut metadata once in RAM (Fbanks stay lazy on disk)
        # to avoid re-decompressing cuts_train_fbank.jsonl.gz every epoch.
        train_cuts = train_cuts.to_eager()

    if is_main_process(rank):
        logging.info(
            "TRAIN (%s) filtering: original=%d, duration_dropped=%d, ctc_infeasible_dropped=%d, kept=%d",
            args.train_split,
            original_train_rows,
            duration_filtered_count,
            ctc_infeasible_count,
            len(metadata),
        )

    fixed_ids = read_selected_ids(args.selected_ids) if args.selected_ids else None
    if fixed_ids is not None and args.dynamic_selection:
        raise ValueError("--selected-ids and --dynamic-selection cannot be combined")
    available_cut_ids = set(metadata["cut_id"].astype(str).tolist())
    if fixed_ids is not None:
        unknown_ids = fixed_ids - available_cut_ids
        if unknown_ids:
            sample = sorted(unknown_ids)[:5]
            raise ValueError(
                f"Selection file contains {len(unknown_ids)} cut IDs absent from eligible "
                f"{args.train_split} samples; examples: {sample}"
            )

    data_module = CommonVoiceAsrDataModule(
        max_duration=args.max_duration,
        num_buckets=args.num_buckets,
        num_workers=args.num_workers,
        sampling_rate=args.sampling_rate,
        num_mel_bins=args.feature_dim,
        enable_spec_aug=args.enable_spec_aug,
        seed=args.seed,
        world_size=world_size,
        rank=rank,
        feature_mode=args.feature_mode,
        persistent_workers=args.persistent_workers,
    )
    valid_dl = data_module.valid_dataloaders(valid_cuts)

    ddp_full_score_dl = (
        data_module.valid_dataloaders(train_cuts)
        if args.ddp_method in {"easy", "hard", "easy2hard"}
        and args.ddp_full_score_refresh_every_epochs > 0
        else None
    )

    audio_metric_loaders = (
        build_audio_metric_loaders(
            audio_metric_split_names,
            train_cuts=train_cuts,
            valid_cuts=valid_cuts,
            manifest_dir=args.manifest_dir,
            feature_suffix=feature_suffix,
            data_module=data_module,
            train_split_name=args.train_split,
            valid_split_name=args.valid_split,
            max_samples=args.audio_metrics_max_samples,
        )
        if audio_metrics_scheduled
        else {}
    )
    if (
        args.audio_metrics_every_epochs > 0
        and any(name == "test" for name in audio_metric_loaders)
        and is_main_process(rank)
    ):
        logging.warning(
            "Test-set audio metrics are enabled during training. Do not use test WER/loss to tune hyperparameters or select checkpoints."
        )

    graph_compiler = BpeCtcTrainingGraphCompiler(
        args.lang_dir,
        device=device,
        sos_token="<sos/eos>",
        eos_token="<sos/eos>",
    )
    model = build_model(args, sp.get_piece_size()).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Estimate total optimizer steps across the full run for Warmup + Cosine Decay.
    eligible_durations = pd.to_numeric(metadata["duration_s"], errors="raise")
    if args.ddp_method in {"static", "random"}:
        effective_duration_s = float(eligible_durations.sum()) * args.ddp_keep_ratio
    elif args.ddp_method in {"easy", "hard", "easy2hard"}:
        warmup_epochs_for_schedule = min(args.ddp_score_warmup_epochs, args.num_epochs)
        mean_keep_ratio = (
            warmup_epochs_for_schedule
            + (args.num_epochs - warmup_epochs_for_schedule) * args.ddp_keep_ratio
        ) / max(1, args.num_epochs)
        effective_duration_s = float(eligible_durations.sum()) * mean_keep_ratio
    elif fixed_ids is not None:
        effective_duration_s = float(
            eligible_durations[metadata["cut_id"].astype(str).isin(fixed_ids)].sum()
        )
    elif args.selection_strategy != "none":
        effective_duration_s = float(eligible_durations.sum()) * args.selection_fraction
    else:
        effective_duration_s = float(eligible_durations.sum())
    est_batches_per_epoch = max(
        1, int(math.ceil((effective_duration_s / args.max_duration) / world_size))
    )
    estimated_total_steps = max(1, est_batches_per_epoch * args.num_epochs)
    effective_warmup_steps = (
        min(args.warmup_steps, max(1, estimated_total_steps // 10))
        if args.warmup_steps > 0
        else 0
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        warmup_steps=effective_warmup_steps,
        total_steps=estimated_total_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    if is_main_process(rank):
        logging.info(
            "LR schedule: peak_lr=%g, warmup_steps=%d, estimated_total_steps=%d, min_lr_ratio=%g",
            args.lr,
            effective_warmup_steps,
            estimated_total_steps,
            args.min_lr_ratio,
        )

    start_epoch = args.start_epoch
    global_step = 0
    best_valid_loss = float("inf")
    if start_epoch > 0:
        resume_path = args.exp_dir / f"epoch-{start_epoch - 1}.pt"
        if not resume_path.is_file():
            last_path = args.exp_dir / "last.pt"
            if last_path.is_file():
                resume_path = last_path
            else:
                raise FileNotFoundError(
                    f"Cannot resume: neither {resume_path} nor {last_path} exists"
                )
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if (
            resume_path.name == "last.pt"
            and int(state.get("epoch", -1)) != start_epoch - 1
        ):
            raise ValueError(
                f"last.pt is from epoch {state.get('epoch')}, cannot resume at --start-epoch {start_epoch}"
            )
        unwrapped = model.module if isinstance(model, DDP) else model
        unwrapped.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        global_step = int(state.get("global_step", start_epoch * est_batches_per_epoch))
        best_valid_loss = float(state.get("best_valid_loss", best_valid_loss))
        if is_main_process(rank):
            logging.info("Resumed from %s (global_step=%d)", resume_path, global_step)

    writer = (
        SummaryWriter(args.exp_dir / "tensorboard")
        if args.tensorboard and is_main_process(rank)
        else None
    )
    history_path = args.exp_dir / "history.jsonl"

    # Static selection is computed once. Loss-based DDP methods are dynamic and
    # use a full-data warm-up epoch to obtain one CTC loss score per utterance.
    static_selected_ids: Optional[set[str]] = None
    static_train_dl = None
    static_selection_info: dict = {}

    if args.ddp_method == "static":
        static_ids, static_selection_info = select_ddp_sample_ids(
            metadata,
            method="static",
            keep_ratio=args.ddp_keep_ratio,
            seed=args.seed,
            epoch=0,
            num_epochs=args.num_epochs,
        )
        static_selected_ids = set(static_ids)
    elif args.ddp_method == "none" and not args.dynamic_selection:
        if fixed_ids is not None:
            static_selected_ids = fixed_ids
        elif args.selection_strategy == "none":
            static_selected_ids = available_cut_ids
        else:
            static_selected_ids = set(
                select_sample_ids(
                    metadata,
                    args.selection_strategy,
                    args.selection_fraction,
                    args.selection_seed,
                    0,
                    args.length_mode,
                )
            )

    should_reuse_static = (
        static_selected_ids is not None
        and args.reuse_static_dataloader
        and args.ddp_method not in {"random", "easy", "hard", "easy2hard"}
    )
    if should_reuse_static:
        if not static_selected_ids:
            raise RuntimeError("The static selected training subset is empty")
        static_cuts = train_cuts.filter(lambda cut: cut.id in static_selected_ids)
        static_train_dl = data_module.train_dataloaders(static_cuts)
        if world_size > 1 and hasattr(static_train_dl.sampler, "drop_last"):
            static_train_dl.sampler.drop_last = True
        if is_main_process(rank):
            logging.info(
                "Created one reusable static training DataLoader (%d/%d cuts; ddp_method=%s)",
                len(static_selected_ids),
                len(available_cut_ids),
                args.ddp_method,
            )

    if args.audio_metrics_before_training and start_epoch == 0:
        if is_main_process(rank):
            logging.info(
                "Running audio-level diagnostics before the first optimizer update; splits=%s",
                list(audio_metric_loaders),
            )
        run_requested_audio_metrics(
            phase="before_training",
            loaders=audio_metric_loaders,
            model=model,
            graph_compiler=graph_compiler,
            sp=sp,
            args=args,
            device=device,
            rank=rank,
            world_size=world_size,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            writer=writer,
            tensorboard_step=global_step,
        )
    elif (
        args.audio_metrics_before_training and start_epoch > 0 and is_main_process(rank)
    ):
        logging.info(
            "Skipping --audio-metrics-before-training because training resumed at start_epoch=%d",
            start_epoch,
        )

    score_based_ddp = args.ddp_method in {"easy", "hard", "easy2hard"}
    ddp_score_dir = args.exp_dir / "ddp_scores"
    component_totals = {
        "selection_seconds": 0.0,
        "training_seconds": 0.0,
        "score_update_seconds": 0.0,
        "validation_seconds": 0.0,
        "audio_metrics_seconds": 0.0,
        "checkpoint_seconds": 0.0,
    }
    initial_setup_seconds = time.perf_counter() - run_start_time

    for epoch in range(start_epoch, args.num_epochs):
        epoch_start_time = time.perf_counter()
        selection_start_time = time.perf_counter()
        selection_info: dict = {}
        score_table_used = ""

        if args.ddp_method == "static":
            assert static_selected_ids is not None
            selected_ids = static_selected_ids
            selection_info = dict(static_selection_info)
            if should_reuse_static:
                assert static_train_dl is not None
                train_dl = static_train_dl
            else:
                epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
                train_dl = data_module.train_dataloaders(epoch_cuts)
                if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                    train_dl.sampler.drop_last = True

        elif args.ddp_method == "random":
            selected_list, selection_info = select_ddp_sample_ids(
                metadata,
                method="random",
                keep_ratio=args.ddp_keep_ratio,
                seed=args.seed,
                epoch=epoch,
                num_epochs=args.num_epochs,
            )
            selected_ids = set(selected_list)
            epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
            train_dl = data_module.train_dataloaders(epoch_cuts)
            if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                train_dl.sampler.drop_last = True

        elif score_based_ddp:
            if epoch < args.ddp_score_warmup_epochs:
                # No extra scoring forward pass: the model learns on the full
                # dataset, and per-utterance CTC losses are collected from the
                # ordinary training forward pass during the final warm-up epoch.
                selected_ids = set(available_cut_ids)
                selection_info = {
                    "method": args.ddp_method,
                    "phase": "full_data_score_warmup",
                    "warmup_epoch": epoch + 1,
                    "warmup_epochs": args.ddp_score_warmup_epochs,
                    "selected": len(selected_ids),
                    "available": len(available_cut_ids),
                }
            else:
                latest_scores_path = ddp_score_dir / "scores_latest.tsv"
                loss_scores = load_loss_scores(latest_scores_path)
                selected_list, selection_info = select_ddp_sample_ids(
                    metadata,
                    method=args.ddp_method,
                    keep_ratio=args.ddp_keep_ratio,
                    seed=args.seed,
                    epoch=epoch,
                    num_epochs=args.num_epochs,
                    loss_scores=loss_scores,
                    easy2hard_final_random_fraction=args.ddp_easy2hard_final_random_fraction,
                    schedule_start_epoch=args.ddp_score_warmup_epochs,
                )
                selected_ids = set(selected_list)
                score_table_used = str(latest_scores_path)
                score_coverage = float(selection_info.get("scored_available", 0)) / max(
                    1, int(selection_info.get("available", len(metadata)))
                )
                if score_coverage < 0.99 and is_main_process(rank):
                    logging.warning(
                        "DDP loss-score coverage is %.2f%% (%d/%d). Unscored utterances "
                        "are eligible only for random fallback; consider verifying the "
                        "distributed sampler's drop_last behavior or running a full score pass.",
                        100.0 * score_coverage,
                        int(selection_info.get("scored_available", 0)),
                        int(selection_info.get("available", len(metadata))),
                    )
            if not selected_ids:
                raise RuntimeError(
                    f"DDP method {args.ddp_method} selected an empty subset"
                )
            epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
            train_dl = data_module.train_dataloaders(epoch_cuts)
            if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                train_dl.sampler.drop_last = True

        elif args.dynamic_selection:
            # Backward-compatible legacy selection (random/audio_length).
            selected_ids = set(
                select_sample_ids(
                    metadata,
                    args.selection_strategy,
                    args.selection_fraction,
                    args.selection_seed,
                    epoch,
                    args.length_mode,
                )
            )
            if not selected_ids:
                raise RuntimeError("The selected training subset is empty")
            epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
            train_dl = data_module.train_dataloaders(epoch_cuts)
            if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                train_dl.sampler.drop_last = True
            selection_info = {
                "method": args.selection_strategy,
                "legacy_dynamic_selection": True,
                "selected": len(selected_ids),
                "available": len(available_cut_ids),
            }

        else:
            assert static_selected_ids is not None
            selected_ids = static_selected_ids
            if should_reuse_static:
                assert static_train_dl is not None
                train_dl = static_train_dl
            else:
                epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
                train_dl = data_module.train_dataloaders(epoch_cuts)
                if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                    train_dl.sampler.drop_last = True
            selection_info = {
                "method": args.selection_strategy,
                "legacy_static_selection": True,
                "selected": len(selected_ids),
                "available": len(available_cut_ids),
            }

        # set_epoch changes the deterministic shuffle for every sampler.
        train_dl.sampler.set_epoch(epoch)
        selection_seconds = time.perf_counter() - selection_start_time
        component_totals["selection_seconds"] += selection_seconds

        selection_dir = args.exp_dir / "selections"
        if is_main_process(rank):
            selection_dir.mkdir(parents=True, exist_ok=True)
            (selection_dir / f"epoch-{epoch}.ids.txt").write_text(
                "\n".join(sorted(selected_ids)) + "\n", encoding="utf-8"
            )
            selection_record = {
                "epoch": epoch,
                "method": (
                    args.ddp_method
                    if args.ddp_method != "none"
                    else args.selection_strategy
                ),
                "selection_info": selection_info,
                "score_table_used": score_table_used,
            }
            (selection_dir / f"epoch-{epoch}.json").write_text(
                json.dumps(selection_record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logging.info(
                "Epoch %d: selected %d / %d training samples; ddp_method=%s; selection=%s",
                epoch,
                len(selected_ids),
                len(metadata),
                args.ddp_method,
                selection_info,
            )

        # The first full-data epoch creates the initial score table. Thereafter,
        # score updates follow --ddp-score-update-every-epochs (default: every epoch).
        score_warmup_collect_start = max(0, args.ddp_score_warmup_epochs - 3)
        collect_this_epoch = score_based_ddp and (
            epoch >= score_warmup_collect_start
            and (
                epoch < args.ddp_score_warmup_epochs
                or (epoch - args.ddp_score_warmup_epochs + 1)
                % args.ddp_score_update_every_epochs
                == 0
            )
        )
        score_collector = UtteranceLossCollector() if collect_this_epoch else None
        epoch_time_drop_stats = TimeDropStats()

        model.train()
        training_start_time = time.perf_counter()
        epoch_stats = torch.zeros(3, device=device, dtype=torch.float64)
        for batch_idx, batch in enumerate(train_dl):
            optimizer.zero_grad(set_to_none=True)
            check_finite = (
                args.finite_check_interval > 0
                and batch_idx % args.finite_check_interval == 0
            )
            loss, loss_sum, num_frames, num_skipped = compute_ctc_loss(
                model,
                batch,
                graph_compiler,
                args.subsampling_factor,
                args.output_beam,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                check_model_finite=check_finite,
                utterance_loss_collector=score_collector,
                time_drop_method=(
                    "none"
                    if score_based_ddp and epoch < args.ddp_score_warmup_epochs
                    else args.ddp_time_drop_method
                ),
                time_keep_ratio=args.ddp_time_keep_ratio,
                time_chunk_frames=args.ddp_time_chunk_frames,
                time_drop_stats=epoch_time_drop_stats,
            )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), args.grad_clip)

            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # GradScaler skips optimizer.step() when it detects inf/nan grads.
            optimizer_step_applied = (
                not scaler.is_enabled() or scaler.get_scale() >= old_scale
            )
            if optimizer_step_applied:
                scheduler.step()
                global_step += 1

            epoch_stats[0] += loss_sum.to(torch.float64)
            epoch_stats[1] += num_frames.to(torch.float64)
            epoch_stats[2] += num_skipped.to(torch.float64)

            if (
                is_main_process(rank)
                and args.log_interval > 0
                and batch_idx % args.log_interval == 0
            ):
                current_lr = optimizer.param_groups[0]["lr"]
                # One device-to-host synchronization for all log scalars.
                log_values = (
                    torch.stack(
                        (
                            loss.detach().float(),
                            num_frames.detach().float(),
                            num_skipped.detach().float(),
                        )
                    )
                    .cpu()
                    .tolist()
                )
                batch_loss = float(log_values[0])
                batch_frames = int(log_values[1])
                batch_skipped = int(log_values[2])
                logging.info(
                    "epoch=%d batch=%d step=%d lr=%.6g ctc_loss_per_frame=%.5f frames=%d skipped=%d amp=%s",
                    epoch,
                    batch_idx,
                    global_step,
                    current_lr,
                    batch_loss,
                    batch_frames,
                    batch_skipped,
                    amp_enabled,
                )
                if writer is not None:
                    writer.add_scalar("train/loss_per_frame", batch_loss, global_step)
                    writer.add_scalar("train/lr", current_lr, global_step)

        if world_size > 1:
            dist.all_reduce(epoch_stats, op=dist.ReduceOp.SUM)
        training_seconds = time.perf_counter() - training_start_time
        component_totals["training_seconds"] += training_seconds

        train_loss_per_frame = float(
            (epoch_stats[0] / epoch_stats[1].clamp_min(1)).item()
        )
        epoch_skipped = int(epoch_stats[2].item())
        epoch_frames = int(epoch_stats[1].item())

        score_update_seconds = 0.0
        score_update_summary = None
        should_full_refresh = ddp_full_score_dl is not None and (
            epoch == args.ddp_score_warmup_epochs - 1
            or (
                epoch >= args.ddp_score_warmup_epochs
                and (epoch - args.ddp_score_warmup_epochs + 1)
                % args.ddp_full_score_refresh_every_epochs
                == 0
            )
        )
        if should_full_refresh:
            score_update_start = time.perf_counter()
            full_collector = refresh_all_ddp_loss_scores(
                model=model,
                loader=ddp_full_score_dl,
                graph_compiler=graph_compiler,
                args=args,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            score_update_summary = update_ddp_loss_score_table(
                collector=full_collector,
                exp_dir=args.exp_dir,
                epoch=epoch,
                normalization=args.ddp_score_normalization,
                rank=rank,
                world_size=world_size,
            )
            score_update_seconds = time.perf_counter() - score_update_start
            component_totals["score_update_seconds"] += score_update_seconds
        elif score_collector is not None:
            score_update_start = time.perf_counter()
            score_update_summary = update_ddp_loss_score_table(
                collector=score_collector,
                exp_dir=args.exp_dir,
                epoch=epoch,
                normalization=args.ddp_score_normalization,
                rank=rank,
                world_size=world_size,
            )
            score_update_seconds = time.perf_counter() - score_update_start
            component_totals["score_update_seconds"] += score_update_seconds

        validation_start = time.perf_counter()
        valid_loss = evaluate(
            model,
            valid_dl,
            graph_compiler,
            args,
            device,
            rank,
            world_size,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        validation_seconds = time.perf_counter() - validation_start
        component_totals["validation_seconds"] += validation_seconds

        audio_metrics_seconds = 0.0
        if (
            args.audio_metrics_every_epochs > 0
            and (epoch + 1) % args.audio_metrics_every_epochs == 0
        ):
            audio_metrics_start = time.perf_counter()
            run_requested_audio_metrics(
                phase=f"epoch-{epoch + 1:04d}",
                loaders=audio_metric_loaders,
                model=model,
                graph_compiler=graph_compiler,
                sp=sp,
                args=args,
                device=device,
                rank=rank,
                world_size=world_size,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                writer=writer,
                tensorboard_step=global_step,
            )
            audio_metrics_seconds = time.perf_counter() - audio_metrics_start
            component_totals["audio_metrics_seconds"] += audio_metrics_seconds

        is_best_checkpoint = valid_loss < best_valid_loss
        if is_best_checkpoint:
            best_valid_loss = valid_loss

        checkpoint_start = time.perf_counter()
        if is_best_checkpoint:
            save_checkpoint(
                args.exp_dir / "best-valid-loss.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_valid_loss,
                args,
                rank,
                scaler,
            )
        if (
            args.save_checkpoint_every_epochs > 0
            and (epoch + 1) % args.save_checkpoint_every_epochs == 0
        ):
            save_checkpoint(
                args.exp_dir / f"epoch-{epoch}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_valid_loss,
                args,
                rank,
                scaler,
            )
        if args.save_last_checkpoint:
            save_checkpoint(
                args.exp_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_valid_loss,
                args,
                rank,
                scaler,
            )
        if world_size > 1:
            dist.barrier()
        checkpoint_seconds = time.perf_counter() - checkpoint_start
        component_totals["checkpoint_seconds"] += checkpoint_seconds

        epoch_wall_seconds = time.perf_counter() - epoch_start_time
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_split": args.train_split,
            "valid_split": args.valid_split,
            "train_loss_per_frame": train_loss_per_frame,
            "valid_loss_per_frame": valid_loss,
            "skipped_train_utterances": epoch_skipped,
            "train_frames": epoch_frames,
            "amp_enabled": amp_enabled,
            "amp_dtype": args.amp_dtype if amp_enabled else "off",
            "feature_mode": args.feature_mode,
            "reuse_static_dataloader": bool(
                should_reuse_static
                or (
                    args.reuse_static_dataloader
                    and args.ddp_method == "none"
                    and not args.dynamic_selection
                )
            ),
            "selected_samples": len(selected_ids),
            "selection_strategy": args.selection_strategy,
            "selection_fraction": args.selection_fraction,
            "dynamic_selection": bool(args.dynamic_selection),
            "ddp_method": args.ddp_method,
            "ddp_keep_ratio": (
                args.ddp_keep_ratio if args.ddp_method != "none" else None
            ),
            "ddp_selection_info": selection_info,
            "ddp_score_normalization": (
                args.ddp_score_normalization if score_based_ddp else None
            ),
            "ddp_score_update": score_update_summary,
            "ddp_time_drop_method": args.ddp_time_drop_method,
            "ddp_time_keep_ratio_requested": args.ddp_time_keep_ratio,
            "ddp_time_drop_stats": epoch_time_drop_stats.as_dict(),
            "eligible_train_samples": len(metadata),
            "duration_filtered_train_samples": duration_filtered_count,
            "ctc_infeasible_train_samples": ctc_infeasible_count,
            "min_sample_duration": args.min_sample_duration,
            "max_sample_duration": args.max_sample_duration,
            "sampling_rate": args.sampling_rate,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "audio_metrics_every_epochs": args.audio_metrics_every_epochs,
            "audio_metrics_splits": audio_metric_split_names,
            "audio_metric_probability": args.audio_metric_probability,
            "audio_metric_ctc_loss": args.audio_metric_ctc_loss,
            "audio_metric_wer": args.audio_metric_wer,
            "selection_seconds": selection_seconds,
            "training_seconds": training_seconds,
            "score_update_seconds": score_update_seconds,
            "validation_seconds": validation_seconds,
            "audio_metrics_seconds": audio_metrics_seconds,
            "checkpoint_seconds": checkpoint_seconds,
            "epoch_wall_seconds": epoch_wall_seconds,
        }
        if is_main_process(rank):
            with open(history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logging.info("%s", json.dumps(record, ensure_ascii=False))
            if writer is not None:
                writer.add_scalar("valid/loss_per_frame", valid_loss, epoch)
                writer.add_scalar("time/selection_seconds", selection_seconds, epoch)
                writer.add_scalar("time/training_seconds", training_seconds, epoch)
                writer.add_scalar("time/validation_seconds", validation_seconds, epoch)
                writer.add_scalar("time/epoch_wall_seconds", epoch_wall_seconds, epoch)
            # Persist at each completed epoch so an interrupted run can be resumed
            # without losing the wall time already spent on completed work.
            write_timing_state(
                args.exp_dir,
                previous_cumulative_seconds=previous_cumulative_wall_seconds,
                invocation_elapsed_seconds=time.perf_counter() - run_start_time,
                last_completed_epoch=epoch,
            )

        if args.stop_after_epoch >= 0 and epoch >= args.stop_after_epoch:
            break

    if world_size > 1:
        dist.barrier()
    if writer is not None:
        writer.close()
    if is_main_process(rank):
        total_wall_seconds = time.perf_counter() - run_start_time
        total_wall_hms = format_seconds_hms(total_wall_seconds)
        cumulative_wall_seconds = previous_cumulative_wall_seconds + total_wall_seconds
        cumulative_wall_hms = format_seconds_hms(cumulative_wall_seconds)
        write_timing_state(
            args.exp_dir,
            previous_cumulative_seconds=previous_cumulative_wall_seconds,
            invocation_elapsed_seconds=total_wall_seconds,
            last_completed_epoch=args.num_epochs - 1,
        )
        summary = {
            "train_split": args.train_split,
            "valid_split": args.valid_split,
            "best_valid_loss_per_frame": best_valid_loss,
            "num_epochs_requested": args.num_epochs,
            "start_epoch": start_epoch,
            "ddp_method": args.ddp_method,
            "ddp_keep_ratio": args.ddp_keep_ratio,
            "ddp_score_warmup_epochs": args.ddp_score_warmup_epochs,
            "ddp_score_update_every_epochs": args.ddp_score_update_every_epochs,
            "ddp_score_normalization": args.ddp_score_normalization,
            "ddp_time_drop_method": args.ddp_time_drop_method,
            "ddp_time_keep_ratio": args.ddp_time_keep_ratio,
            "ddp_time_chunk_frames": args.ddp_time_chunk_frames,
            "initial_setup_seconds": initial_setup_seconds,
            "epoch_component_totals_seconds": component_totals,
            "total_wall_time_this_invocation_seconds": total_wall_seconds,
            "total_wall_time_this_invocation_hms": total_wall_hms,
            "cumulative_wall_time_seconds": cumulative_wall_seconds,
            "cumulative_wall_time_hms": cumulative_wall_hms,
            "timing_state_file": str(args.exp_dir / "timing_state.json"),
            "wall_time_includes": [
                "distributed setup and model/manifest loading",
                "sample filtering and data selection",
                "DataLoader construction",
                "forward/backward and optimizer updates",
                "per-utterance score collection and merging",
                "validation",
                "scheduled audio-level diagnostics",
                "checkpoint and history writing",
            ],
            "wall_time_excludes": [
                "Common Voice download and manifest preparation performed before train.py",
                "Fbank precomputation performed by compute_fbank.py before train.py",
            ],
            "ddp_score_table": (
                str(args.exp_dir / "ddp_scores" / "scores_latest.tsv")
                if score_based_ddp
                else None
            ),
            "note": (
                "Time-wise point/chunk dropping is applied to Fbank frames in this recipe; "
                "the paper applies it to raw waveform samples."
            ),
        }
        with open(args.exp_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        logging.info(
            "Training complete. Best validation loss/frame: %.6f. "
            "Wall time this invocation: %s (%0.1f seconds)",
            best_valid_loss,
            total_wall_hms,
            total_wall_seconds,
        )
    if world_size > 1:
        dist.barrier()
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
