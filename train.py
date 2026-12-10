#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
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
from data_selection import select_sample_ids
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


def main() -> None:
    args = get_args()
    if not args.train_split.strip() or not args.valid_split.strip():
        raise ValueError("train-split and valid-split must be non-empty")
    if args.num_epochs < 1 or args.start_epoch < 0:
        raise ValueError("num-epochs must be >= 1 and start-epoch must be >= 0")
    if args.max_duration <= 0:
        raise ValueError("max-duration must be positive")
    if args.num_buckets < 1:
        raise ValueError("num-buckets must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative")
    if args.finite_check_interval < 0:
        raise ValueError("finite-check-interval cannot be negative")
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
    if fixed_ids is not None:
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
            raise FileNotFoundError(f"Cannot resume: {resume_path} does not exist")
        state = torch.load(resume_path, map_location=device, weights_only=False)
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

    # When selection is static, compute it once and (by default) build one
    # training DataLoader that is reused for every epoch. Dynamic selection
    # intentionally constructs a fresh CutSet/DataLoader for each epoch.
    static_selected_ids: Optional[set[str]] = None
    static_train_dl = None
    if not args.dynamic_selection:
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
        if not static_selected_ids:
            raise RuntimeError("The static selected training subset is empty")
        if args.reuse_static_dataloader:
            static_cuts = train_cuts.filter(lambda cut: cut.id in static_selected_ids)
            static_train_dl = data_module.train_dataloaders(static_cuts)
            if world_size > 1 and hasattr(static_train_dl.sampler, "drop_last"):
                static_train_dl.sampler.drop_last = True
            if is_main_process(rank):
                logging.info(
                    "Created one reusable static training DataLoader (%d/%d cuts)",
                    len(static_selected_ids),
                    len(available_cut_ids),
                )

    for epoch in range(start_epoch, args.num_epochs):
        if args.dynamic_selection:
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
        else:
            assert static_selected_ids is not None
            selected_ids = static_selected_ids
            if args.reuse_static_dataloader:
                assert static_train_dl is not None
                train_dl = static_train_dl
            else:
                epoch_cuts = train_cuts.filter(lambda cut: cut.id in selected_ids)
                train_dl = data_module.train_dataloaders(epoch_cuts)
                if world_size > 1 and hasattr(train_dl.sampler, "drop_last"):
                    train_dl.sampler.drop_last = True

        # set_epoch changes the sampler's deterministic shuffle while reusing
        # the same DataLoader (and persistent workers) for static selections.
        train_dl.sampler.set_epoch(epoch)

        if is_main_process(rank):
            (args.exp_dir / "selections").mkdir(exist_ok=True)
            (args.exp_dir / "selections" / f"epoch-{epoch}.ids.txt").write_text(
                "\n".join(sorted(selected_ids)) + "\n", encoding="utf-8"
            )
            logging.info(
                "Epoch %d (%s): selected %d / %d training samples; dynamic_selection=%s; reuse_static_dataloader=%s",
                epoch,
                args.train_split,
                len(selected_ids),
                len(metadata),
                args.dynamic_selection,
                args.reuse_static_dataloader and not args.dynamic_selection,
            )

        model.train()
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
        train_loss_per_frame = float(
            (epoch_stats[0] / epoch_stats[1].clamp_min(1)).item()
        )
        epoch_skipped = int(epoch_stats[2].item())
        epoch_frames = int(epoch_stats[1].item())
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
                args.reuse_static_dataloader and not args.dynamic_selection
            ),
            "selected_samples": len(selected_ids),
            "selection_strategy": args.selection_strategy,
            "selection_fraction": args.selection_fraction,
            "dynamic_selection": bool(args.dynamic_selection),
            "eligible_train_samples": len(metadata),
            "duration_filtered_train_samples": duration_filtered_count,
            "ctc_infeasible_train_samples": ctc_infeasible_count,
            "min_sample_duration": args.min_sample_duration,
            "max_sample_duration": args.max_sample_duration,
            "sampling_rate": args.sampling_rate,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        if is_main_process(rank):
            with open(history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logging.info("%s", json.dumps(record, ensure_ascii=False))
            if writer is not None:
                writer.add_scalar("valid/loss_per_frame", valid_loss, epoch)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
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
        if world_size > 1:
            dist.barrier()

    if writer is not None:
        writer.close()
    if is_main_process(rank):
        with open(args.exp_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "train_split": args.train_split,
                    "valid_split": args.valid_split,
                    "best_valid_loss_per_frame": best_valid_loss,
                    "num_epochs": args.num_epochs,
                },
                f,
                indent=2,
            )
        logging.info(
            "Training complete. Best validation loss/frame: %.6f", best_valid_loss
        )
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
