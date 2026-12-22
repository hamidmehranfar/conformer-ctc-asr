#!/usr/bin/env python3
from __future__ import annotations

import os

os.environ.setdefault("LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE", "0.2")

import argparse
import csv
import json
import math
from pathlib import Path

import lhotse
import pandas as pd
import sentencepiece as spm
import torch
from jiwer import cer, wer
from lhotse import load_manifest_lazy

from asr_datamodule import CommonVoiceAsrDataModule
from model import PersianConformerCTC
from persian_text import normalize_persian_for_metric

lhotse.set_audio_duration_mismatch_tolerance(
    float(os.environ["LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE"])
)

NEG_INF = float("-inf")


def _log_add(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def greedy_ctc_decode(
    log_probs: torch.Tensor,
    length: int,
    sp: spm.SentencePieceProcessor,
    blank_id: int = 0,
) -> str:
    t_len = min(int(length), int(log_probs.size(0)))
    if t_len <= 0:
        return ""
    ids = log_probs[:t_len].argmax(dim=-1).tolist()
    collapsed: list[int] = []
    previous = None
    for token_id in ids:
        if token_id != blank_id and token_id != previous:
            collapsed.append(int(token_id))
        previous = int(token_id)
    return sp.decode(collapsed).strip()


def beam_search_ctc_decode(
    log_probs: torch.Tensor,
    length: int,
    sp: spm.SentencePieceProcessor,
    beam_size: int = 10,
    blank_id: int = 0,
    top_k: int = 20,
) -> str:
    """CTC prefix beam search in log-space with per-frame top-k token pruning."""
    t_len = min(int(length), int(log_probs.size(0)))
    if t_len <= 0:
        return ""

    # Ensure valid log-probabilities (no-op if encoder output is already log_softmax).
    frame_log_probs = torch.log_softmax(log_probs[:t_len].float(), dim=-1)
    vocab_size = frame_log_probs.size(-1)
    blank_scores = frame_log_probs[:, blank_id].cpu().tolist()

    if top_k > 0 and top_k < vocab_size:
        k = min(vocab_size, top_k + 1)
        top_vals, top_idxs = torch.topk(frame_log_probs, k=k, dim=-1)
        top_vals_list = top_vals.cpu().tolist()
        top_idxs_list = top_idxs.cpu().tolist()
    else:
        top_vals_list = frame_log_probs.cpu().tolist()
        top_idxs_list = [list(range(vocab_size))] * t_len

    # Maps prefix -> [log_p_ending_in_blank, log_p_ending_in_non_blank]
    beam: dict[tuple[int, ...], list[float]] = {(): [0.0, NEG_INF]}

    for t in range(t_len):
        p_blank = blank_scores[t]
        non_blank_candidates: list[tuple[int, float]] = []
        for tok, score in zip(top_idxs_list[t], top_vals_list[t]):
            if tok == blank_id:
                continue
            non_blank_candidates.append((int(tok), float(score)))
            if top_k > 0 and len(non_blank_candidates) >= top_k:
                break

        next_beam: dict[tuple[int, ...], list[float]] = {}

        for prefix, (p_b, p_nb) in beam.items():
            p_total = _log_add(p_b, p_nb)

            # 1) Emit blank: prefix stays unchanged and now ends in blank.
            same_entry = next_beam.get(prefix)
            if same_entry is None:
                same_entry = [p_total + p_blank, NEG_INF]
                next_beam[prefix] = same_entry
            else:
                same_entry[0] = _log_add(same_entry[0], p_total + p_blank)

            end_tok = prefix[-1] if prefix else None

            # 2) Emit non-blank token.
            for tok, p_tok in non_blank_candidates:
                if tok == end_tok:
                    # Extending a non-blank ending with the same token collapses to prefix.
                    if p_nb != NEG_INF:
                        same_entry[1] = _log_add(same_entry[1], p_nb + p_tok)
                    # Extending a blank ending with the same token appends a new token.
                    if p_b != NEG_INF:
                        new_prefix = prefix + (tok,)
                        new_entry = next_beam.get(new_prefix)
                        if new_entry is None:
                            next_beam[new_prefix] = [NEG_INF, p_b + p_tok]
                        else:
                            new_entry[1] = _log_add(new_entry[1], p_b + p_tok)
                else:
                    new_prefix = prefix + (tok,)
                    new_entry = next_beam.get(new_prefix)
                    if new_entry is None:
                        next_beam[new_prefix] = [NEG_INF, p_total + p_tok]
                    else:
                        new_entry[1] = _log_add(new_entry[1], p_total + p_tok)

        if len(next_beam) > beam_size:
            top_items = sorted(
                next_beam.items(),
                key=lambda item: _log_add(item[1][0], item[1][1]),
                reverse=True,
            )[:beam_size]
            beam = dict(top_items)
        else:
            beam = next_beam

    best_prefix = max(
        beam.items(),
        key=lambda item: _log_add(item[1][0], item[1][1]),
    )[0]
    return sp.decode(list(best_prefix)).strip()


def output_lengths_from_supervisions(
    supervisions: dict,
    batch_size: int,
    subsampling_factor: int,
    device: torch.device,
) -> torch.Tensor:
    # Icefall's encode_supervisions returns the exact subsampled frame lengths
    # expected by k2. Reuse it here to avoid guessing Conv2d length rounding.
    from icefall.utils import encode_supervisions

    segments, _ = encode_supervisions(
        supervisions, subsampling_factor=subsampling_factor
    )
    lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
    for segment in segments:
        batch_idx = int(segment[0].item())
        lengths[batch_idx] = int(segment[2].item())
    return lengths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Greedy and prefix beam search CTC decoding for the Persian icefall/Lhotse recipe."
    )
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--lang-dir", type=Path, default=Path("data/lang_bpe_1024"))
    parser.add_argument("--exp-dir", type=Path, default=Path("conformer_ctc/exp"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Defaults to exp-dir/best-valid-loss.pt",
    )
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument(
        "--normalize-metric-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply normalize_persian_for_metric before scoring WER/CER (use --no-normalize-metric-text for pre-cleaned labels).",
    )
    parser.add_argument(
        "--decode-method",
        choices=("greedy", "beam_search"),
        default="greedy",
        help="CTC decoding algorithm.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=10,
        help="Beam width used when --decode-method=beam_search.",
    )
    parser.add_argument(
        "--beam-top-k",
        type=int,
        default=20,
        help="Top-k non-blank tokens expanded per frame in beam search (0 disables pruning).",
    )
    parser.add_argument("--max-duration", type=float, default=120.0)
    parser.add_argument("--num-buckets", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--feature-mode",
        choices=("precomputed", "on_the_fly"),
        default="precomputed",
        help="Use precomputed Fbank cuts or extract features on the fly.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=None,
        help="Defaults to the rate saved in the checkpoint.",
    )
    parser.add_argument(
        "--subsampling-factor",
        type=int,
        default=None,
        help="Defaults to value stored in checkpoint config",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/decode"))
    args = parser.parse_args()

    if args.beam_size < 1:
        raise ValueError("beam-size must be >= 1")
    if args.beam_top_k < 0:
        raise ValueError("beam-top-k must be >= 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = args.checkpoint or (args.exp_dir / "best-valid-loss.pt")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = state["model_config"]
    blank_id = int(config.get("blank_id", 0))
    model = PersianConformerCTC(
        **{k: v for k, v in config.items() if k != "blank_id"}
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    subsampling = args.subsampling_factor or int(config.get("subsampling_factor", 4))
    saved_training_config = state.get("training_config", {})
    sampling_rate = args.sampling_rate or int(
        saved_training_config.get("sampling_rate", 16000)
    )
    if sampling_rate <= 0:
        raise ValueError("sampling-rate must be positive")

    sp = spm.SentencePieceProcessor(model_file=str(args.lang_dir / "bpe.model"))
    feature_suffix = "_fbank" if args.feature_mode == "precomputed" else ""
    cuts_path = args.manifest_dir / f"cuts_{args.split}{feature_suffix}.jsonl.gz"
    if not cuts_path.is_file():
        raise FileNotFoundError(
            f"Cut manifest not found: {cuts_path}. "
            "For --feature-mode precomputed, run prepare_fbank.sh first."
        )
    cuts = load_manifest_lazy(cuts_path)
    datamodule = CommonVoiceAsrDataModule(
        max_duration=args.max_duration,
        num_buckets=args.num_buckets,
        num_workers=args.num_workers,
        sampling_rate=sampling_rate,
        num_mel_bins=int(config.get("feature_dim", 80)),
        enable_spec_aug=False,
        feature_mode=args.feature_mode,
        persistent_workers=True,
    )
    loader = datamodule.test_dataloaders(cuts)

    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["inputs"].to(device)
            supervisions = batch["supervisions"]
            output, _, _ = model(features, supervisions)
            lengths = output_lengths_from_supervisions(
                supervisions, output.size(0), subsampling, device
            )
            references = list(supervisions["text"])
            cuts_in_batch = supervisions.get("cut", [])
            cut_ids = (
                [cut.id for cut in cuts_in_batch]
                if cuts_in_batch
                else [""] * len(references)
            )

            for i, reference in enumerate(references):
                utt_len = int(lengths[i].item())
                if args.decode_method == "beam_search":
                    prediction = beam_search_ctc_decode(
                        output[i],
                        utt_len,
                        sp,
                        beam_size=args.beam_size,
                        blank_id=blank_id,
                        top_k=args.beam_top_k,
                    )
                else:
                    prediction = greedy_ctc_decode(
                        output[i], utt_len, sp, blank_id=blank_id
                    )

                if args.normalize_metric_text:
                    ref_scored = normalize_persian_for_metric(reference)
                    pred_scored = normalize_persian_for_metric(prediction)
                else:
                    ref_scored = " ".join(str(reference).split())
                    pred_scored = " ".join(str(prediction).split())

                rows.append(
                    {
                        "sample_id": cut_ids[i] if i < len(cut_ids) else "",
                        "reference": reference,
                        "prediction": prediction,
                        "reference_norm": ref_scored,
                        "prediction_norm": pred_scored,
                    }
                )

    if not rows:
        raise RuntimeError(f"No utterances decoded from {cuts_path}")
    result = pd.DataFrame(rows)
    refs = result["reference_norm"].tolist()
    hyps = result["prediction_norm"].tolist()
    metrics = {
        "split": args.split,
        "samples": len(result),
        "wer_percent": 100.0 * wer(refs, hyps),
        "cer_percent": 100.0 * cer(refs, hyps),
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(args.lang_dir / "bpe.model"),
        "decode": (
            "beam_search_ctc" if args.decode_method == "beam_search" else "greedy_ctc"
        ),
        "metric_text_normalized": bool(args.normalize_metric_text),
    }
    if args.decode_method == "beam_search":
        metrics["beam_size"] = args.beam_size
        metrics["beam_top_k"] = args.beam_top_k

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        args.output_dir / "predictions.tsv",
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
