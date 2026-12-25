from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def select_indices(
    df: pd.DataFrame,
    strategy: str,
    fraction: float,
    seed: int = 42,
    epoch: int = 0,
    length_mode: str = "balanced",
) -> np.ndarray:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    n = len(df)
    if n == 0:
        raise ValueError("Cannot select from an empty metadata table")
    k = n if fraction == 1 else max(1, int(round(n * fraction)))
    if strategy == "none":
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed + epoch)
    if strategy == "random":
        return np.sort(rng.choice(n, size=k, replace=False).astype(np.int64))
    if strategy != "audio_length":
        raise ValueError(f"Unknown selection strategy: {strategy}")
    durations = pd.to_numeric(df["duration_s"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("duration_s must contain only finite positive values")
    order = np.argsort(durations, kind="stable")
    if length_mode == "shortest":
        return np.sort(order[:k].astype(np.int64))
    if length_mode == "longest":
        return np.sort(order[-k:].astype(np.int64))
    if length_mode != "balanced":
        raise ValueError("length_mode must be shortest, longest, or balanced")

    buckets = [
        rng.permutation(x) for x in np.array_split(order, min(10, n, k)) if len(x)
    ]
    selected: list[int] = []
    cursors = [0] * len(buckets)
    offset = int(rng.integers(len(buckets)))
    while len(selected) < k:
        progressed = False
        for j in range(len(buckets)):
            b = (j + offset) % len(buckets)
            if cursors[b] < len(buckets[b]):
                selected.append(int(buckets[b][cursors[b]]))
                cursors[b] += 1
                progressed = True
                if len(selected) == k:
                    break
        if not progressed:
            break
    return np.sort(np.asarray(selected, dtype=np.int64))


def select_sample_ids(
    df: pd.DataFrame,
    strategy: str,
    fraction: float,
    seed: int,
    epoch: int,
    length_mode: str,
) -> list[str]:
    indices = select_indices(df, strategy, fraction, seed, epoch, length_mode)
    id_column = "cut_id" if "cut_id" in df.columns else "sample_id"
    return df.iloc[indices][id_column].astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a Common Voice subset and write a Lhotse CutSet manifest."
    )
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument(
        "--split",
        type=str,
        default="validated",
        help="Manifest split name to select from (e.g. validated or train).",
    )
    parser.add_argument("--strategy", choices=("random", "audio_length"), required=True)
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--length-mode", choices=("shortest", "longest", "balanced"), default="balanced"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.0,
        help="Optional sample duration filter.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="Optional sample duration filter; 0 disables it.",
    )
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--output-cuts", type=Path, required=True)
    parser.add_argument("--output-ids", type=Path, default=None)
    args = parser.parse_args()

    if not args.split.strip():
        raise ValueError("split must be non-empty")
    metadata_path = args.manifest_dir / f"metadata_{args.split}.tsv"
    cuts_path = args.manifest_dir / f"cuts_{args.split}.jsonl.gz"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    if not cuts_path.is_file():
        raise FileNotFoundError(cuts_path)

    df = pd.read_csv(metadata_path, sep="\t", keep_default_na=False)
    if args.min_duration < 0 or args.max_duration < 0:
        raise ValueError("duration thresholds cannot be negative")
    if args.max_duration > 0 and args.min_duration > args.max_duration:
        raise ValueError("min-duration cannot exceed max-duration")
    original_rows = len(df)
    durations = pd.to_numeric(df["duration_s"], errors="raise")
    eligible = pd.Series(True, index=df.index)
    if args.min_duration > 0:
        eligible &= durations >= args.min_duration
    if args.max_duration > 0:
        eligible &= durations <= args.max_duration
    df = df.loc[eligible].reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"No {args.split} samples remain after duration filtering")
    selected_ids = select_sample_ids(
        df, args.strategy, args.fraction, args.seed, args.epoch, args.length_mode
    )
    selected_set = set(selected_ids)

    from lhotse import load_manifest_lazy

    cuts = load_manifest_lazy(cuts_path)
    selected_cuts = cuts.filter(lambda cut: cut.id in selected_set)
    args.output_cuts.parent.mkdir(parents=True, exist_ok=True)
    selected_cuts.to_file(args.output_cuts)

    ids_path = args.output_ids or args.output_cuts.with_suffix(
        args.output_cuts.suffix + ".ids.txt"
    )
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.write_text("\n".join(selected_ids) + "\n", encoding="utf-8")
    id_col = "cut_id" if "cut_id" in df.columns else "sample_id"
    report = {
        "split": args.split,
        "strategy": args.strategy,
        "fraction": args.fraction,
        "seed": args.seed,
        "epoch": args.epoch,
        "length_mode": args.length_mode,
        "input_samples": original_rows,
        "eligible_samples": len(df),
        "duration_filtered_samples": original_rows - len(df),
        "min_duration": args.min_duration,
        "max_duration": args.max_duration,
        "selected_samples": len(selected_ids),
        "selected_hours": round(
            float(
                df[df[id_col].astype(str).isin(selected_set)]
                .duration_s.astype(float)
                .sum()
            )
            / 3600,
            4,
        ),
        "output_cuts": str(args.output_cuts),
        "output_ids": str(ids_path),
    }
    with open(
        args.output_cuts.with_suffix(".selection.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


def select_ddp_sample_ids(
    df: pd.DataFrame,
    method: str,
    keep_ratio: float,
    seed: int,
    epoch: int,
    num_epochs: int,
    loss_scores: dict[str, float] | None = None,
    easy2hard_final_random_fraction: float = 1.0 / 3.0,
    schedule_start_epoch: int = 0,
) -> tuple[list[str], dict]:
    """Select sample IDs using the instance-wise strategies in DDP-ASR.

    Methods:
      - none: retain the complete training set;
      - static: one deterministic random coreset (same IDs every epoch);
      - random: a new random coreset each epoch;
      - easy: retain the lowest per-utterance CTC-loss scores;
      - hard: retain the highest per-utterance CTC-loss scores;
      - easy2hard: progressively replace random samples with high-loss samples.

    For score-based methods, samples without a score (e.g. rare non-finite CTC
    cases or a distributed sampler's dropped tail) are used as random fallbacks
    until enough scores are available. The recipe's default one-epoch full-data
    warm-up is intended to provide a score for every training utterance.
    """
    valid_methods = {"none", "static", "random", "easy", "hard", "easy2hard"}
    if method not in valid_methods:
        raise ValueError(
            f"method must be one of {sorted(valid_methods)}, got {method!r}"
        )
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1]")
    if not 0.0 <= easy2hard_final_random_fraction <= 1.0:
        raise ValueError("easy2hard_final_random_fraction must be in [0, 1]")
    if num_epochs < 1:
        raise ValueError("num_epochs must be positive")
    if "cut_id" in df.columns:
        ids = df["cut_id"].astype(str).to_numpy()
    elif "sample_id" in df.columns:
        ids = df["sample_id"].astype(str).to_numpy()
    else:
        raise ValueError("Metadata must contain cut_id or sample_id")
    if len(ids) == 0:
        raise ValueError("Cannot select from an empty metadata table")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Training metadata contains duplicate sample IDs")

    n = len(ids)
    keep_count = n if keep_ratio >= 1.0 else max(1, int(round(n * keep_ratio)))
    rng = np.random.default_rng(seed + (0 if method == "static" else epoch))

    if method == "none" or keep_count == n:
        return ids.tolist(), {
            "method": method,
            "keep_ratio": keep_ratio,
            "selected": n,
            "available": n,
            "score_selected": 0,
            "random_selected": n,
            "epsilon": None,
        }

    if method in {"static", "random"}:
        indices = np.sort(rng.choice(n, size=keep_count, replace=False))
        return ids[indices].tolist(), {
            "method": method,
            "keep_ratio": keep_ratio,
            "selected": int(len(indices)),
            "available": n,
            "score_selected": 0,
            "random_selected": int(len(indices)),
            "epsilon": None,
        }

    scores = loss_scores or {}
    finite_scores = {
        str(sample_id): float(score)
        for sample_id, score in scores.items()
        if np.isfinite(score)
    }
    scored_indices = [
        i for i, sample_id in enumerate(ids) if sample_id in finite_scores
    ]
    unscored_indices = [
        i for i, sample_id in enumerate(ids) if sample_id not in finite_scores
    ]

    # Randomly permute ties deterministically so ties do not always favor the
    # same manifest order. The actual score remains the primary sort key.
    scored_permutation = rng.permutation(scored_indices).tolist()
    descending = method in {"hard", "easy2hard"}
    ordered_scored = sorted(
        scored_permutation,
        key=lambda i: finite_scores[ids[i]],
        reverse=descending,
    )

    if method in {"easy", "hard"}:
        scored_count = min(keep_count, len(ordered_scored))
        chosen = ordered_scored[:scored_count]
        random_count = keep_count - scored_count
        if random_count:
            chosen_set = set(chosen)
            remaining = [i for i in range(n) if i not in chosen_set]
            fallback = rng.choice(remaining, size=random_count, replace=False).tolist()
            chosen.extend(int(i) for i in fallback)
        epsilon = None
        score_count = scored_count

    else:  # easy2hard
        pruning_epochs = max(1, num_epochs - schedule_start_epoch)
        pruning_epoch = max(0, epoch - schedule_start_epoch)
        progress = pruning_epoch / max(1, pruning_epochs - 1)
        epsilon = 1.0 - (1.0 - easy2hard_final_random_fraction) * progress
        epsilon = float(np.clip(epsilon, easy2hard_final_random_fraction, 1.0))
        random_count = min(keep_count, int(round(epsilon * keep_count)))
        score_count = keep_count - random_count
        score_count = min(score_count, len(ordered_scored))
        chosen = ordered_scored[:score_count]
        random_count = keep_count - len(chosen)
        chosen_set = set(chosen)
        remaining = [i for i in range(n) if i not in chosen_set]
        if random_count:
            fallback = rng.choice(remaining, size=random_count, replace=False).tolist()
            chosen.extend(int(i) for i in fallback)

    selected = ids[np.asarray(chosen, dtype=np.int64)].tolist()
    if len(selected) != keep_count or len(set(selected)) != keep_count:
        raise RuntimeError(
            f"DDP selection produced {len(selected)} unique IDs; expected {keep_count}"
        )
    return selected, {
        "method": method,
        "keep_ratio": keep_ratio,
        "selected": len(selected),
        "available": n,
        "scored_available": len(scored_indices),
        "unscored_available": len(unscored_indices),
        "score_selected": int(score_count),
        "random_selected": int(keep_count - score_count),
        "epsilon": epsilon,
    }
