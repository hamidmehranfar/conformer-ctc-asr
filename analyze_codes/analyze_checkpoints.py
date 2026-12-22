#!/usr/bin/env python3
"""Part 3: Layer-wise Weight Drift, Early-Proxy Rank Correlation, and Top-K Checkpoint Averaging."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def extract_state_dict(ckpt: dict) -> dict[str, torch.Tensor]:
    for key in ("model", "model_state_dict", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    raise KeyError(
        f"Could not find model state dict in checkpoint keys: {list(ckpt.keys())}"
    )


def detect_num_encoder_layers(ckpt: dict, sd: dict[str, torch.Tensor]) -> int:
    """Auto-detect total Conformer encoder layers directly from checkpoint weights."""
    indices = [
        int(m.group(1))
        for k in sd
        if (m := re.search(r"encoder\.layers\.(\d+)\.", k)) is not None
    ]
    if indices:
        return max(indices) + 1
    for cfg_key in ("model_config", "args"):
        cfg = ckpt.get(cfg_key)
        if isinstance(cfg, dict) and cfg.get("num_encoder_layers"):
            return int(cfg["num_encoder_layers"])
    return 8


def parameter_group(name: str, num_layers: int, split_idx: int) -> str:
    """Group PersianConformerCTC parameters into interpretable acoustic/linguistic layers."""
    if "encoder_embed" in name or "subsampling" in name:
        return "1_conv_subsampling"
    m = re.search(r"encoder\.layers\.(\d+)\.", name)
    if m:
        idx = int(m.group(1))
        if idx < split_idx:
            return f"2_conformer_lower_0_{split_idx - 1}"
        return f"3_conformer_upper_{split_idx}_{num_layers - 1}"
    if "ctc_output" in name or "output_layer" in name:
        return "4_ctc_head"
    return "5_other"


def load_metrics_jsonl(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def compute_layer_drift(
    exp_dir: Path,
    output_dir: Path,
    metrics_df: pd.DataFrame,
    lower_layer_split: int | None = None,
) -> None:
    ckpt_files = []
    for p in exp_dir.glob("epoch-*.pt"):
        m = re.match(r"epoch-(\d+)\.pt$", p.name)
        if m:
            ckpt_files.append((int(m.group(1)), p))
    ckpt_files.sort(key=lambda x: x[0])
    if len(ckpt_files) < 2:
        print("Skipping weight drift: fewer than 2 epoch-*.pt checkpoints found.")
        return

    print(f"Computing layer-wise weight drift across {len(ckpt_files)} checkpoints...")
    prev_sd = None
    init_sd = None
    num_layers = 8
    split_idx = 4
    drift_rows = []

    for ep, path in ckpt_files:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = {
            k: v.detach().float()
            for k, v in extract_state_dict(ckpt).items()
            if v.is_floating_point()
        }

        if init_sd is None:
            num_layers = detect_num_encoder_layers(ckpt, sd)
            split_idx = (
                lower_layer_split
                if lower_layer_split is not None
                else max(1, num_layers // 2)
            )
            if not (1 <= split_idx < num_layers):
                raise ValueError(
                    f"--lower-layer-split ({split_idx}) must be between 1 and {num_layers - 1}"
                )
            print(
                f"Detected num_encoder_layers={num_layers} -> "
                f"lower=[0..{split_idx - 1}], upper=[{split_idx}..{num_layers - 1}]"
            )
            init_sd = sd
            prev_sd = sd
            continue

        group_step_diff: dict[str, float] = {}
        group_prev_norm: dict[str, float] = {}
        group_cum_diff: dict[str, float] = {}
        group_init_norm: dict[str, float] = {}

        for k, tensor in sd.items():
            grp = parameter_group(k, num_layers=num_layers, split_idx=split_idx)
            diff_sq = float((tensor - prev_sd[k]).pow(2).sum().item())
            prev_sq = float(prev_sd[k].pow(2).sum().item())
            cum_sq = float((tensor - init_sd[k]).pow(2).sum().item())
            init_sq = float(init_sd[k].pow(2).sum().item())

            group_step_diff[grp] = group_step_diff.get(grp, 0.0) + diff_sq
            group_prev_norm[grp] = group_prev_norm.get(grp, 0.0) + prev_sq
            group_cum_diff[grp] = group_cum_diff.get(grp, 0.0) + cum_sq
            group_init_norm[grp] = group_init_norm.get(grp, 0.0) + init_sq

        row = {"epoch": ep}
        for grp in sorted(group_step_diff):
            row[f"step_drift_{grp}"] = np.sqrt(group_step_diff[grp]) / max(
                1e-12, np.sqrt(group_prev_norm[grp])
            )
            row[f"cum_drift_{grp}"] = np.sqrt(group_cum_diff[grp]) / max(
                1e-12, np.sqrt(group_init_norm[grp])
            )
        drift_rows.append(row)
        prev_sd = sd

    drift_df = pd.DataFrame(drift_rows)
    if not metrics_df.empty and "epoch" in metrics_df.columns:
        cols = [
            c
            for c in [
                "epoch",
                "train_loss_per_frame",
                "valid_loss_per_frame",
                "learning_rate",
            ]
            if c in metrics_df.columns
        ]
        drift_df = drift_df.merge(metrics_df[cols], on="epoch", how="left")
    drift_df.to_csv(output_dir / "layer_weight_drift.tsv", sep="\t", index=False)

    # Plot step drift + valid_loss
    fig, ax1 = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    for col in [
        c
        for c in drift_df.columns
        if c.startswith("step_drift_") and not c.endswith("5_other")
    ]:
        ax1.plot(
            drift_df["epoch"],
            drift_df[col],
            lw=1.8,
            label=col.replace("step_drift_", ""),
        )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Relative L2 Weight Drift per Epoch")
    ax1.set_title("Layer-Wise Weight Drift vs. Validation Loss")
    ax1.legend(loc="upper right", fontsize=8)

    if (
        "valid_loss_per_frame" in drift_df.columns
        and drift_df["valid_loss_per_frame"].notna().any()
    ):
        ax2 = ax1.twinx()
        ax2.plot(
            drift_df["epoch"],
            drift_df["valid_loss_per_frame"],
            color="black",
            ls="--",
            lw=1.6,
            label="valid_loss",
        )
        ax2.set_ylabel("Validation CTC Loss / Frame")
        ax2.legend(loc="center right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "fig_layer_weight_drift.png")
    plt.close(fig)


def compute_early_proxy_correlation(
    audio_metrics_dir: Path, split: str, output_dir: Path
) -> None:
    if not audio_metrics_dir.is_dir():
        return
    # Load all available phases
    series_map: dict[str, pd.Series] = {}
    phase_list: list[tuple[int, str, Path]] = []
    for pdir in sorted(audio_metrics_dir.iterdir()):
        sdir = pdir / split
        if not sdir.is_dir():
            continue
        if pdir.name == "before_training":
            phase_list.append((0, pdir.name, sdir))
        else:
            m = re.search(r"(\d+)$", pdir.name)
            if m:
                phase_list.append((int(m.group(1)), pdir.name, sdir))
    phase_list.sort(key=lambda x: x[0])
    if len(phase_list) < 2:
        return

    for ep, name, sdir in phase_list:
        merged = sdir / "utterances.tsv"
        if merged.is_file():
            df = pd.read_csv(
                merged,
                sep="\t",
                usecols=["sample_id", "ctc_loss_nats_per_target_token"],
                dtype={"sample_id": str},
            )
        else:
            shards = sorted(sdir.glob("utterances.rank-*.tsv"))
            if not shards:
                continue
            df = pd.concat(
                [
                    pd.read_csv(
                        p,
                        sep="\t",
                        usecols=["sample_id", "ctc_loss_nats_per_target_token"],
                        dtype={"sample_id": str},
                    )
                    for p in shards
                ],
                ignore_index=True,
            )
        df["ctc_loss_nats_per_target_token"] = pd.to_numeric(
            df["ctc_loss_nats_per_target_token"], errors="coerce"
        )
        series_map[f"E{ep}"] = df.drop_duplicates("sample_id").set_index("sample_id")[
            "ctc_loss_nats_per_target_token"
        ]

    mat = pd.DataFrame(series_map).dropna()
    labels = list(mat.columns)
    n = len(labels)
    rho_mat = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            r, _ = spearmanr(mat.iloc[:, i], mat.iloc[:, j])
            rho_mat[i, j] = rho_mat[j, i] = float(r)
    rho_df = pd.DataFrame(rho_mat, index=labels, columns=labels)
    rho_df.to_csv(output_dir / "early_proxy_spearman_matrix.tsv", sep="\t")

    # Jaccard overlap of top-10% hardest and bottom-20% easiest vs final epoch
    ref_col = labels[-1]
    k_hard = max(1, int(0.10 * len(mat)))
    k_easy = max(1, int(0.20 * len(mat)))
    ref_hard = set(mat[ref_col].nlargest(k_hard).index)
    ref_easy = set(mat[ref_col].nsmallest(k_easy).index)

    overlap_rows = []
    for col in labels:
        cur_hard = set(mat[col].nlargest(k_hard).index)
        cur_easy = set(mat[col].nsmallest(k_easy).index)
        overlap_rows.append(
            {
                "epoch": col,
                f"spearman_vs_{ref_col}": round(float(rho_df.loc[col, ref_col]), 4),
                "top10_hard_jaccard": round(
                    len(cur_hard & ref_hard) / len(cur_hard | ref_hard), 4
                ),
                "top10_hard_recall": round(len(cur_hard & ref_hard) / len(ref_hard), 4),
                "bottom20_easy_jaccard": round(
                    len(cur_easy & ref_easy) / len(cur_easy | ref_easy), 4
                ),
                "bottom20_easy_recall": round(
                    len(cur_easy & ref_easy) / len(ref_easy), 4
                ),
            }
        )
    ov_df = pd.DataFrame(overlap_rows)
    ov_df.to_csv(output_dir / "early_proxy_overlap.tsv", sep="\t", index=False)

    print("\n=== EARLY-PROXY CORRELATION & TOP/BOTTOM OVERLAP ===")
    print(ov_df.to_string(index=False))

    # Heatmap
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=160)
    im = ax.imshow(rho_mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{rho_mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Spearman Rank Correlation")
    ax.set_title("Sample Difficulty Rank Stability Across Epochs")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_early_proxy_spearman.png")
    plt.close(fig)


def average_top_k_checkpoints(
    exp_dir: Path, metrics_df: pd.DataFrame, top_k: int, out_path: Path
) -> None:
    if top_k <= 0:
        return
    if metrics_df.empty or "valid_loss_per_frame" not in metrics_df.columns:
        print(
            "Skipping top-K averaging: metrics.jsonl with valid_loss_per_frame not found."
        )
        return

    candidates = []
    for _, row in metrics_df.sort_values("valid_loss_per_frame").iterrows():
        ep = int(row["epoch"])
        p = exp_dir / f"epoch-{ep}.pt"
        if p.is_file():
            candidates.append((ep, float(row["valid_loss_per_frame"]), p))
        if len(candidates) >= top_k:
            break

    if len(candidates) < 2:
        print("Not enough epoch-*.pt files for averaging.")
        return

    print(
        "Averaging top-K best checkpoints:",
        [(ep, round(vl, 5)) for ep, vl, _ in candidates],
    )
    avg_sd: dict[str, torch.Tensor] = {}
    template_ckpt = None

    for idx, (_, _, path) in enumerate(candidates):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = extract_state_dict(ckpt)
        if idx == 0:
            template_ckpt = ckpt
            for k, v in sd.items():
                avg_sd[k] = (
                    v.detach().to(torch.float64)
                    if v.is_floating_point()
                    else v.detach().clone()
                )
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg_sd[k] += v.detach().to(torch.float64)

    for k, v in avg_sd.items():
        if v.is_floating_point():
            orig_dtype = extract_state_dict(template_ckpt)[k].dtype
            avg_sd[k] = (v / len(candidates)).to(orig_dtype)

    out_ckpt = {
        "model": avg_sd,
        "model_config": template_ckpt.get("model_config", {}),
        "training_config": template_ckpt.get("training_config", {}),
        "averaged_epochs": [ep for ep, _, _ in candidates],
        "averaged_valid_losses": [vl for _, vl, _ in candidates],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_path)
    print(f"Saved averaged checkpoint to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Checkpoint drift, early-proxy stability, and top-K averaging."
    )
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--average-top-k",
        type=int,
        default=5,
        help="Average top-K lowest valid_loss checkpoints (0 to skip)",
    )
    parser.add_argument(
        "--lower-layer-split",
        type=int,
        default=None,
        help="Optional boundary index between lower and upper encoder layers (default: auto num_encoder_layers // 2).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    hist_path = args.exp_dir / "history.jsonl"
    if not hist_path.is_file():
        hist_path = args.exp_dir / "metrics.jsonl"
    metrics_df = load_metrics_jsonl(hist_path)

    compute_layer_drift(
        args.exp_dir,
        args.output_dir,
        metrics_df,
        lower_layer_split=args.lower_layer_split,
    )

    compute_early_proxy_correlation(
        args.exp_dir / "audio_metrics", args.split, args.output_dir
    )
    if args.average_top_k > 0:
        average_top_k_checkpoints(
            args.exp_dir,
            metrics_df,
            args.average_top_k,
            args.exp_dir / f"averaged-top{args.average_top_k}.pt",
        )


if __name__ == "__main__":
    main()
