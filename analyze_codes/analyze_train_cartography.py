#!/usr/bin/env python3
"""Part 1: ASR Training Data Cartography & Structural Analysis (Common Voice Persian)."""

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
from scipy.stats import spearmanr


def discover_phases(audio_metrics_dir: Path, split: str) -> list[tuple[int, str, Path]]:
    """Return sorted list of (epoch_int, phase_name, split_dir). before_training -> epoch 0."""
    phases: list[tuple[int, str, Path]] = []
    for phase_dir in sorted(audio_metrics_dir.iterdir()):
        if not phase_dir.is_dir():
            continue
        split_dir = phase_dir / split
        if not split_dir.is_dir():
            continue
        name = phase_dir.name
        if name == "before_training":
            phases.append((0, name, split_dir))
        else:
            m = re.search(r"(\d+)$", name)
            if m:
                phases.append((int(m.group(1)), name, split_dir))
    phases.sort(key=lambda x: x[0])
    if not phases:
        raise FileNotFoundError(
            f"No phase/{split} directories found under {audio_metrics_dir}"
        )
    return phases


def load_utterances_tsv(split_dir: Path) -> pd.DataFrame:
    """Load utterances.tsv if present, otherwise concatenate utterances.rank-*.tsv."""
    merged = split_dir / "utterances.tsv"
    if merged.is_file():
        df = pd.read_csv(
            merged,
            sep="\t",
            dtype={"sample_id": str, "speaker_id": str},
            keep_default_na=False,
        )
    else:
        shards = sorted(split_dir.glob("utterances.rank-*.tsv"))
        if not shards:
            raise FileNotFoundError(f"No utterances TSV found in {split_dir}")
        df = pd.concat(
            [
                pd.read_csv(
                    p,
                    sep="\t",
                    dtype={"sample_id": str, "speaker_id": str},
                    keep_default_na=False,
                )
                for p in shards
            ],
            ignore_index=True,
        )
    df = df.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    num_cols = [
        "duration_s",
        "num_output_frames",
        "num_target_tokens",
        "ctc_loss_nats",
        "ctc_loss_nats_per_target_token",
        "ctc_loss_nats_per_frame",
        "mean_entropy_nats",
        "mean_non_blank_entropy_nats",
        "mean_max_posterior",
        "mean_blank_posterior",
        "blank_frame_ratio",
        "utterance_wer",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    x = x[np.isfinite(x) & (x >= 0)]
    if len(x) == 0 or x.sum() == 0:
        return float("nan")
    n = len(x)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def fit_length_residual(
    y: pd.Series, duration: pd.Series, chars_per_sec: pd.Series
) -> pd.Series:
    """Linear regression residual of loss on [1, duration, log(duration), chars_per_sec]."""
    mask = (
        np.isfinite(y)
        & np.isfinite(duration)
        & np.isfinite(chars_per_sec)
        & (duration > 0)
    )
    res = pd.Series(np.nan, index=y.index, dtype=np.float64)
    if mask.sum() < 20:
        return res
    X = np.column_stack(
        [
            np.ones(mask.sum()),
            duration[mask].to_numpy(),
            np.log(duration[mask].to_numpy()),
            chars_per_sec[mask].to_numpy(),
        ]
    )
    yv = y[mask].to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res.loc[mask] = yv - X @ beta
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze train audio_metrics for ASR Data Selection."
    )
    parser.add_argument(
        "--audio-metrics-dir",
        type=Path,
        required=True,
        help="Path to exp_dir/audio_metrics",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Subfolder name under each phase (e.g. train or validated)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--easy-wer-thresh",
        type=float,
        default=0.0,
        help="Max WER (%) at earliest trained epoch for Easy",
    )
    parser.add_argument(
        "--hard-loss-quantile",
        type=float,
        default=0.90,
        help="Quantile of final token loss for Hard Tail",
    )
    parser.add_argument(
        "--hard-wer-thresh",
        type=float,
        default=80.0,
        help="Min final WER (%) for Hard Tail",
    )
    parser.add_argument(
        "--top-n-inspect",
        type=int,
        default=20,
        help="Number of extreme samples to export per category",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    phases = discover_phases(args.audio_metrics_dir, args.split)
    print("Discovered phases:", [(ep, name) for ep, name, _ in phases])

    # Build wide table keyed by sample_id
    base_df = None
    trained_epochs: list[int] = []
    has_epoch0 = False

    for ep, name, split_dir in phases:
        df = load_utterances_tsv(split_dir)
        tag = f"e{ep}"
        if ep == 0:
            has_epoch0 = True
        else:
            trained_epochs.append(ep)

        if base_df is None:
            meta_cols = [
                c
                for c in [
                    "sample_id",
                    "audio_path",
                    "speaker_id",
                    "duration_s",
                    "reference",
                    "reference_normalized",
                ]
                if c in df.columns
            ]
            base_df = df[meta_cols].copy()

        metric_map = {
            "ctc_loss_nats": f"loss_raw_{tag}",
            "ctc_loss_nats_per_target_token": f"loss_tok_{tag}",
            "ctc_loss_nats_per_frame": f"loss_frm_{tag}",
            "utterance_wer": f"wer_{tag}",
            "mean_entropy_nats": f"ent_{tag}",
            "mean_non_blank_entropy_nats": f"nb_ent_{tag}",
            "prediction": f"pred_{tag}",
            "prediction_normalized": f"pred_norm_{tag}",
        }
        keep = ["sample_id"] + [c for c in metric_map if c in df.columns]
        sub = df[keep].rename(columns=metric_map)
        base_df = base_df.merge(sub, on="sample_id", how="inner")

    assert (
        base_df is not None and len(trained_epochs) >= 1
    ), "Need at least one trained epoch."
    e_first = trained_epochs[0]
    e_last = trained_epochs[-1]

    # Reference text features & speaking rate
    ref_col = (
        "reference_normalized"
        if "reference_normalized" in base_df.columns
        else "reference"
    )
    base_df["ref_chars"] = base_df[ref_col].astype(str).str.len()
    base_df["ref_words"] = base_df[ref_col].astype(str).str.split().str.len()
    base_df["chars_per_sec"] = base_df["ref_chars"] / base_df["duration_s"].replace(
        0, np.nan
    )
    base_df["sentence_freq_in_train"] = base_df.groupby(ref_col)["sample_id"].transform(
        "count"
    )
    base_df["speaker_utterances_in_train"] = base_df.groupby("speaker_id")[
        "sample_id"
    ].transform("count")

    # Core Cartography metrics (token-normalized CTC loss)
    tok_cols = [
        f"loss_tok_e{ep}"
        for ep in trained_epochs
        if f"loss_tok_e{ep}" in base_df.columns
    ]
    wer_cols = [
        f"wer_e{ep}" for ep in trained_epochs if f"wer_e{ep}" in base_df.columns
    ]

    base_df["loss_tok_mean"] = base_df[tok_cols].mean(axis=1)
    base_df["loss_tok_std"] = (
        base_df[tok_cols].std(axis=1) if len(tok_cols) > 1 else 0.0
    )
    base_df["loss_tok_first"] = base_df[f"loss_tok_e{e_first}"]
    base_df["loss_tok_final"] = base_df[f"loss_tok_e{e_last}"]
    base_df["loss_gain"] = base_df["loss_tok_first"] - base_df["loss_tok_final"]

    if has_epoch0 and "loss_tok_e0" in base_df.columns:
        base_df["rel_drop_from_e0"] = (
            base_df["loss_tok_e0"] - base_df["loss_tok_final"]
        ) / base_df["loss_tok_e0"].replace(0, np.nan)

    if wer_cols:
        base_df["wer_first"] = base_df[f"wer_e{e_first}"]
        base_df["wer_final"] = base_df[f"wer_e{e_last}"]
        base_df["wer_gain"] = base_df["wer_first"] - base_df["wer_final"]
        base_df["forgetting_wer"] = base_df["wer_final"] > base_df["wer_first"] + 1e-6
        if len(wer_cols) >= 3:
            # Any increase between consecutive checkpoints
            wmat = base_df[wer_cols].to_numpy()
            base_df["forgetting_events"] = np.nansum(
                np.diff(wmat, axis=1) > 1e-6, axis=1
            )
        else:
            base_df["forgetting_events"] = base_df["forgetting_wer"].astype(int)
    else:
        base_df["forgetting_wer"] = (
            base_df["loss_tok_final"] > base_df["loss_tok_first"]
        )
        base_df["forgetting_events"] = base_df["forgetting_wer"].astype(int)

    # Length-debiased residual loss
    base_df["loss_tok_final_residual"] = fit_length_residual(
        base_df["loss_tok_final"], base_df["duration_s"], base_df["chars_per_sec"]
    )

    # 4-Region Cartography classification
    hard_loss_cut = float(base_df["loss_tok_final"].quantile(args.hard_loss_quantile))
    easy_loss_cut = float(base_df["loss_tok_first"].quantile(0.25))

    is_hard_tail = (base_df["loss_tok_final"] >= hard_loss_cut) & (
        (base_df["wer_final"] >= args.hard_wer_thresh)
        if "wer_final" in base_df.columns
        else True
    )
    is_easy = (
        (~is_hard_tail)
        & (base_df["loss_tok_first"] <= easy_loss_cut)
        & (
            (
                (base_df["wer_first"] <= args.easy_wer_thresh)
                & (base_df["wer_final"] <= args.easy_wer_thresh)
            )
            if "wer_first" in base_df.columns
            else (base_df["loss_tok_final"] <= easy_loss_cut)
        )
    )
    is_forgetting = (
        (~is_hard_tail)
        & (~is_easy)
        & (
            (base_df["forgetting_events"] >= 1)
            & (base_df["loss_tok_final"] > base_df["loss_tok_first"])
        )
    )

    regime = np.full(len(base_df), "2_ambiguous_high_gain", dtype=object)
    regime[is_easy] = "1_easy_redundant"
    regime[is_hard_tail] = "3_hard_tail_noisy"
    regime[is_forgetting] = "4_forgetting_unstable"
    base_df["regime"] = regime

    # 1) Correlations with duration & speaking rate
    corr_report = {}
    for metric in [
        f"loss_raw_e{e_last}",
        "loss_tok_final",
        f"loss_frm_e{e_last}",
        "loss_tok_final_residual",
        "wer_final",
    ]:
        if metric not in base_df.columns:
            continue
        corr_report[metric] = {}
        for feat in [
            "duration_s",
            "ref_chars",
            "chars_per_sec",
            "sentence_freq_in_train",
            "speaker_utterances_in_train",
        ]:
            sub = base_df[[metric, feat]].dropna()
            rho, pval = (
                spearmanr(sub[metric], sub[feat]) if len(sub) > 10 else (np.nan, np.nan)
            )
            corr_report[metric][feat] = {
                "spearman_rho": round(float(rho), 4),
                "p_value": float(pval),
            }

    # 2) Regime breakdown
    regime_summary = (
        base_df.groupby("regime")
        .agg(
            count=("sample_id", "count"),
            hours=("duration_s", lambda s: s.sum() / 3600.0),
            unique_speakers=("speaker_id", "nunique"),
            mean_duration_s=("duration_s", "mean"),
            mean_chars_per_sec=("chars_per_sec", "mean"),
            mean_sentence_freq=("sentence_freq_in_train", "mean"),
            mean_loss_first=("loss_tok_first", "mean"),
            mean_loss_final=("loss_tok_final", "mean"),
            mean_wer_final=(
                ("wer_final", "mean")
                if "wer_final" in base_df.columns
                else ("loss_tok_final", "mean")
            ),
        )
        .reset_index()
    )
    regime_summary["pct_samples"] = 100.0 * regime_summary["count"] / len(base_df)
    regime_summary["pct_hours"] = (
        100.0 * regime_summary["hours"] / (base_df["duration_s"].sum() / 3600.0)
    )

    # 3) Speaker concentration & sentence repetition tables
    spk_stats = (
        base_df.groupby("speaker_id")
        .agg(
            utterances=("sample_id", "count"),
            hours=("duration_s", lambda s: s.sum() / 3600.0),
            mean_loss_final=("loss_tok_final", "mean"),
            mean_wer_final=(
                ("wer_final", "mean")
                if "wer_final" in base_df.columns
                else ("loss_tok_final", "mean")
            ),
            pct_hard=("regime", lambda s: 100.0 * (s == "3_hard_tail_noisy").mean()),
            pct_easy=("regime", lambda s: 100.0 * (s == "1_easy_redundant").mean()),
        )
        .sort_values("hours", ascending=False)
        .reset_index()
    )
    total_hours = spk_stats["hours"].sum()
    n_spk = len(spk_stats)
    speaker_concentration = {
        "num_speakers": int(n_spk),
        "gini_hours": round(gini_coefficient(spk_stats["hours"].to_numpy()), 4),
        "top_1pct_speakers_hours_share": round(
            100.0
            * spk_stats.head(max(1, int(0.01 * n_spk)))["hours"].sum()
            / total_hours,
            2,
        ),
        "top_5pct_speakers_hours_share": round(
            100.0
            * spk_stats.head(max(1, int(0.05 * n_spk)))["hours"].sum()
            / total_hours,
            2,
        ),
        "top_10pct_speakers_hours_share": round(
            100.0
            * spk_stats.head(max(1, int(0.10 * n_spk)))["hours"].sum()
            / total_hours,
            2,
        ),
    }

    # Sentence repetition buckets
    base_df["sent_freq_bin"] = pd.cut(
        base_df["sentence_freq_in_train"],
        bins=[0, 1, 2, 5, 10, 50, 100000],
        labels=["1", "2", "3-5", "6-10", "11-50", ">50"],
    )
    rep_table = (
        base_df.groupby("sent_freq_bin", observed=False)
        .agg(
            count=("sample_id", "count"),
            mean_loss_final=("loss_tok_final", "mean"),
            mean_wer_first=(
                ("wer_first", "mean")
                if "wer_first" in base_df.columns
                else ("loss_tok_first", "mean")
            ),
            mean_wer_final=(
                ("wer_final", "mean")
                if "wer_final" in base_df.columns
                else ("loss_tok_final", "mean")
            ),
            pct_easy=("regime", lambda s: 100.0 * (s == "1_easy_redundant").mean()),
            pct_hard=("regime", lambda s: 100.0 * (s == "3_hard_tail_noisy").mean()),
        )
        .reset_index()
    )

    # Speaking rate extremes
    base_df["rate_bin"] = pd.cut(
        base_df["chars_per_sec"],
        bins=[0, 4, 7, 10, 14, 20, 1000],
        labels=["<4", "4-7", "7-10", "10-14", "14-20", ">20"],
    )
    rate_table = (
        base_df.groupby("rate_bin", observed=False)
        .agg(
            count=("sample_id", "count"),
            mean_loss_final=("loss_tok_final", "mean"),
            mean_wer_final=(
                ("wer_final", "mean")
                if "wer_final" in base_df.columns
                else ("loss_tok_final", "mean")
            ),
            pct_hard=("regime", lambda s: 100.0 * (s == "3_hard_tail_noisy").mean()),
        )
        .reset_index()
    )

    # Save tables & full cartography dataset
    base_df.to_csv(args.output_dir / "train_cartography.tsv", sep="\t", index=False)
    regime_summary.to_csv(args.output_dir / "regime_summary.tsv", sep="\t", index=False)
    spk_stats.to_csv(args.output_dir / "speaker_stats.tsv", sep="\t", index=False)
    rep_table.to_csv(
        args.output_dir / "sentence_repetition_stats.tsv", sep="\t", index=False
    )
    rate_table.to_csv(
        args.output_dir / "speaking_rate_stats.tsv", sep="\t", index=False
    )

    # Export qualitative sanity check samples (top-N from each extreme)
    inspect_cols = [
        c
        for c in [
            "sample_id",
            "speaker_id",
            "duration_s",
            "chars_per_sec",
            "sentence_freq_in_train",
            "regime",
            "loss_tok_first",
            "loss_tok_final",
            "loss_gain",
            "wer_first",
            "wer_final",
            "reference",
            f"pred_e{e_last}",
        ]
        if c in base_df.columns
    ]
    base_df.nlargest(args.top_n_inspect, "loss_tok_final")[inspect_cols].to_csv(
        args.output_dir / "inspect_top_hardest.tsv", sep="\t", index=False
    )
    base_df.nsmallest(args.top_n_inspect, "loss_tok_first")[inspect_cols].to_csv(
        args.output_dir / "inspect_top_easiest.tsv", sep="\t", index=False
    )
    base_df.nlargest(args.top_n_inspect, "loss_gain")[inspect_cols].to_csv(
        args.output_dir / "inspect_top_high_gain.tsv", sep="\t", index=False
    )
    base_df[base_df["regime"] == "4_forgetting_unstable"].nlargest(
        args.top_n_inspect, "loss_tok_final"
    )[inspect_cols].to_csv(
        args.output_dir / "inspect_top_forgetting.tsv", sep="\t", index=False
    )

    report = {
        "num_samples": int(len(base_df)),
        "total_hours": round(float(base_df["duration_s"].sum() / 3600.0), 3),
        "epochs_analyzed": [ep for ep, _, _ in phases],
        "hard_loss_threshold_q": args.hard_loss_quantile,
        "hard_loss_threshold_val": round(hard_loss_cut, 5),
        "easy_loss_threshold_val": round(easy_loss_cut, 5),
        "correlations": corr_report,
        "speaker_concentration": speaker_concentration,
    }
    (args.output_dir / "cartography_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- Plots ---
    # Plot 1: 2D Data Map (Final Loss vs Gain) & (Mean Loss vs Std)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    colors = {
        "1_easy_redundant": "#2b8cbe",
        "2_ambiguous_high_gain": "#31a354",
        "3_hard_tail_noisy": "#de2d26",
        "4_forgetting_unstable": "#ff7f00",
    }
    sample_plot = base_df.sample(min(25000, len(base_df)), random_state=42)
    xlim = float(base_df["loss_tok_final"].quantile(0.995))
    ylim_lo = float(base_df["loss_gain"].quantile(0.005))
    ylim_hi = float(base_df["loss_gain"].quantile(0.995))

    for reg, color in colors.items():
        sub = sample_plot[sample_plot["regime"] == reg]
        axes[0].scatter(
            sub["loss_tok_final"], sub["loss_gain"], s=3, alpha=0.35, c=color, label=reg
        )
        axes[1].scatter(
            sub["loss_tok_mean"],
            sub["loss_tok_std"],
            s=3,
            alpha=0.35,
            c=color,
            label=reg,
        )

    axes[0].set_xlim(0, xlim)
    axes[0].set_ylim(ylim_lo, ylim_hi)
    axes[0].axhline(0, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel(f"Final CTC Loss / Target Token (Epoch {e_last})")
    axes[0].set_ylabel(f"Learning Gain: Loss(E{e_first}) - Loss(E{e_last})")
    axes[0].set_title("ASR Data Map: Final Difficulty vs. Learnability")
    axes[0].legend(markerscale=4, fontsize=8)

    axes[1].set_xlim(0, float(base_df["loss_tok_mean"].quantile(0.995)))
    axes[1].set_ylim(0, float(base_df["loss_tok_std"].quantile(0.995)) + 1e-6)
    axes[1].set_xlabel("Mean CTC Loss / Target Token")
    axes[1].set_ylabel("Std of CTC Loss Across Epochs")
    axes[1].set_title("ASR Data Cartography: Mean vs. Variability")
    axes[1].legend(markerscale=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_data_map.png")
    plt.close(fig)

    # Plot 2: Loss distribution evolution across epochs
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    upper = float(base_df[f"loss_tok_e{e_first}"].quantile(0.99))
    for ep in trained_epochs:
        vals = base_df[f"loss_tok_e{ep}"].dropna()
        ax.hist(
            vals.clip(upper=upper),
            bins=80,
            density=True,
            histtype="step",
            lw=1.6,
            label=f"Epoch {ep}",
        )
    ax.set_xlabel("CTC Loss per Target Token (clipped at 99th pct)")
    ax.set_ylabel("Density")
    ax.set_title("Training Loss Distribution Across Checkpoints")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_loss_histograms.png")
    plt.close(fig)

    # Plot 3: Speaker Lorenz curve & Sentence Repetition vs WER
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    sorted_h = np.sort(spk_stats["hours"].to_numpy())
    cum_h = np.cumsum(sorted_h) / sorted_h.sum()
    cum_spk = np.linspace(0, 1, len(sorted_h))
    axes[0].plot(
        cum_spk, cum_h, lw=2, label=f"Gini = {speaker_concentration['gini_hours']:.3f}"
    )
    axes[0].plot([0, 1], [0, 1], ls="--", color="gray")
    axes[0].set_xlabel("Cumulative Fraction of Speakers")
    axes[0].set_ylabel("Cumulative Fraction of Audio Hours")
    axes[0].set_title("Speaker Concentration (Lorenz Curve)")
    axes[0].legend()

    axes[1].bar(
        rep_table["sent_freq_bin"].astype(str),
        rep_table["mean_wer_final"],
        color="#3182bd",
    )
    axes[1].set_xlabel("Sentence Repetition Count in Train")
    axes[1].set_ylabel(f"Mean Utterance WER (%) at Epoch {e_last}")
    axes[1].set_title("Effect of In-Train Sentence Repetition on Final WER")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_speaker_and_repetition.png")
    plt.close(fig)

    print("\n=== REGIME SUMMARY ===")
    print(regime_summary.to_string(index=False))
    print("\n=== SPEAKER CONCENTRATION ===")
    print(json.dumps(speaker_concentration, indent=2))
    print("\n=== CORRELATIONS (Spearman) ===")
    print(json.dumps(corr_report, indent=2))


if __name__ == "__main__":
    main()
