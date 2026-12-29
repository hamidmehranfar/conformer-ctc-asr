#!/usr/bin/env python3
"""Comprehensive analyzer for DDP-ASR runs (history.jsonl, summary.json, ddp_scores/, selections/).

Works for a single run (e.g., exp_ddp_easy_70) or side-by-side comparison of multiple runs
(e.g., exp_baseline, exp_ddp_random_70, exp_ddp_easy_70, exp_ddp_hard_70, exp_ddp_easy2hard_70).
"""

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


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    x = x[np.isfinite(x) & (x >= 0)]
    if len(x) == 0 or x.sum() == 0:
        return float("nan")
    n = len(x)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def load_jsonl(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_train_metadata(meta_tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(meta_tsv, sep="\t", dtype=str, keep_default_na=False)
    id_col = "cut_id" if "cut_id" in df.columns else "sample_id"
    spk_col = "client_id" if "client_id" in df.columns else "speaker_id"
    txt_col = (
        "text_normalized"
        if "text_normalized" in df.columns
        else ("text_raw" if "text_raw" in df.columns else "reference")
    )
    out = pd.DataFrame(
        {
            "sample_id": df[id_col].astype(str),
            "speaker_id": df[spk_col].astype(str) if spk_col in df.columns else "",
            "duration_s": pd.to_numeric(df["duration_s"], errors="coerce"),
            "text": df[txt_col].astype(str) if txt_col in df.columns else "",
        }
    )
    out = out.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    out["ref_chars"] = out["text"].str.len()
    out["chars_per_sec"] = out["ref_chars"] / out["duration_s"].replace(0, np.nan)
    out["speaker_utterances_in_train"] = out.groupby("speaker_id")[
        "sample_id"
    ].transform("count")
    return out


def find_score_dir(exp_dir: Path) -> Path | None:
    for name in ("ddp_scores", "ddp_score"):
        p = exp_dir / name
        if p.is_dir():
            return p
    return None


def discover_selection_files(exp_dir: Path) -> list[tuple[int, Path]]:
    sel_dir = exp_dir / "selections"
    if not sel_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for p in sel_dir.glob("epoch-*.ids.txt"):
        m = re.match(r"epoch-(\d+)\.ids\.txt$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    return found


def discover_score_snapshots(score_dir: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for p in score_dir.glob("scores-after-epoch-*.tsv"):
        m = re.match(r"scores-after-epoch-(\d+)\.tsv$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    return found


def load_score_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"sample_id": str}, keep_default_na=False)
    for col in (
        "ctc_loss_nats",
        "target_tokens",
        "ctc_loss_nats_per_token",
        "selection_score",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)


def find_decode_metrics(outputs_dir: Path | None, run_name: str) -> dict:
    if outputs_dir is None or not outputs_dir.is_dir():
        return {}
    metrics_out: dict[str, float] = {}
    for split in ("dev", "test"):
        for method in ("greedy", "hlg", "beam10", "rescore"):
            candidates = [
                outputs_dir / f"{run_name}_{split}_{method}" / "metrics.json",
                outputs_dir / f"{run_name}_{split}_{method}_decoding" / "metrics.json",
                outputs_dir / run_name / f"{split}_{method}" / "metrics.json",
            ]
            # Fallback for single-run default folder names like dev_greedy
            if run_name in {"exp_baseline", "baseline"}:
                candidates.append(outputs_dir / f"{split}_{method}" / "metrics.json")
            for cpath in candidates:
                if cpath.is_file():
                    try:
                        m = json.loads(cpath.read_text(encoding="utf-8"))
                        if "wer_percent" in m:
                            metrics_out[f"{split}_{method}_wer"] = round(
                                float(m["wer_percent"]), 2
                            )
                        if "cer_percent" in m:
                            metrics_out[f"{split}_{method}_cer"] = round(
                                float(m["cer_percent"]), 2
                            )
                        break
                    except Exception:
                        pass
    return metrics_out


def analyze_single_run(
    exp_dir: Path,
    meta_df: pd.DataFrame,
    output_dir: Path,
    outputs_dir: Path | None,
    noisy_speaker_prefixes: list[str],
    snapshot_stride: int,
) -> dict:
    run_name = exp_dir.name
    run_out = output_dir / run_name
    run_out.mkdir(parents=True, exist_ok=True)

    hist_df = load_jsonl(exp_dir / "history.jsonl")
    summary_path = exp_dir / "summary.json"
    summary_json = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )

    if hist_df.empty:
        print(f"[WARNING] No history.jsonl found in {exp_dir}")
    else:
        hist_df = (
            hist_df.sort_values("epoch")
            .drop_duplicates(subset=["epoch"], keep="last")
            .reset_index(drop=True)
        )
        if "epoch_wall_seconds" in hist_df.columns:
            hist_df["cum_wall_minutes"] = hist_df["epoch_wall_seconds"].cumsum() / 60.0
        else:
            hist_df["cum_wall_minutes"] = np.nan

    ddp_method = str(
        summary_json.get("ddp_method")
        or (
            hist_df["ddp_method"].iloc[-1]
            if not hist_df.empty and "ddp_method" in hist_df.columns
            else "unknown"
        )
    )
    keep_ratio = summary_json.get("ddp_keep_ratio")
    if keep_ratio is None and not hist_df.empty and "ddp_keep_ratio" in hist_df.columns:
        keep_ratio = (
            hist_df["ddp_keep_ratio"].dropna().iloc[-1]
            if hist_df["ddp_keep_ratio"].notna().any()
            else 1.0
        )
    score_norm = str(
        summary_json.get("ddp_score_normalization")
        or (
            hist_df["ddp_score_normalization"].dropna().iloc[-1]
            if not hist_df.empty
            and "ddp_score_normalization" in hist_df.columns
            and hist_df["ddp_score_normalization"].notna().any()
            else "none"
        )
    )
    warmup_epochs = int(summary_json.get("ddp_score_warmup_epochs", 0))

    # --- 1) Selection dynamics from selections/epoch-*.ids.txt ---
    sel_files = discover_selection_files(exp_dir)
    meta_indexed = meta_df.set_index("sample_id")
    total_samples = len(meta_df)
    total_hours = float(meta_df["duration_s"].sum() / 3600.0)
    total_speakers = int(meta_df["speaker_id"].nunique())

    # Identify noisy speaker & slow rate masks in full train
    noisy_masks = {
        pref: set(
            meta_df.loc[
                meta_df["speaker_id"].str.startswith(pref, na=False), "sample_id"
            ]
        )
        for pref in noisy_speaker_prefixes
    }
    slow_ids = set(meta_df.loc[meta_df["chars_per_sec"] < 4.0, "sample_id"])

    sel_rows = []
    seen_all_epochs: set[str] = set()
    seen_pruned_epochs: set[str] = set()
    prev_ids: set[str] | None = None

    sample_sel_total: dict[str, int] = {sid: 0 for sid in meta_df["sample_id"]}
    sample_sel_pruned: dict[str, int] = {sid: 0 for sid in meta_df["sample_id"]}
    sample_last_seen: dict[str, int] = {sid: -1 for sid in meta_df["sample_id"]}

    pruned_epoch_count = 0
    last_epoch_num = (
        sel_files[-1][0]
        if sel_files
        else (int(hist_df["epoch"].max()) if not hist_df.empty else 0)
    )

    # Detect actual pruned epochs dynamically from selection JSON or count < total_samples
    for ep, ids_path in sel_files:
        ids = {
            line.strip()
            for line in ids_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        json_path = ids_path.with_name(f"epoch-{ep}.json")
        sel_meta = (
            json.loads(json_path.read_text(encoding="utf-8"))
            if json_path.is_file()
            else {}
        )
        sel_info = (
            sel_meta.get("selection_info", {}) if isinstance(sel_meta, dict) else {}
        )
        phase = str(sel_info.get("phase", ""))
        is_warmup = (phase == "full_data_score_warmup") or (
            ddp_method in {"easy", "hard", "easy2hard"} and ep < warmup_epochs
        )
        is_pruned = (not is_warmup) and (len(ids) < total_samples)

        valid_ids = ids & set(meta_indexed.index)
        sub = meta_indexed.loc[list(valid_ids)] if valid_ids else meta_indexed.iloc[0:0]
        sel_hours = float(sub["duration_s"].sum() / 3600.0)
        spk_hours = sub.groupby("speaker_id")["duration_s"].sum().to_numpy() / 3600.0

        jacc_prev = (
            len(valid_ids & prev_ids) / max(1, len(valid_ids | prev_ids))
            if prev_ids is not None
            else np.nan
        )

        seen_all_epochs |= valid_ids
        for sid in valid_ids:
            sample_sel_total[sid] += 1
            sample_last_seen[sid] = ep
        if is_pruned:
            pruned_epoch_count += 1
            seen_pruned_epochs |= valid_ids
            for sid in valid_ids:
                sample_sel_pruned[sid] += 1

        row = {
            "epoch": ep,
            "is_warmup": int(is_warmup),
            "is_pruned": int(is_pruned),
            "selected_samples": len(valid_ids),
            "selected_samples_pct": round(
                100.0 * len(valid_ids) / max(1, total_samples), 2
            ),
            "selected_hours": round(sel_hours, 3),
            "selected_hours_pct": round(100.0 * sel_hours / max(1e-9, total_hours), 2),
            "mean_duration_s": (
                round(float(sub["duration_s"].mean()), 3) if len(sub) else np.nan
            ),
            "mean_chars_per_sec": (
                round(float(sub["chars_per_sec"].mean()), 3) if len(sub) else np.nan
            ),
            "unique_speakers": int(sub["speaker_id"].nunique()),
            "speaker_gini": round(gini_coefficient(spk_hours), 4),
            "jaccard_vs_prev": (
                round(float(jacc_prev), 4) if np.isfinite(jacc_prev) else np.nan
            ),
            "cum_unique_seen_pct": round(
                100.0 * len(seen_all_epochs) / max(1, total_samples), 2
            ),
            "cum_unique_seen_pruned_pct": round(
                100.0 * len(seen_pruned_epochs) / max(1, total_samples), 2
            ),
            "slow_rate_kept_pct": round(
                100.0 * len(valid_ids & slow_ids) / max(1, len(slow_ids)), 2
            ),
        }
        for pref, spk_set in noisy_masks.items():
            if spk_set:
                row[f"spk_{pref}_kept_pct"] = round(
                    100.0 * len(valid_ids & spk_set) / len(spk_set), 2
                )
        if "random_fraction" in sel_info:
            row["easy2hard_random_frac"] = round(float(sel_info["random_fraction"]), 4)
        sel_rows.append(row)
        prev_ids = valid_ids

    sel_df = pd.DataFrame(sel_rows)
    if not sel_df.empty:
        sel_df.to_csv(run_out / "selection_dynamics.tsv", sep="\t", index=False)

    # --- 2) DDP score trajectory & rank stability from ddp_scores/ ---
    score_dir = find_score_dir(exp_dir)
    snapshots = discover_score_snapshots(score_dir) if score_dir is not None else []
    latest_score_path = (
        (score_dir / "scores_latest.tsv") if score_dir is not None else None
    )

    first_score_df = load_score_tsv(snapshots[0][1]) if snapshots else pd.DataFrame()
    final_score_df = (
        load_score_tsv(latest_score_path)
        if latest_score_path is not None and latest_score_path.is_file()
        else (load_score_tsv(snapshots[-1][1]) if snapshots else pd.DataFrame())
    )

    stability_df = pd.DataFrame()
    if len(snapshots) >= 2 and not final_score_df.empty:
        # Select first, every snapshot_stride, and last snapshot for fast stability matrix
        chosen = [snapshots[0]]
        for idx, item in enumerate(snapshots[1:-1], start=1):
            if idx % max(1, snapshot_stride) == 0:
                chosen.append(item)
        if snapshots[-1][0] != chosen[-1][0]:
            chosen.append(snapshots[-1])

        ref_series = final_score_df.set_index("sample_id")["selection_score"].dropna()
        k_hard = max(1, int(0.10 * len(ref_series)))
        k_easy = max(1, int(0.20 * len(ref_series)))
        ref_hard = set(ref_series.nlargest(k_hard).index)
        ref_easy = set(ref_series.nsmallest(k_easy).index)

        stab_rows = []
        for ep, spath in chosen:
            sdf = load_score_tsv(spath)
            s_ser = sdf.set_index("sample_id")["selection_score"].dropna()
            common = s_ser.index.intersection(ref_series.index)
            rho = (
                float(spearmanr(s_ser.loc[common], ref_series.loc[common])[0])
                if len(common) > 10
                else np.nan
            )
            cur_hard = set(s_ser.nlargest(min(k_hard, len(s_ser))).index)
            cur_easy = set(s_ser.nsmallest(min(k_easy, len(s_ser))).index)
            stab_rows.append(
                {
                    "epoch": ep,
                    "scored_samples": int(len(s_ser)),
                    "score_mean": round(float(s_ser.mean()), 4),
                    "score_median": round(float(s_ser.median()), 4),
                    "score_p90": round(float(s_ser.quantile(0.90)), 4),
                    "loss_per_tok_mean": (
                        round(float(sdf["ctc_loss_nats_per_token"].mean()), 4)
                        if "ctc_loss_nats_per_token" in sdf.columns
                        else np.nan
                    ),
                    "spearman_vs_final": round(rho, 4) if np.isfinite(rho) else np.nan,
                    "top10_hard_jaccard": round(
                        len(cur_hard & ref_hard) / max(1, len(cur_hard | ref_hard)), 4
                    ),
                    "top10_hard_recall": round(
                        len(cur_hard & ref_hard) / max(1, len(ref_hard)), 4
                    ),
                    "bottom20_easy_jaccard": round(
                        len(cur_easy & ref_easy) / max(1, len(cur_easy | ref_easy)), 4
                    ),
                    "bottom20_easy_recall": round(
                        len(cur_easy & ref_easy) / max(1, len(ref_easy)), 4
                    ),
                }
            )
        stability_df = pd.DataFrame(stab_rows)
        stability_df.to_csv(run_out / "score_rank_stability.tsv", sep="\t", index=False)

    # --- 3) Per-sample selection profile, bias correlations & staleness ---
    prof = meta_df.copy()
    prof["times_selected_total"] = prof["sample_id"].map(sample_sel_total)
    prof["times_selected_pruned"] = prof["sample_id"].map(sample_sel_pruned)
    prof["selection_rate_pruned"] = (
        prof["times_selected_pruned"] / max(1, pruned_epoch_count)
        if pruned_epoch_count > 0
        else np.nan
    )
    prof["last_seen_epoch"] = prof["sample_id"].map(sample_last_seen)
    prof["staleness_epochs"] = np.where(
        prof["last_seen_epoch"] >= 0,
        last_epoch_num - prof["last_seen_epoch"],
        np.nan,
    )

    if not first_score_df.empty:
        prof = prof.merge(
            first_score_df[
                ["sample_id", "selection_score", "ctc_loss_nats_per_token"]
            ].rename(
                columns={
                    "selection_score": "score_warmup_end",
                    "ctc_loss_nats_per_token": "loss_tok_warmup_end",
                }
            ),
            on="sample_id",
            how="left",
        )
    if not final_score_df.empty:
        prof = prof.merge(
            final_score_df[
                ["sample_id", "selection_score", "ctc_loss_nats_per_token"]
            ].rename(
                columns={
                    "selection_score": "score_final",
                    "ctc_loss_nats_per_token": "loss_tok_final",
                }
            ),
            on="sample_id",
            how="left",
        )
    if "score_warmup_end" in prof.columns and "score_final" in prof.columns:
        prof["score_drop"] = prof["score_warmup_end"] - prof["score_final"]

    prof.to_csv(run_out / "sample_profile.tsv", sep="\t", index=False)

    # Summary of selection bias & staleness
    bias_report: dict = {
        "run_name": run_name,
        "ddp_method": ddp_method,
        "keep_ratio": keep_ratio,
        "score_normalization": score_norm,
        "pruned_epochs": pruned_epoch_count,
    }
    if pruned_epoch_count > 0:
        sr = prof["selection_rate_pruned"]
        bias_report["selection_coverage"] = {
            "never_selected_in_pruned_count": int(
                (prof["times_selected_pruned"] == 0).sum()
            ),
            "never_selected_in_pruned_pct": round(
                100.0 * float((prof["times_selected_pruned"] == 0).mean()), 2
            ),
            "always_selected_in_pruned_count": int(
                (prof["times_selected_pruned"] == pruned_epoch_count).sum()
            ),
            "always_selected_in_pruned_pct": round(
                100.0
                * float((prof["times_selected_pruned"] == pruned_epoch_count).mean()),
                2,
            ),
            "mean_staleness_epochs_at_end": round(
                float(prof["staleness_epochs"].mean()), 2
            ),
            "median_staleness_epochs_at_end": round(
                float(prof["staleness_epochs"].median()), 2
            ),
            "pct_stale_gt_10_epochs": round(
                100.0 * float((prof["staleness_epochs"] > 10).mean()), 2
            ),
        }
        corrs = {}
        for col in (
            "duration_s",
            "ref_chars",
            "chars_per_sec",
            "speaker_utterances_in_train",
            "score_warmup_end",
            "score_final",
        ):
            if col not in prof.columns:
                continue
            sub = prof[["selection_rate_pruned", col]].dropna()
            if (
                len(sub) > 10
                and sub["selection_rate_pruned"].nunique() > 1
                and sub[col].nunique() > 1
            ):
                rho, pval = spearmanr(sub["selection_rate_pruned"], sub[col])
                corrs[col] = {
                    "spearman_rho": round(float(rho), 4),
                    "p_value": float(pval),
                }
        bias_report["selection_rate_spearman_correlations"] = corrs

        # Check noisy speakers & slow rate retention
        subgroup_rates = {
            "slow_rate_lt4_mean_sel_rate": round(
                float(
                    prof.loc[
                        prof["chars_per_sec"] < 4.0, "selection_rate_pruned"
                    ].mean()
                ),
                4,
            ),
            "normal_rate_6_10_mean_sel_rate": round(
                float(
                    prof.loc[
                        (prof["chars_per_sec"] >= 6.0)
                        & (prof["chars_per_sec"] <= 10.0),
                        "selection_rate_pruned",
                    ].mean()
                ),
                4,
            ),
        }
        for pref in noisy_speaker_prefixes:
            m = prof["speaker_id"].str.startswith(pref, na=False)
            if m.any():
                subgroup_rates[f"speaker_{pref}_mean_sel_rate"] = round(
                    float(prof.loc[m, "selection_rate_pruned"].mean()), 4
                )
        bias_report["subgroup_selection_rates"] = subgroup_rates

    (run_out / "bias_and_staleness.json").write_text(
        json.dumps(bias_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Per-run score histogram plot (warmup vs final)
    if "score_warmup_end" in prof.columns and "score_final" in prof.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
        hi = float(prof["score_warmup_end"].quantile(0.99))
        axes[0].hist(
            prof["score_warmup_end"].dropna().clip(upper=hi),
            bins=70,
            density=True,
            histtype="step",
            lw=1.6,
            label="After Warmup",
        )
        axes[0].hist(
            prof["score_final"].dropna().clip(upper=hi),
            bins=70,
            density=True,
            histtype="step",
            lw=1.6,
            label="Final (Latest)",
        )
        axes[0].set_xlabel(f"DDP Selection Score ({score_norm}, clipped p99)")
        axes[0].set_ylabel("Density")
        axes[0].set_title(f"{run_name}: Score Distribution Shift")
        axes[0].legend()

        if pruned_epoch_count > 0:
            axes[1].hist(
                prof["selection_rate_pruned"].dropna(),
                bins=30,
                color="#2b8cbe",
                edgecolor="white",
            )
            axes[1].set_xlabel("Fraction of Pruned Epochs Selected")
            axes[1].set_ylabel("Number of Utterances")
            axes[1].set_title(f"{run_name}: Per-Sample Selection Frequency")
        fig.tight_layout()
        fig.savefig(run_out / "fig_score_and_frequency.png")
        plt.close(fig)

    # --- 4) Build top-level summary row for this run ---
    best_vloss = float(summary_json.get("best_valid_loss_per_frame", np.nan))
    best_epoch = np.nan
    final_vloss = np.nan
    final_tloss = np.nan
    total_steps = np.nan
    epochs_done = len(hist_df)

    if not hist_df.empty and "valid_loss_per_frame" in hist_df.columns:
        best_idx = hist_df["valid_loss_per_frame"].idxmin()
        best_vloss = float(hist_df.loc[best_idx, "valid_loss_per_frame"])
        best_epoch = int(hist_df.loc[best_idx, "epoch"])
        final_vloss = float(hist_df["valid_loss_per_frame"].iloc[-1])
        final_tloss = float(hist_df["train_loss_per_frame"].iloc[-1])
        total_steps = int(hist_df["global_step"].iloc[-1])

    comp = summary_json.get("epoch_component_totals_seconds", {})
    wall_s = summary_json.get("cumulative_wall_time_seconds") or summary_json.get(
        "total_wall_time_this_invocation_seconds"
    )
    if wall_s is None and not hist_df.empty and "epoch_wall_seconds" in hist_df.columns:
        wall_s = float(hist_df["epoch_wall_seconds"].sum())
    train_s = comp.get("training_seconds") or (
        float(hist_df["training_seconds"].sum())
        if "training_seconds" in hist_df.columns
        else np.nan
    )
    sel_s = comp.get("selection_seconds") or (
        float(hist_df["selection_seconds"].sum())
        if "selection_seconds" in hist_df.columns
        else np.nan
    )
    upd_s = comp.get("score_update_seconds") or (
        float(hist_df["score_update_seconds"].sum())
        if "score_update_seconds" in hist_df.columns
        else np.nan
    )
    val_s = comp.get("validation_seconds") or (
        float(hist_df["validation_seconds"].sum())
        if "validation_seconds" in hist_df.columns
        else np.nan
    )

    pruned_sel = (
        sel_df[sel_df["is_pruned"] == 1] if not sel_df.empty else pd.DataFrame()
    )
    decode_m = find_decode_metrics(outputs_dir, run_name)

    run_summary = {
        "run_name": run_name,
        "ddp_method": ddp_method,
        "keep_ratio": keep_ratio,
        "score_norm": score_norm,
        "warmup_epochs": warmup_epochs,
        "epochs": epochs_done,
        "total_steps": total_steps,
        "best_valid_loss": round(best_vloss, 6) if np.isfinite(best_vloss) else np.nan,
        "best_epoch": best_epoch,
        "final_valid_loss": (
            round(final_vloss, 6) if np.isfinite(final_vloss) else np.nan
        ),
        "final_train_loss": (
            round(final_tloss, 6) if np.isfinite(final_tloss) else np.nan
        ),
        "wall_min": (
            round(float(wall_s) / 60.0, 2)
            if wall_s is not None and np.isfinite(wall_s)
            else np.nan
        ),
        "train_min": (
            round(float(train_s) / 60.0, 2) if np.isfinite(train_s) else np.nan
        ),
        "sel_min": round(float(sel_s) / 60.0, 2) if np.isfinite(sel_s) else np.nan,
        "score_upd_min": (
            round(float(upd_s) / 60.0, 2) if np.isfinite(upd_s) else np.nan
        ),
        "valid_min": round(float(val_s) / 60.0, 2) if np.isfinite(val_s) else np.nan,
        "mean_pruned_hours_pct": (
            round(float(pruned_sel["selected_hours_pct"].mean()), 2)
            if not pruned_sel.empty
            else np.nan
        ),
        "mean_pruned_jaccard": (
            round(float(pruned_sel["jaccard_vs_prev"].mean()), 4)
            if not pruned_sel.empty
            else np.nan
        ),
        "mean_pruned_spk_gini": (
            round(float(pruned_sel["speaker_gini"].mean()), 4)
            if not pruned_sel.empty
            else np.nan
        ),
        "never_selected_pct": bias_report.get("selection_coverage", {}).get(
            "never_selected_in_pruned_pct", np.nan
        ),
        "always_selected_pct": bias_report.get("selection_coverage", {}).get(
            "always_selected_in_pruned_pct", np.nan
        ),
        **decode_m,
    }

    return {
        "summary": run_summary,
        "history": hist_df,
        "selection_dynamics": sel_df,
        "profile": prof,
        "bias_report": bias_report,
        "stability": stability_df,
    }


def make_comparison_plots(
    results: dict[str, dict], summary_df: pd.DataFrame, output_dir: Path
) -> None:
    # 1) Convergence curves: Valid Loss vs Epoch, vs Global Step, vs Wall-Clock Time
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    for name, data in results.items():
        h = data["history"]
        if h.empty or "valid_loss_per_frame" not in h.columns:
            continue
        axes[0].plot(h["epoch"], h["valid_loss_per_frame"], lw=1.7, label=name)
        axes[1].plot(h["global_step"], h["valid_loss_per_frame"], lw=1.7, label=name)
        if "cum_wall_minutes" in h.columns and h["cum_wall_minutes"].notna().any():
            axes[2].plot(
                h["cum_wall_minutes"], h["valid_loss_per_frame"], lw=1.7, label=name
            )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation CTC Loss / Frame")
    axes[0].set_title("Validation Loss vs. Epoch")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_title("Validation Loss vs. Global Step")
    axes[1].legend(fontsize=8)

    axes[2].set_xlabel("Cumulative Wall Time (min)")
    axes[2].set_title("Validation Loss vs. Wall-Clock Time")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_convergence_comparison.png")
    plt.close(fig)

    # 2) Selection Dynamics Comparison (Hours share, Jaccard stability, Speaker Gini, Wall-Time Breakdown)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    for name, data in results.items():
        s = data["selection_dynamics"]
        if s.empty:
            continue
        axes[0, 0].plot(s["epoch"], s["selected_hours_pct"], lw=1.7, label=name)
        axes[0, 1].plot(s["epoch"], s["jaccard_vs_prev"], lw=1.7, label=name)
        axes[1, 0].plot(s["epoch"], s["speaker_gini"], lw=1.7, label=name)

    axes[0, 0].axhline(70.0, color="black", ls="--", lw=0.9, label="70% reference")
    axes[0, 0].set_title("Selected Audio Hours Share (%) per Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Hours Share (%)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].set_title("Epoch-to-Epoch Selection Stability (Jaccard)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Jaccard Overlap with Prev Epoch")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].set_title("Selected Subset Speaker Concentration (Gini)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Speaker Gini (Hours)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    # Stacked wall-time breakdown bar chart
    valid_time = summary_df.dropna(subset=["train_min"])
    if not valid_time.empty:
        x = np.arange(len(valid_time))
        tr = valid_time["train_min"].fillna(0).to_numpy()
        se = valid_time["sel_min"].fillna(0).to_numpy()
        up = valid_time["score_upd_min"].fillna(0).to_numpy()
        va = valid_time["valid_min"].fillna(0).to_numpy()
        axes[1, 1].bar(x, tr, label="Training")
        axes[1, 1].bar(x, va, bottom=tr, label="Validation")
        axes[1, 1].bar(x, se, bottom=tr + va, label="Selection + Loader")
        axes[1, 1].bar(x, up, bottom=tr + va + se, label="Score Update")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(
            valid_time["run_name"], rotation=20, ha="right", fontsize=8
        )
        axes[1, 1].set_ylabel("Minutes")
        axes[1, 1].set_title("Wall-Clock Time Breakdown")
        axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_ddp_selection_and_timing.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze and compare DDP-ASR experiment folders."
    )
    parser.add_argument(
        "--exp-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="One or more experiment directories (e.g. exp_baseline exp_ddp_easy_70 exp_ddp_hard_70).",
    )
    parser.add_argument(
        "--train-metadata",
        type=Path,
        required=True,
        help="Path to metadata_train.tsv (for duration, speaking rate, and speaker analysis).",
    )
    parser.add_argument(
        "--decode-outputs-dir",
        type=Path,
        default=None,
        help="Optional root outputs directory to auto-collect dev/test greedy & HLG WER/CER.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--noisy-speakers",
        nargs="*",
        default=["496e55", "8452bd"],
        help="Speaker ID prefixes to track retention rate across epochs.",
    )
    parser.add_argument(
        "--snapshot-stride",
        type=int,
        default=10,
        help="Epoch stride for sampling ddp_scores/scores-after-epoch-*.tsv stability.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_df = load_train_metadata(args.train_metadata)
    print(
        f"Loaded train metadata: {len(meta_df):,} utterances | {meta_df['duration_s'].sum()/3600.0:.2f} hours | {meta_df['speaker_id'].nunique()} speakers"
    )

    results: dict[str, dict] = {}
    summary_rows: list[dict] = []

    for exp_dir in args.exp_dirs:
        if not exp_dir.is_dir():
            print(f"[SKIP] Directory not found: {exp_dir}")
            continue
        res = analyze_single_run(
            exp_dir=exp_dir,
            meta_df=meta_df,
            output_dir=args.output_dir,
            outputs_dir=args.decode_outputs_dir,
            noisy_speaker_prefixes=args.noisy_speakers,
            snapshot_stride=args.snapshot_stride,
        )
        results[exp_dir.name] = res
        summary_rows.append(res["summary"])

    if not summary_rows:
        raise RuntimeError("No valid experiment directories were analyzed.")

    summary_df = pd.DataFrame(summary_rows)
    # Compute speedup relative to full-data baseline if present
    base_rows = summary_df[summary_df["ddp_method"].isin(["none", "full"])]
    if not base_rows.empty and base_rows["wall_min"].notna().any():
        base_wall = float(base_rows["wall_min"].iloc[0])
        summary_df["speedup_vs_base"] = (base_wall / summary_df["wall_min"]).round(3)

    summary_df.to_csv(args.output_dir / "ddp_runs_summary.tsv", sep="\t", index=False)
    make_comparison_plots(results, summary_df, args.output_dir)

    print("\n=== DDP-ASR RUNS SUMMARY ===")
    print(summary_df.to_string(index=False))

    for name, data in results.items():
        print(f"\n--- {name}: Bias & Staleness ---")
        print(json.dumps(data["bias_report"], ensure_ascii=False, indent=2))
        if not data["stability"].empty:
            print(f"\n--- {name}: DDP Score Rank Stability ---")
            print(data["stability"].to_string(index=False))


if __name__ == "__main__":
    main()
