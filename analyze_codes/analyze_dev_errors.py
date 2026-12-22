#!/usr/bin/env python3
"""Part 2: Dev Error Dissection (S/D/I, Persian orthography/spacing, duration/rate/BPE rarity)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jiwer import cer, process_words, wer
from sentencepiece import SentencePieceProcessor

# Persian homophone equivalence mapping to separate orthographic vs acoustic errors
HOMOPHONE_MAP = str.maketrans(
    {
        "ص": "س",
        "ث": "س",
        "ذ": "ز",
        "ض": "ز",
        "ظ": "ز",
        "ط": "ت",
        "ق": "غ",
        "ح": "ه",
        "ع": "ا",
        "آ": "ا",
    }
)


def strip_spaces(text: str) -> str:
    return "".join(str(text).replace("\u200c", " ").split())


def homophone_skeleton(text: str) -> str:
    return str(text).translate(HOMOPHONE_MAP)


def compute_corpus_metrics(df: pd.DataFrame, ref_col: str, hyp_col: str) -> dict:
    refs = df[ref_col].astype(str).tolist()
    hyps = df[hyp_col].astype(str).tolist()
    valid = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    if not valid:
        return {
            "n": 0,
            "wer": np.nan,
            "cer": np.nan,
            "sub_pct": np.nan,
            "del_pct": np.nan,
            "ins_pct": np.nan,
        }
    r_list, h_list = zip(*valid)
    pw = process_words(list(r_list), list(h_list))
    ref_words = pw.hits + pw.substitutions + pw.deletions
    return {
        "n": len(valid),
        "ref_words": int(ref_words),
        "wer": 100.0
        * (pw.substitutions + pw.deletions + pw.insertions)
        / max(1, ref_words),
        "cer": 100.0 * cer(list(r_list), list(h_list)),
        "sub_pct": 100.0 * pw.substitutions / max(1, ref_words),
        "del_pct": 100.0 * pw.deletions / max(1, ref_words),
        "ins_pct": 100.0 * pw.insertions / max(1, ref_words),
        "substitutions": int(pw.substitutions),
        "deletions": int(pw.deletions),
        "insertions": int(pw.insertions),
        "hits": int(pw.hits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dissect dev predictions to guide ASR Data Selection."
    )
    parser.add_argument(
        "--predictions-tsv",
        type=Path,
        required=True,
        help="e.g. outputs/dev_greedy/predictions.tsv",
    )
    parser.add_argument(
        "--dev-metadata",
        type=Path,
        required=True,
        help="e.g. manifests/metadata_dev.tsv",
    )
    parser.add_argument(
        "--train-metadata",
        type=Path,
        required=True,
        help="e.g. manifests/metadata_validated.tsv",
    )
    parser.add_argument(
        "--bpe-model", type=Path, required=True, help="e.g. lang_bpe_1024/bpe.model"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(
        args.predictions_tsv, sep="\t", dtype=str, keep_default_na=False
    )
    dev_meta = pd.read_csv(
        args.dev_metadata, sep="\t", dtype=str, keep_default_na=False
    )
    train_meta = pd.read_csv(
        args.train_metadata, sep="\t", dtype=str, keep_default_na=False
    )

    # Auto-detect column names across decode.py / audio_level_metrics.py
    ref_col = (
        "reference_norm"
        if "reference_norm" in preds.columns
        else (
            "reference_normalized"
            if "reference_normalized" in preds.columns
            else "reference"
        )
    )
    hyp_col = (
        "prediction_norm"
        if "prediction_norm" in preds.columns
        else (
            "prediction_normalized"
            if "prediction_normalized" in preds.columns
            else "prediction"
        )
    )
    id_col = "cut_id" if "cut_id" in dev_meta.columns else "sample_id"
    train_text_col = (
        "text_normalized" if "text_normalized" in train_meta.columns else "text_raw"
    )

    dev_meta["duration_s"] = pd.to_numeric(dev_meta["duration_s"], errors="coerce")
    df = preds.merge(
        dev_meta[[id_col, "duration_s", "client_id"]],
        left_on="sample_id",
        right_on=id_col,
        how="left",
    )
    df["ref_chars"] = df[ref_col].str.len()
    df["chars_per_sec"] = df["ref_chars"] / df["duration_s"].replace(0, np.nan)

    # 1) Overall S/D/I + Persian-specific error decomposition
    overall = compute_corpus_metrics(df, ref_col, hyp_col)

    # Count spacing-only errors and homophone-only errors at utterance & word-pair level
    n_exact = int((df[ref_col] == df[hyp_col]).sum())
    n_spacing_only = int(
        (
            (df[ref_col] != df[hyp_col])
            & (df[ref_col].map(strip_spaces) == df[hyp_col].map(strip_spaces))
        ).sum()
    )
    n_homophone_only = int(
        (
            (df[ref_col] != df[hyp_col])
            & (df[ref_col].map(strip_spaces) != df[hyp_col].map(strip_spaces))
            & (
                df[ref_col].map(homophone_skeleton)
                == df[hyp_col].map(homophone_skeleton)
            )
        ).sum()
    )

    # Word-level alignment to classify substitutions and collect top confused word pairs
    sub_pairs: Counter[tuple[str, str]] = Counter()
    del_words: Counter[str] = Counter()
    ins_words: Counter[str] = Counter()
    homophone_subs = 0
    total_aligned_subs = 0

    for ref, hyp in zip(df[ref_col], df[hyp_col]):
        if not ref.strip():
            continue
        pw = process_words(ref, hyp)
        r_words = pw.references[0]
        h_words = pw.hypotheses[0]
        for chunk in pw.alignments[0]:
            if chunk.type == "substitute":
                for rw, hw in zip(
                    r_words[chunk.ref_start_idx : chunk.ref_end_idx],
                    h_words[chunk.hyp_start_idx : chunk.hyp_end_idx],
                ):
                    total_aligned_subs += 1
                    sub_pairs[(rw, hw)] += 1
                    if homophone_skeleton(rw) == homophone_skeleton(hw):
                        homophone_subs += 1
            elif chunk.type == "delete":
                for rw in r_words[chunk.ref_start_idx : chunk.ref_end_idx]:
                    del_words[rw] += 1
            elif chunk.type == "insert":
                for hw in h_words[chunk.hyp_start_idx : chunk.hyp_end_idx]:
                    ins_words[hw] += 1

    # CER & WER after collapsing homophones (measures purely acoustic vs orthographic error)
    df["ref_homophone"] = df[ref_col].map(homophone_skeleton)
    df["hyp_homophone"] = df[hyp_col].map(homophone_skeleton)
    homophone_collapsed = compute_corpus_metrics(df, "ref_homophone", "hyp_homophone")

    # 2) Train word & BPE piece frequencies
    sp = SentencePieceProcessor()
    sp.load(str(args.bpe_model))

    train_word_freq: Counter[str] = Counter()
    train_bpe_freq: Counter[int] = Counter()
    for text in train_meta[train_text_col].astype(str):
        train_word_freq.update(text.split())
        train_bpe_freq.update(sp.encode(text, out_type=int))

    min_bpe_freqs = []
    oov_ratios = []
    for text in df[ref_col].astype(str):
        pieces = sp.encode(text, out_type=int)
        min_bpe_freqs.append(min((train_bpe_freq.get(p, 0) for p in pieces), default=0))
        words = text.split()
        oov = sum(1 for w in words if train_word_freq.get(w, 0) == 0)
        oov_ratios.append(oov / max(1, len(words)))

    df["min_bpe_freq_in_train"] = min_bpe_freqs
    df["oov_word_ratio"] = oov_ratios

    # 3) Stratified WER/CER tables
    stratifications = {
        "duration_bin": pd.cut(
            df["duration_s"],
            bins=[0, 2, 4, 6, 8, 100],
            labels=["<2s", "2-4s", "4-6s", "6-8s", ">8s"],
        ),
        "rate_bin": pd.cut(
            df["chars_per_sec"],
            bins=[0, 6, 9, 12, 16, 1000],
            labels=["<6", "6-9", "9-12", "12-16", ">16"],
        ),
        "bpe_rarity_bin": pd.cut(
            df["min_bpe_freq_in_train"],
            bins=[-1, 50, 200, 1000, 5000, 10**9],
            labels=["<=50", "51-200", "201-1k", "1k-5k", ">5k"],
        ),
        "oov_bin": pd.cut(
            df["oov_word_ratio"],
            bins=[-0.01, 0.0, 0.25, 0.5, 1.01],
            labels=["0% OOV", "1-25% OOV", "25-50% OOV", ">50% OOV"],
        ),
    }

    strat_tables = {}
    for name, bins in stratifications.items():
        df[name] = bins
        rows = []
        for label, grp in df.groupby(name, observed=False):
            m = compute_corpus_metrics(grp, ref_col, hyp_col)
            rows.append({"bin": str(label), **m})
        tdf = pd.DataFrame(rows)
        strat_tables[name] = tdf
        tdf.to_csv(
            args.output_dir / f"dev_stratified_{name}.tsv", sep="\t", index=False
        )

    # Save top confused pairs / deletions / insertions
    pd.DataFrame(
        [
            {
                "ref_word": r,
                "hyp_word": h,
                "count": c,
                "homophone_match": homophone_skeleton(r) == homophone_skeleton(h),
            }
            for (r, h), c in sub_pairs.most_common(50)
        ]
    ).to_csv(args.output_dir / "dev_top_substitutions.tsv", sep="\t", index=False)
    pd.DataFrame(del_words.most_common(40), columns=["deleted_word", "count"]).to_csv(
        args.output_dir / "dev_top_deletions.tsv", sep="\t", index=False
    )
    pd.DataFrame(ins_words.most_common(40), columns=["inserted_word", "count"]).to_csv(
        args.output_dir / "dev_top_insertions.tsv", sep="\t", index=False
    )

    summary = {
        "overall_dev": overall,
        "homophone_collapsed_dev": homophone_collapsed,
        "utterance_breakdown": {
            "total": int(len(df)),
            "exact_match": n_exact,
            "spacing_only_error": n_spacing_only,
            "homophone_only_error": n_homophone_only,
        },
        "substitution_orthography": {
            "total_aligned_substitutions": total_aligned_subs,
            "homophone_substitutions": homophone_subs,
            "homophone_share_percent": round(
                100.0 * homophone_subs / max(1, total_aligned_subs), 2
            ),
        },
    }
    (args.output_dir / "dev_error_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Plot 2x2 stratified WER & CER
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    titles = [
        ("duration_bin", "Dev Error by Audio Duration"),
        ("rate_bin", "Dev Error by Speaking Rate (chars/sec)"),
        ("bpe_rarity_bin", "Dev Error by Rarest BPE Piece Freq in Train"),
        ("oov_bin", "Dev Error by Unseen Word (OOV) Ratio"),
    ]
    for ax, (col, title) in zip(axes.flat, titles):
        tdf = strat_tables[col]
        x = np.arange(len(tdf))
        ax.bar(x - 0.18, tdf["wer"], width=0.35, label="WER (%)", color="#2b8cbe")
        ax.bar(x + 0.18, tdf["cer"], width=0.35, label="CER (%)", color="#f03b20")
        ax.set_xticks(x)
        ax.set_xticklabels(tdf["bin"], rotation=15)
        ax.set_ylabel("Error (%)")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_dev_stratified_errors.png")
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for name, tdf in strat_tables.items():
        print(f"\n--- {name} ---")
        print(
            tdf[["bin", "n", "wer", "cer", "sub_pct", "del_pct", "ins_pct"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
