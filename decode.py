#!/usr/bin/env python3
from __future__ import annotations

import os

os.environ.setdefault("LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE", "0.2")

import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Optional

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

            same_entry = next_beam.get(prefix)
            if same_entry is None:
                same_entry = [p_total + p_blank, NEG_INF]
                next_beam[prefix] = same_entry
            else:
                same_entry[0] = _log_add(same_entry[0], p_total + p_blank)

            end_tok = prefix[-1] if prefix else None

            for tok, p_tok in non_blank_candidates:
                if tok == end_tok:
                    if p_nb != NEG_INF:
                        same_entry[1] = _log_add(same_entry[1], p_nb + p_tok)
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
    from icefall.utils import encode_supervisions

    segments, _ = encode_supervisions(
        supervisions, subsampling_factor=subsampling_factor
    )
    lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
    for segment in segments:
        batch_idx = int(segment[0].item())
        lengths[batch_idx] = int(segment[2].item())
    return lengths


# ---------------------------------------------------------------------------
# k2 / icefall HLG & Language Model helpers (for lang_bpe_500 + lm/)
# ---------------------------------------------------------------------------


def _find_first_existing(dirs: list[Path], names: tuple[str, ...]) -> Optional[Path]:
    for d in dirs:
        if not d.is_dir():
            continue
        for name in names:
            p = d / name
            if p.is_file():
                return p
    return None


def _load_k2_fsa(path: Path, acceptor: bool = False):
    """Load a k2.Fsa from .pt, .fst.txt (OpenFST text), or binary .fst (via fstprint)."""
    import k2

    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=False)
        return k2.Fsa.from_dict(obj)

    if path.name.endswith(".fst.txt") or path.suffix == ".txt":
        text = path.read_text(encoding="utf-8")
        return k2.Fsa.from_openfst(text, acceptor=acceptor)

    if path.suffix == ".fst":
        raw = path.read_bytes()
        # Try reading as OpenFST text first; if binary, use fstprint if available.
        try:
            text = raw.decode("utf-8")
            return k2.Fsa.from_openfst(text, acceptor=acceptor)
        except UnicodeDecodeError:
            fstprint = shutil.which("fstprint")
            if fstprint is None:
                raise RuntimeError(
                    f"{path} is a binary OpenFST file and 'fstprint' is not installed. "
                    "Provide .pt or .fst.txt (or install openfst)."
                )
            text = subprocess.check_output([fstprint, str(path)], text=True)
            return k2.Fsa.from_openfst(text, acceptor=acceptor)

    raise ValueError(f"Unsupported FST/FSA file format: {path}")


def _load_grammar_fsa(
    g_path: Path,
    words_txt: Path,
    as_acceptor: bool = False,
):
    """Load G from .pt, .fst.txt, .fst, or convert .arpa via kaldilm if installed."""
    import k2

    if g_path.suffix == ".arpa" or g_path.name.endswith(".arpa.gz"):
        try:
            import kaldilm
        except ImportError as exc:
            raise ImportError(
                f"Found ARPA LM ({g_path}), which requires 'kaldilm' to convert to FST. "
                "Install it with: pip install kaldilm"
            ) from exc
        fst_text = kaldilm.arpa2fst(
            input_arpa=str(g_path),
            disambig_symbol="#0",
            read_symbol_table=str(words_txt),
        )
        fsa = k2.Fsa.from_openfst(fst_text, acceptor=False)
    else:
        fsa = _load_k2_fsa(g_path, acceptor=as_acceptor)

    if as_acceptor and hasattr(fsa, "aux_labels"):
        del fsa.aux_labels
    return fsa


def load_or_compile_hlg(
    lang_dir: Path,
    lm_dir: Optional[Path],
    hlg_path: Optional[Path],
    g_path: Optional[Path],
    hlg_cache: Optional[Path],
    vocab_size: int,
    device: torch.device,
):
    """Load precompiled HLG or compile HLG on-the-fly from lang_bpe_500 (L + G)."""
    import k2

    search_dirs = [d for d in (lang_dir, lm_dir, lang_dir / "lm") if d is not None]
    words_txt = _find_first_existing(search_dirs, ("words.txt",))
    if words_txt is None:
        raise FileNotFoundError(f"words.txt not found under {search_dirs}")

    # 1) Direct precompiled HLG (explicit --hlg-path, cache, or auto-detected)
    resolved_hlg = hlg_path
    if resolved_hlg is None and hlg_cache is not None and hlg_cache.is_file():
        resolved_hlg = hlg_cache
    if resolved_hlg is None:
        resolved_hlg = _find_first_existing(
            search_dirs, ("HLG.pt", "HLG.fst.txt", "HLG.fst")
        )

    if resolved_hlg is not None:
        print(f"[LM] Loading precompiled HLG from: {resolved_hlg}")
        hlg = _load_k2_fsa(resolved_hlg, acceptor=False)
        hlg = hlg.to(device)
        if not hasattr(hlg, "lm_scores"):
            hlg.lm_scores = hlg.scores.clone()
        return hlg, words_txt, str(resolved_hlg)

    # 2) Compile HLG from L_disambig (or L) + G
    tokens_txt = _find_first_existing(search_dirs, ("tokens.txt",))
    if tokens_txt is None:
        raise FileNotFoundError(f"tokens.txt not found under {search_dirs}")

    l_path = _find_first_existing(
        search_dirs,
        (
            "L_disambig.pt",
            "L_disambig.fst.txt",
            "L_disambig.fst",
            "L.pt",
            "L.fst.txt",
            "L.fst",
        ),
    )
    if l_path is None:
        raise FileNotFoundError(
            f"Neither HLG.pt nor L_disambig/L FST found under {[str(d) for d in search_dirs]}"
        )

    resolved_g = g_path
    if resolved_g is None:
        lm_search = [d for d in (lm_dir, lang_dir / "lm", lang_dir) if d is not None]
        resolved_g = _find_first_existing(
            lm_search,
            (
                "G_3_gram.pt",
                "G_3_gram.fst.txt",
                "G_3_gram.fst",
                "G.pt",
                "G.fst.txt",
                "G.fst",
                "G_4_gram.pt",
                "G_4_gram.fst.txt",
                "3-gram.arpa",
                "lm.arpa",
            ),
        )
        if resolved_g is None:
            for d in lm_search:
                if d.is_dir():
                    arps = sorted(d.glob("*.arpa*"))
                    if arps:
                        resolved_g = arps[0]
                        break
    if resolved_g is None:
        raise FileNotFoundError(
            f"Could not find a language model G (*.pt, *.fst.txt, *.fst, *.arpa) under "
            f"{[str(d) for d in search_dirs]}. Pass --g-path or --hlg-path explicitly."
        )

    print(f"[LM] Compiling HLG on-the-fly from L={l_path} and G={resolved_g} ...")
    token_table = k2.SymbolTable.from_file(tokens_txt)
    word_table = k2.SymbolTable.from_file(words_txt)

    first_token_disambig_id = (
        int(token_table["#0"]) if "#0" in token_table else vocab_size
    )
    first_word_disambig_id = (
        int(word_table["#0"]) if "#0" in word_table else max(word_table.ids) + 1
    )
    max_token_id = min(first_token_disambig_id - 1, vocab_size - 1)

    L = _load_k2_fsa(l_path, acceptor=False)
    G = _load_grammar_fsa(resolved_g, words_txt, as_acceptor=False)

    L = k2.arc_sort(L)
    G = k2.arc_sort(G)
    LG = k2.compose(L, G)
    LG = k2.connect(LG)
    LG = k2.determinize(LG)
    LG = k2.connect(LG)

    LG.labels[LG.labels >= first_token_disambig_id] = 0
    if hasattr(LG, "aux_labels"):
        if isinstance(LG.aux_labels, k2.RaggedTensor):
            LG.aux_labels.values[LG.aux_labels.values >= first_word_disambig_id] = 0
            LG.aux_labels = LG.aux_labels.remove_values_eq(0)
        else:
            LG.aux_labels[LG.aux_labels >= first_word_disambig_id] = 0

    LG = k2.remove_epsilon(LG)
    LG = k2.connect(LG)
    LG = k2.arc_sort(LG)

    H = k2.ctc_topo(max_token_id)
    hlg = k2.compose(H, LG, inner_labels="tokens")
    hlg = k2.connect(hlg)
    hlg = k2.arc_sort(hlg)
    hlg.lm_scores = hlg.scores.clone()

    if hlg_cache is not None:
        hlg_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(hlg.as_dict(), hlg_cache)
        print(f"[LM] Cached compiled HLG to: {hlg_cache}")

    hlg = hlg.to(device)
    return hlg, words_txt, f"compiled({l_path.name} + {resolved_g.name})"


def load_rescore_lm(
    lang_dir: Path,
    lm_dir: Optional[Path],
    rescore_g_path: Optional[Path],
    words_txt: Path,
    device: torch.device,
):
    """Load 4-gram (or higher-order) LM acceptor for whole_lattice_rescoring."""
    import k2

    resolved = rescore_g_path
    if resolved is None:
        lm_search = [d for d in (lm_dir, lang_dir / "lm", lang_dir) if d is not None]
        resolved = _find_first_existing(
            lm_search,
            (
                "G_4_gram.pt",
                "G_4_gram.fst.txt",
                "G_4_gram.fst",
                "4-gram.arpa",
                "G_3_gram.pt",
                "G_3_gram.fst.txt",
            ),
        )
    if resolved is None:
        raise FileNotFoundError(
            "whole_lattice_rescoring requires a rescoring LM (e.g. G_4_gram.pt / G_4_gram.fst.txt). "
            "Pass --rescore-g-path explicitly."
        )
    print(f"[LM] Loading rescoring LM from: {resolved}")
    G = _load_grammar_fsa(resolved, words_txt, as_acceptor=True)
    G.lm_scores = G.scores.clone()
    G = k2.add_epsilon_self_loops(G)
    G = k2.arc_sort(G)
    G = G.to(device)
    return G, str(resolved)


def score_text(text: str, normalize: bool) -> str:
    if normalize:
        return normalize_persian_for_metric(text)
    return " ".join(str(text).split())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Greedy, prefix beam search, and k2 HLG/LM CTC decoding for Persian icefall/Lhotse."
    )
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--lang-dir", type=Path, default=Path("data/lang_bpe_500"))
    parser.add_argument(
        "--lm-dir",
        type=Path,
        default=None,
        help="Optional LM directory (defaults to searching --lang-dir and --lang-dir/lm).",
    )
    parser.add_argument("--exp-dir", type=Path, default=Path("conformer_ctc/exp"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Defaults to exp-dir/best-valid-loss.pt",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Manifest split name to decode (e.g. dev, test, dev_raw, test_raw).",
    )
    parser.add_argument(
        "--decode-method",
        choices=("greedy", "beam_search", "hlg_decoding", "whole_lattice_rescoring"),
        default="greedy",
        help="CTC decoding algorithm (use hlg_decoding or whole_lattice_rescoring for LM decoding).",
    )
    parser.add_argument(
        "--normalize-metric-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply normalize_persian_for_metric before scoring WER/CER (use --no-normalize-metric-text for pre-cleaned CV-13 labels).",
    )
    # Acoustic prefix beam search options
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
        help="Top-k non-blank tokens expanded per frame in beam_search (0 disables pruning).",
    )
    # k2 HLG / LM decoding options
    parser.add_argument(
        "--hlg-path",
        type=Path,
        default=None,
        help="Optional explicit path to HLG.pt / HLG.fst.txt.",
    )
    parser.add_argument(
        "--g-path",
        type=Path,
        default=None,
        help="Optional explicit path to G_3_gram / G FST or .arpa if compiling HLG on-the-fly.",
    )
    parser.add_argument(
        "--rescore-g-path",
        type=Path,
        default=None,
        help="Optional explicit path to 4-gram LM for whole_lattice_rescoring.",
    )
    parser.add_argument(
        "--hlg-cache",
        type=Path,
        default=None,
        help="Optional path to save/load compiled HLG.pt (e.g. /kaggle/working/work/HLG_bpe500.pt).",
    )
    parser.add_argument(
        "--lm-scale",
        type=float,
        default=1.0,
        help="Language model scale applied to HLG (or rescoring LM).",
    )
    parser.add_argument("--search-beam", type=float, default=20.0)
    parser.add_argument("--output-beam", type=float, default=8.0)
    parser.add_argument("--min-active-states", type=int, default=30)
    parser.add_argument("--max-active-states", type=int, default=10000)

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
    vocab_size = int(config["vocab_size"])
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
    if sp.get_piece_size() != vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({sp.get_piece_size()}) != checkpoint vocab_size ({vocab_size})."
        )

    use_k2_lm = args.decode_method in ("hlg_decoding", "whole_lattice_rescoring")
    hlg = None
    rescore_g = None
    word_table = None
    hlg_source = None
    rescore_source = None

    if use_k2_lm:
        import k2
        from icefall.decode import (
            get_lattice,
            one_best_decoding,
            rescore_with_whole_lattice,
        )
        from icefall.utils import encode_supervisions, get_texts

        hlg, words_txt, hlg_source = load_or_compile_hlg(
            lang_dir=args.lang_dir,
            lm_dir=args.lm_dir,
            hlg_path=args.hlg_path,
            g_path=args.g_path,
            hlg_cache=args.hlg_cache,
            vocab_size=vocab_size,
            device=device,
        )
        word_table = k2.SymbolTable.from_file(words_txt)

        if args.decode_method == "hlg_decoding":
            # In BPE-CTC HLG, H and L have 0 weights so HLG.scores == LM scores.
            hlg.scores = hlg.scores * float(args.lm_scale)
        else:
            rescore_g, rescore_source = load_rescore_lm(
                lang_dir=args.lang_dir,
                lm_dir=args.lm_dir,
                rescore_g_path=args.rescore_g_path,
                words_txt=words_txt,
                device=device,
            )

    feature_suffix = "_fbank" if args.feature_mode == "precomputed" else ""
    cuts_path = args.manifest_dir / f"cuts_{args.split}{feature_suffix}.jsonl.gz"
    if not cuts_path.is_file():
        alt_path = args.manifest_dir / f"cuts_{args.split}{feature_suffix}.jsonl"
        if alt_path.is_file():
            cuts_path = alt_path
        else:
            raise FileNotFoundError(
                f"Cut manifest not found: {cuts_path}. "
                "For --feature-mode precomputed, prepare cuts_*_fbank.jsonl.gz first."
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
        persistent_workers=False,
    )
    loader = datamodule.test_dataloaders(cuts)

    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["inputs"].to(device)
            supervisions = batch["supervisions"]
            output, _, _ = model(features, supervisions)

            references = list(supervisions["text"])
            cuts_in_batch = supervisions.get("cut", [])
            cut_ids = (
                [cut.id for cut in cuts_in_batch]
                if cuts_in_batch
                else [""] * len(references)
            )

            if use_k2_lm:
                nnet_output = torch.log_softmax(output.float(), dim=-1)
                supervision_segments, sorted_texts = encode_supervisions(
                    supervisions, subsampling_factor=subsampling
                )
                lattice = get_lattice(
                    nnet_output=nnet_output,
                    decoding_graph=hlg,
                    supervision_segments=supervision_segments,
                    search_beam=args.search_beam,
                    output_beam=args.output_beam,
                    min_active_states=args.min_active_states,
                    max_active_states=args.max_active_states,
                    subsampling_factor=subsampling,
                )
                if args.decode_method == "hlg_decoding":
                    best_path = one_best_decoding(
                        lattice=lattice, use_double_scores=True
                    )
                else:
                    rescored = rescore_with_whole_lattice(
                        lattice=lattice,
                        G_with_epsilon_loops=rescore_g,
                        lm_scale_list=[float(args.lm_scale)],
                    )
                    best_path = (
                        next(iter(rescored.values()))
                        if isinstance(rescored, dict)
                        else rescored
                    )

                hyps_ids = get_texts(best_path)
                seq_indices = supervision_segments[:, 0].tolist()

                for row_idx, (seq_idx, reference) in enumerate(
                    zip(seq_indices, sorted_texts)
                ):
                    words = [word_table[int(w)] for w in hyps_ids[row_idx]]
                    prediction = " ".join(w for w in words if w != "<unk>").strip()
                    rows.append(
                        {
                            "sample_id": (
                                cut_ids[seq_idx] if seq_idx < len(cut_ids) else ""
                            ),
                            "reference": reference,
                            "prediction": prediction,
                            "reference_norm": score_text(
                                reference, args.normalize_metric_text
                            ),
                            "prediction_norm": score_text(
                                prediction, args.normalize_metric_text
                            ),
                        }
                    )
            else:
                lengths = output_lengths_from_supervisions(
                    supervisions, output.size(0), subsampling, device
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

                    rows.append(
                        {
                            "sample_id": cut_ids[i] if i < len(cut_ids) else "",
                            "reference": reference,
                            "prediction": prediction,
                            "reference_norm": score_text(
                                reference, args.normalize_metric_text
                            ),
                            "prediction_norm": score_text(
                                prediction, args.normalize_metric_text
                            ),
                        }
                    )

    if not rows:
        raise RuntimeError(f"No utterances decoded from {cuts_path}")

    result = pd.DataFrame(rows)
    refs = result["reference_norm"].tolist()
    hyps = result["prediction_norm"].tolist()
    metrics: dict = {
        "split": args.split,
        "samples": len(result),
        "wer_percent": 100.0 * wer(refs, hyps),
        "cer_percent": 100.0 * cer(refs, hyps),
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(args.lang_dir / "bpe.model"),
        "decode": args.decode_method,
        "metric_text_normalized": bool(args.normalize_metric_text),
    }
    if args.decode_method == "beam_search":
        metrics["beam_size"] = args.beam_size
        metrics["beam_top_k"] = args.beam_top_k
    elif use_k2_lm:
        metrics["hlg_source"] = hlg_source
        metrics["lm_scale"] = args.lm_scale
        metrics["search_beam"] = args.search_beam
        metrics["output_beam"] = args.output_beam
        if rescore_source is not None:
            metrics["rescore_lm_source"] = rescore_source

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
