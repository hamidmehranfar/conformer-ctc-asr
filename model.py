from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch


def _find_icefall_conformer_file() -> Path:
    candidates: list[Path] = []
    env_root = os.environ.get("ICEFALL_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    for root in candidates:
        candidate = root / "egs" / "librispeech" / "ASR" / "conformer_ctc" / "conformer.py"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate the official icefall LibriSpeech Conformer implementation. "
        "Place this recipe at <icefall>/egs/commonvoice/ASR/conformer_ctc or set ICEFALL_ROOT."
    )


def load_icefall_conformer_class():
    source = _find_icefall_conformer_file()
    source_dir = source.parent
    if str(source_dir) not in sys.path:
        # The upstream conformer.py imports transformer.py from the same recipe.
        sys.path.insert(0, str(source_dir))
    spec = importlib.util.spec_from_file_location("icefall_librispeech_conformer", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import icefall Conformer from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Conformer


class PersianConformerCTC(torch.nn.Module):
    """Thin configuration wrapper around icefall's official Conformer encoder.

    This deliberately uses the same model implementation as icefall's
    LibriSpeech conformer_ctc recipe instead of torchaudio.models.Conformer.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        num_encoder_layers: int = 8,
        dropout: float = 0.1,
        cnn_module_kernel: int = 31,
        subsampling_factor: int = 4,
        feature_dim: int = 80,
    ) -> None:
        super().__init__()
        conformer_cls = load_icefall_conformer_class()
        self.encoder = conformer_cls(
            num_features=feature_dim,
            num_classes=vocab_size,
            subsampling_factor=subsampling_factor,
            d_model=encoder_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=0,  # pure CTC: no attention decoder
            dropout=dropout,
            cnn_module_kernel=cnn_module_kernel,
            normalize_before=True,
            vgg_frontend=False,
            use_feat_batchnorm=True,  # matches the upstream icefall Conformer-CTC recipe
        )
        self.config = {
            "vocab_size": vocab_size,
            "encoder_dim": encoder_dim,
            "num_heads": num_heads,
            "ffn_dim": ffn_dim,
            "num_encoder_layers": num_encoder_layers,
            "dropout": dropout,
            "cnn_module_kernel": cnn_module_kernel,
            "subsampling_factor": subsampling_factor,
            "feature_dim": feature_dim,
            "blank_id": 0,
        }

    def forward(self, features: torch.Tensor, supervisions: dict):
        return self.encoder(features, supervisions)
