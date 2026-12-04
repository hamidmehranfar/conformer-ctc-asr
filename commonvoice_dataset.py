"""Lhotse manifest helpers replacing the former custom PyTorch Dataset.

The recipe consumes Lhotse CutSet manifests. This module is kept under the old
filename to ease migration of existing scripts that imported
normalize_persian_for_metric or stable_sample_id.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


from persian_text import normalize_persian_for_metric, normalize_persian_for_training


def stable_sample_id(path_value: str, client_id: str = "") -> str:
    raw = f"{client_id}|{path_value}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def load_cuts(path: str | Path, lazy: bool = True) -> CutSet:
    """Load a Lhotse CutSet manifest from JSONL/JSONL.GZ."""
    from lhotse import CutSet, load_manifest_lazy

    path = Path(path)
    return load_manifest_lazy(path) if lazy else CutSet.from_file(path)


__all__ = [
    "load_cuts",
    "normalize_persian_for_metric",
    "normalize_persian_for_training",
    "stable_sample_id",
]
