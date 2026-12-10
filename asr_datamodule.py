from __future__ import annotations

import logging
from typing import Literal

from lhotse import CutSet, Fbank, FbankConfig
from lhotse.dataset import (
    DynamicBucketingSampler,
    K2SpeechRecognitionDataset,
    SpecAugment,
)
from lhotse.dataset.input_strategies import OnTheFlyFeatures, PrecomputedFeatures
from torch.utils.data import DataLoader

FeatureMode = Literal["precomputed", "on_the_fly"]


class CommonVoiceAsrDataModule:
    """Lhotse data module for the Persian icefall Conformer-CTC recipe.

    ``precomputed`` is the recommended mode: Fbank features are extracted once
    by ``compute_fbank.py`` and read from Lhotse feature storage during training.
    ``on_the_fly`` is retained for small debugging runs and backward compatibility.

    Lhotse's DynamicBucketingSampler emits a CutSet per iteration, hence
    DataLoader uses ``batch_size=None``.
    """

    def __init__(
        self,
        max_duration: float = 200.0,
        num_buckets: int = 30,
        num_workers: int = 4,
        sampling_rate: int = 16000,
        num_mel_bins: int = 80,
        enable_spec_aug: bool = False,
        seed: int = 42,
        world_size: int = 1,
        rank: int = 0,
        feature_mode: FeatureMode = "precomputed",
        persistent_workers: bool = True,
    ) -> None:
        if max_duration <= 0:
            raise ValueError("max_duration must be positive")
        if num_buckets < 1:
            raise ValueError("num_buckets must be positive")
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if sampling_rate <= 0 or num_mel_bins <= 0:
            raise ValueError("sampling_rate and num_mel_bins must be positive")
        if feature_mode not in ("precomputed", "on_the_fly"):
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")

        self.max_duration = float(max_duration)
        self.num_buckets = int(num_buckets)
        self.num_workers = int(num_workers)
        self.sampling_rate = int(sampling_rate)
        self.num_mel_bins = int(num_mel_bins)
        self.enable_spec_aug = bool(enable_spec_aug)
        self.seed = int(seed)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.feature_mode = feature_mode
        self.persistent_workers = bool(persistent_workers and num_workers > 0)

    def _make_loader(self, cuts: CutSet, is_train: bool) -> DataLoader:
        input_transforms = (
            [SpecAugment()] if (is_train and self.enable_spec_aug) else None
        )

        if self.feature_mode == "precomputed":
            input_strategy = PrecomputedFeatures()
        else:
            input_strategy = OnTheFlyFeatures(
                Fbank(FbankConfig(num_mel_bins=self.num_mel_bins))
            )

        dataset = K2SpeechRecognitionDataset(
            input_strategy=input_strategy,
            input_transforms=input_transforms,
            return_cuts=True,
        )

        sampler = DynamicBucketingSampler(
            cuts,
            max_duration=self.max_duration,
            shuffle=is_train,
            num_buckets=self.num_buckets,
            drop_last=False,
            world_size=self.world_size,
            rank=self.rank,
            seed=self.seed,
        )

        logging.info(
            "Creating %s Lhotse DataLoader: feature_mode=%s, max_duration=%s, "
            "buckets=%s, workers=%s, persistent_workers=%s",
            "train" if is_train else "evaluation",
            self.feature_mode,
            self.max_duration,
            self.num_buckets,
            self.num_workers,
            self.persistent_workers,
        )

        return DataLoader(
            dataset,
            sampler=sampler,
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )

    def train_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=True)

    def valid_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=False)

    def test_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=False)
