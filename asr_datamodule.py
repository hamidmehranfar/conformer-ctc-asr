from __future__ import annotations

import logging
from pathlib import Path

from lhotse import CutSet, Fbank, FbankConfig
from lhotse.dataset import DynamicBucketingSampler, K2SpeechRecognitionDataset, SpecAugment
from lhotse.dataset.input_strategies import OnTheFlyFeatures
from torch.utils.data import DataLoader


class CommonVoiceAsrDataModule:
    """Lhotse DataModule following icefall's ASR recipe conventions.

    Batches are duration-constrained CutSets. DataLoader uses batch_size=None,
    because Lhotse's sampler already emits a batch (CutSet) at each iteration.
    """

    def __init__(
        self,
        max_duration: float = 60.0,
        num_buckets: int = 20,
        num_workers: int = 2,
        sampling_rate: int = 16000,
        num_mel_bins: int = 80,
        enable_spec_aug: bool = False,
        seed: int = 42,
        world_size: int = 1,
        rank: int = 0,
    ) -> None:
        if max_duration <= 0:
            raise ValueError("max_duration must be positive")
        if num_buckets < 1:
            raise ValueError("num_buckets must be positive")
        self.max_duration = max_duration
        self.num_buckets = num_buckets
        self.num_workers = num_workers
        # Lhotse Fbank receives the sampling rate from each Cut when it
        # extracts features. The preparation stage resamples Recording
        # metadata lazily so every Cut has this target sampling rate.
        self.sampling_rate = sampling_rate
        self.num_mel_bins = num_mel_bins
        self.enable_spec_aug = enable_spec_aug
        self.seed = seed
        self.world_size = world_size
        self.rank = rank

    def _make_loader(self, cuts: CutSet, is_train: bool) -> DataLoader:
        input_transforms = [SpecAugment()] if (is_train and self.enable_spec_aug) else None
        dataset = K2SpeechRecognitionDataset(
            input_strategy=OnTheFlyFeatures(
                Fbank(FbankConfig(num_mel_bins=self.num_mel_bins))
            ),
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
            "Creating %s Lhotse DataLoader (max_duration=%s, buckets=%s, workers=%s)",
            "train" if is_train else "evaluation",
            self.max_duration,
            self.num_buckets,
            self.num_workers,
        )
        return DataLoader(
            dataset,
            sampler=sampler,
            batch_size=None,
            num_workers=self.num_workers,
            persistent_workers=False,
        )

    def train_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=True)

    def valid_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=False)

    def test_dataloaders(self, cuts: CutSet) -> DataLoader:
        return self._make_loader(cuts, is_train=False)
