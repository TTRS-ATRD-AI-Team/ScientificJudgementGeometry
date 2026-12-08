"""Batch samplers for contrastive scientific judgment training."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from math import ceil
from typing import Any

from torch.utils.data import Sampler


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class PositivePairBatchSampler(Sampler[list[int]]):
    """Yield batches seeded with cross-domain positive judgment pairs when available."""

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        *,
        seed: int = 13,
        max_candidates_per_anchor: int = 32,
        concern_weight: float = 1.0,
        criterion_weight: float = 1.0,
        tradeoff_weight: float = 1.5,
        similarity_threshold: float = 0.3,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 2:
            raise ValueError("PositivePairBatchSampler requires batch_size >= 2")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.max_candidates_per_anchor = max_candidates_per_anchor
        self.concern_weight = concern_weight
        self.criterion_weight = criterion_weight
        self.tradeoff_weight = tradeoff_weight
        self.similarity_threshold = similarity_threshold
        self.drop_last = drop_last
        self._epoch = 0
        self._domains, self._concerns, self._criteria, self._tradeoffs = self._extract_labels(dataset)
        self._buckets = self._build_buckets()
        self.positive_pairs = self._find_positive_pairs()
        self.fallback = len(self.positive_pairs) == 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        indices = list(range(len(self.dataset)))
        rng.shuffle(indices)

        if self.fallback:
            yield from self._yield_shuffled(indices)
            return

        pairs = self.positive_pairs[:]
        rng.shuffle(pairs)
        unused = set(indices)

        for anchor, positive in pairs:
            if anchor not in unused or positive not in unused:
                continue
            batch = [anchor, positive]
            unused.remove(anchor)
            unused.remove(positive)
            self._fill_batch_domain_diverse(batch, unused, rng)
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch

        leftovers = list(unused)
        rng.shuffle(leftovers)
        yield from self._yield_shuffled(leftovers)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return ceil(len(self.dataset) / self.batch_size)

    @property
    def diagnostics(self) -> dict[str, float]:
        """Summarize whether positive-aware sampling found usable pairs."""
        return {
            "sampler_num_positive_pairs": float(len(self.positive_pairs)),
            "sampler_fallback": float(self.fallback),
        }

    def _fill_batch_domain_diverse(
        self,
        batch: list[int],
        unused: set[int],
        rng: random.Random,
    ) -> None:
        while len(batch) < self.batch_size and unused:
            batch_domains = {self._domains[idx] for idx in batch}
            diverse = [idx for idx in unused if self._domains[idx] not in batch_domains]
            pool = diverse or list(unused)
            candidate = rng.choice(pool)
            batch.append(candidate)
            unused.remove(candidate)

    def _yield_shuffled(self, indices: Sequence[int]) -> Iterator[list[int]]:
        for start in range(0, len(indices), self.batch_size):
            batch = list(indices[start : start + self.batch_size])
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch

    def _build_buckets(self) -> dict[tuple[str, str], list[int]]:
        buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
        for idx, labels in enumerate(zip(self._concerns, self._criteria, self._tradeoffs, strict=True)):
            concerns, criteria, tradeoffs = labels
            for label in concerns:
                buckets[("concern", label)].append(idx)
            for label in criteria:
                buckets[("criterion", label)].append(idx)
            for label in tradeoffs:
                buckets[("tradeoff", label)].append(idx)
        return buckets

    def _find_positive_pairs(self) -> list[tuple[int, int]]:
        rng = random.Random(self.seed)
        pairs: set[tuple[int, int]] = set()
        for anchor in range(len(self.dataset)):
            candidates = self._candidate_indices(anchor)
            if len(candidates) > self.max_candidates_per_anchor:
                candidates = rng.sample(candidates, self.max_candidates_per_anchor)
            for candidate in candidates:
                if candidate == anchor or self._domains[candidate] == self._domains[anchor]:
                    continue
                if self._similarity(anchor, candidate) > self.similarity_threshold:
                    pairs.add(tuple(sorted((anchor, candidate))))
        return sorted(pairs)

    def _candidate_indices(self, anchor: int) -> list[int]:
        candidates: set[int] = set()
        for label in self._concerns[anchor]:
            candidates.update(self._buckets.get(("concern", label), []))
        for label in self._criteria[anchor]:
            candidates.update(self._buckets.get(("criterion", label), []))
        for label in self._tradeoffs[anchor]:
            candidates.update(self._buckets.get(("tradeoff", label), []))
        candidates.discard(anchor)
        return list(candidates)

    def _similarity(self, i: int, j: int) -> float:
        return (
            self.concern_weight * _jaccard(self._concerns[i], self._concerns[j])
            + self.criterion_weight * _jaccard(self._criteria[i], self._criteria[j])
            + self.tradeoff_weight * _jaccard(self._tradeoffs[i], self._tradeoffs[j])
        )

    @staticmethod
    def _extract_labels(dataset: Any) -> tuple[list[str], list[set[str]], list[set[str]], list[set[str]]]:
        domains: list[str] = []
        concerns: list[set[str]] = []
        criteria: list[set[str]] = []
        tradeoffs: list[set[str]] = []
        canonical_criteria = getattr(dataset, "_canonical_criteria", None)

        for idx, episode in enumerate(dataset.episodes):
            domains.append(episode.domain or "unknown")
            concerns.append(set(episode.concerns))
            if canonical_criteria is not None and getattr(dataset, "_taxonomy", None):
                criteria.append(set(canonical_criteria[idx]))
            else:
                criteria.append(set(episode.evaluation_criteria))
            tradeoffs.append(set(episode.tradeoffs))

        return domains, concerns, criteria, tradeoffs
