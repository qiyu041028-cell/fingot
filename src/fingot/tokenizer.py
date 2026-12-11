from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class Tokenized:
    code1: np.ndarray
    code2: np.ndarray
    residual: np.ndarray
    normalized_state: np.ndarray


class ResidualBehaviorTokenizer:
    """Train-only two-level residual vector quantizer for market behavior states."""

    def __init__(self, codebook_1: int = 32, codebook_2: int = 16, seed: int = 42, batch_size: int = 4096):
        self.codebook_1 = int(codebook_1)
        self.codebook_2 = int(codebook_2)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.level1: MiniBatchKMeans | None = None
        self.level2: MiniBatchKMeans | None = None
        self.residual_scale: np.ndarray | None = None

    def _normalize(self, state: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.scale is not None
        # Keep sklearn KMeans inputs in float64 across fit and transform.
        return ((state - self.mean) / self.scale).astype(np.float64)

    def fit(self, state_features: np.ndarray) -> "ResidualBehaviorTokenizer":
        flat = state_features.reshape(-1, state_features.shape[-1]).astype(np.float64)
        self.mean = flat.mean(axis=0)
        self.scale = np.maximum(flat.std(axis=0), 1e-6)
        normalized = self._normalize(flat)
        self.level1 = MiniBatchKMeans(
            n_clusters=self.codebook_1,
            random_state=self.seed,
            batch_size=self.batch_size,
            n_init=5,
            max_iter=150,
            reassignment_ratio=0.01,
        )
        code1 = self.level1.fit_predict(normalized)
        residual = normalized - self.level1.cluster_centers_[code1]
        self.residual_scale = np.maximum(residual.std(axis=0), 1e-6)
        residual_normalized = residual / self.residual_scale
        self.level2 = MiniBatchKMeans(
            n_clusters=self.codebook_2,
            random_state=self.seed + 1,
            batch_size=self.batch_size,
            n_init=5,
            max_iter=150,
            reassignment_ratio=0.01,
        )
        self.level2.fit(residual_normalized)
        return self

    def transform(self, state_features: np.ndarray) -> Tokenized:
        assert self.level1 is not None and self.level2 is not None
        assert self.residual_scale is not None
        normalized = self._normalize(state_features)
        flat = normalized.reshape(-1, normalized.shape[-1]).astype(np.float64)
        code1 = self.level1.predict(flat)
        residual = flat - self.level1.cluster_centers_[code1]
        residual_normalized = (residual / self.residual_scale).astype(np.float64)
        code2 = self.level2.predict(residual_normalized)
        residual2 = residual_normalized - self.level2.cluster_centers_[code2]
        shape = normalized.shape[:-1]
        return Tokenized(
            code1=code1.reshape(shape).astype(np.int64),
            code2=code2.reshape(shape).astype(np.int64),
            residual=residual2.reshape(*shape, -1).astype(np.float32),
            normalized_state=normalized,
        )

    def diagnostics(self, tokenized: Tokenized) -> dict[str, Any]:
        counts = np.bincount(tokenized.code1.reshape(-1), minlength=self.codebook_1)
        probabilities = counts / max(counts.sum(), 1)
        used = int((counts > 0).sum())
        entropy = float(-(probabilities[probabilities > 0] * np.log(probabilities[probabilities > 0])).sum())
        return {
            "level1_used": used,
            "level1_perplexity": float(np.exp(entropy)),
            "level2_used": int(len(np.unique(tokenized.code2))),
            "residual_rms_scaled": float(np.sqrt(np.mean(tokenized.residual ** 2))),
        }

    def to_dict(self) -> dict[str, Any]:
        assert self.mean is not None and self.scale is not None
        assert self.level1 is not None and self.level2 is not None
        assert self.residual_scale is not None
        return {
            "kind": "two_level_residual_behavior_tokenizer",
            "codebook_1": self.codebook_1,
            "codebook_2": self.codebook_2,
            "seed": self.seed,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "level1_centers": self.level1.cluster_centers_.tolist(),
            "level2_centers": self.level2.cluster_centers_.tolist(),
            "residual_scale": self.residual_scale.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResidualBehaviorTokenizer":
        tokenizer = cls(payload["codebook_1"], payload["codebook_2"], payload["seed"])
        tokenizer.mean = np.asarray(payload["mean"], dtype=np.float64)
        tokenizer.scale = np.asarray(payload["scale"], dtype=np.float64)
        tokenizer.residual_scale = np.asarray(payload["residual_scale"], dtype=np.float64)
        tokenizer.level1 = MiniBatchKMeans(n_clusters=tokenizer.codebook_1, random_state=tokenizer.seed)
        tokenizer.level1.cluster_centers_ = np.asarray(payload["level1_centers"], dtype=np.float64)
        tokenizer.level1._n_threads = 1  # type: ignore[attr-defined]
        tokenizer.level2 = MiniBatchKMeans(n_clusters=tokenizer.codebook_2, random_state=tokenizer.seed + 1)
        tokenizer.level2.cluster_centers_ = np.asarray(payload["level2_centers"], dtype=np.float64)
        tokenizer.level2._n_threads = 1  # type: ignore[attr-defined]
        return tokenizer

