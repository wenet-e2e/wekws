"""Pure-NumPy white-box representation audit and KWS trajectory matching core.

Designed to pair with frozen frame-level features from `wenet-e2e/wekws`
models (`input` CMVN/Fbank/MFCC or `backbone` hidden states):
  1. Orthogonal speaker subspace projection (I - U_s U_s^T) to measure and
     strip speaker timbre.
  2. Order-preserving arc-length resampling (`ordered_arc_fingerprint`).
  3. Speaker-vs-keyword variance audit and ROC-AUC drift diagnostics.
  4. Background-only statistical calibration and Temporal IoU NMS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

EPSILON = 1e-12


def l2_normalize(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return L2-normalized values along the given axis."""
    array = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.maximum(norm, EPSILON)


def _linear_resample(values: np.ndarray, output_length: int) -> np.ndarray:
    """Resample an array along axis 0 to `output_length` via linear interp."""
    frames = len(values)
    if frames == output_length:
        return values.copy()
    positions = np.linspace(0.0, frames - 1.0, output_length)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, frames - 1)
    weight = (positions - lower).reshape((-1,) + (1,) * (values.ndim - 1))
    return values[lower] * (1.0 - weight) + values[upper] * weight


def arc_length_resample(frames: np.ndarray, output_length: int) -> np.ndarray:
    """Resample a [T, D] trajectory at equal increments of chord length.

    Invariant to monotonic speaking-rate warps while deterministic and O(T).
    """
    array = np.asarray(frames, dtype=np.float64)
    if array.ndim != 2 or len(array) < 2:
        raise ValueError("frames must have shape [time >= 2, dimension]")
    if output_length < 2:
        raise ValueError("output_length must be at least 2")
    steps = np.linalg.norm(np.diff(array, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    total = float(cumulative[-1])
    if total <= EPSILON:
        return _linear_resample(array, output_length)
    targets = np.linspace(0.0, total, output_length)
    frame_idx = np.arange(len(array), dtype=np.float64)
    positions = np.interp(targets, cumulative, frame_idx)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, len(array) - 1)
    weight = (positions - lower).reshape(-1, 1)
    return array[lower] * (1.0 - weight) + array[upper] * weight


@dataclass(frozen=True)
class SpeakerSubspaceProjector:
    """Remove low-rank speaker subspace estimated from centroids (I - U_s U_s^T)."""

    mean: np.ndarray
    basis: np.ndarray
    explained_variance_ratio: np.ndarray
    n_speakers: int

    @classmethod
    def fit(
        cls,
        sequences: Sequence[np.ndarray],
        speaker_ids: Sequence[str],
        rank: int | None = None,
        variance_threshold: float = 0.95,
        keyword_ids: Sequence[str] | None = None,
    ) -> "SpeakerSubspaceProjector":
        if len(sequences) != len(speaker_ids) or not sequences:
            raise ValueError(
                "sequences and speaker_ids must be non-empty and equal length"
            )
        if keyword_ids is not None and len(keyword_ids) != len(sequences):
            raise ValueError(
                "keyword_ids must match sequences length when provided"
            )

        if keyword_ids is not None:
            kw_arr = np.asarray(keyword_ids)
            kw_means: dict[str, np.ndarray] = {}
            for kw in np.unique(kw_arr):
                kw_frames = np.concatenate(
                    [
                        np.asarray(seq, dtype=np.float64)
                        for seq, k in zip(sequences, kw_arr)
                        if k == kw
                    ],
                    axis=0,
                )
                kw_means[str(kw)] = kw_frames.mean(axis=0)
            target_seqs = [
                np.asarray(seq, dtype=np.float64) - kw_means[str(k)]
                for seq, k in zip(sequences, kw_arr)
            ]
        else:
            target_seqs = [
                np.asarray(seq, dtype=np.float64) for seq in sequences
            ]

        speakers = np.asarray(speaker_ids)
        speaker_means = []
        for spk in np.unique(speakers):
            frames = np.concatenate(
                [seq for seq, s in zip(target_seqs, speakers) if s == spk],
                axis=0,
            )
            speaker_means.append(frames.mean(axis=0))
        matrix = np.stack(speaker_means)
        if matrix.shape[0] < 2:
            raise ValueError(
                "speaker subspace estimation needs at least two speakers"
            )
        mean = matrix.mean(axis=0)
        centered = matrix - mean
        cov = centered.T @ centered / float(len(centered) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        total = float(eigvals.sum())
        if total <= EPSILON:
            selected, ratios = 0, np.zeros(0, dtype=np.float64)
        else:
            ratios = eigvals / total
            if rank is None:
                selected = int(
                    np.searchsorted(np.cumsum(ratios), variance_threshold) + 1
                )
            else:
                selected = int(rank)
            selected = max(0, min(selected, len(eigvals), len(centered) - 1))
        return cls(
            mean=mean,
            basis=np.ascontiguousarray(eigvecs[:, :selected]),
            explained_variance_ratio=ratios[:selected],
            n_speakers=len(speaker_means),
        )

    def transform(self, frames: np.ndarray) -> np.ndarray:
        array = np.asarray(frames, dtype=np.float64)
        if not self.basis.size:
            return array.copy()
        centered = array - self.mean
        projected = centered - (centered @ self.basis) @ self.basis.T
        return projected + self.mean


def ordered_arc_fingerprint(
    frames: np.ndarray,
    output_length: int = 8,
    resample: str = "arc",
) -> np.ndarray:
    """Build order-preserving acoustic fingerprint (frames, delta, speed)."""
    traj = np.asarray(frames, dtype=np.float64)
    if traj.ndim != 2 or len(traj) < 2:
        raise ValueError("frames must have shape [time >= 2, dimension]")
    raw_delta = np.diff(traj, axis=0)
    speed_curve = np.linalg.norm(raw_delta, axis=1)

    if resample == "arc":
        ordered = l2_normalize(
            arc_length_resample(traj, output_length).reshape(-1)
        )
        sampled = arc_length_resample(traj, output_length + 1)
        delta = l2_normalize(np.diff(sampled, axis=0).reshape(-1))
    elif resample == "linear":
        ordered = l2_normalize(
            _linear_resample(traj, output_length).reshape(-1)
        )
        delta = l2_normalize(
            _linear_resample(raw_delta, output_length).reshape(-1)
        )
    else:
        raise ValueError("resample must be 'arc' or 'linear'")

    speed_vec = _linear_resample(
        speed_curve.reshape(-1, 1), output_length
    ).reshape(-1)
    speed = l2_normalize(speed_vec)
    w = np.sqrt(np.asarray([0.60, 0.25, 0.15], dtype=np.float64))
    return l2_normalize(
        np.concatenate((w[0] * ordered, w[1] * delta, w[2] * speed))
    )


def compute_roc_auc(
    pos_scores: Sequence[float] | np.ndarray,
    neg_scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact Mann-Whitney ROC-AUC with tie handling in pure NumPy."""
    pos = np.asarray(
        list(pos_scores) if not isinstance(pos_scores, np.ndarray) else pos_scores,
        dtype=np.float64,
    ).ravel()
    neg = np.asarray(
        list(neg_scores) if not isinstance(neg_scores, np.ndarray) else neg_scores,
        dtype=np.float64,
    ).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("pos_scores and neg_scores must both be non-empty")

    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    n = all_scores.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    n_pos = float(pos.size)
    n_neg = float(neg.size)
    rank_sum_pos = float(ranks[: pos.size].sum())
    return float((rank_sum_pos - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg))


def compute_speaker_variance_stats(
    sequences: Sequence[np.ndarray],
    speaker_ids: Sequence[str],
    keyword_ids: Sequence[str],
    projector: SpeakerSubspaceProjector | None = None,
) -> dict[str, float]:
    """Audit speaker-vs-keyword centroid variance and speaker PCA energy."""
    if (
        not sequences
        or len(sequences) != len(speaker_ids)
        or len(sequences) != len(keyword_ids)
    ):
        raise ValueError(
            "sequences, speaker_ids, and keyword_ids must be non-empty and equal"
        )

    processed = [
        projector.transform(np.asarray(seq, dtype=np.float64))
        if projector is not None
        else np.asarray(seq, dtype=np.float64)
        for seq in sequences
    ]
    utt_means = np.stack([seq.mean(axis=0) for seq in processed])

    spk_arr = np.asarray(speaker_ids)
    kw_arr = np.asarray(keyword_ids)
    spk_centroids = np.stack(
        [utt_means[spk_arr == s].mean(axis=0) for s in np.unique(spk_arr)]
    )
    kw_centroids = np.stack(
        [utt_means[kw_arr == k].mean(axis=0) for k in np.unique(kw_arr)]
    )

    var_total = float(np.var(utt_means, axis=0).sum())
    var_spk = (
        float(np.var(spk_centroids, axis=0).sum())
        if len(spk_centroids) > 1
        else 0.0
    )
    var_kw = (
        float(np.var(kw_centroids, axis=0).sum())
        if len(kw_centroids) > 1
        else 0.0
    )

    stats: dict[str, float] = {
        "n_utterances": float(len(processed)),
        "n_speakers": float(len(spk_centroids)),
        "n_keywords": float(len(kw_centroids)),
        "total_variance": var_total,
        "speaker_variance": var_spk,
        "keyword_variance": var_kw,
        "speaker_to_keyword_ratio": float(var_spk / max(var_kw, EPSILON)),
    }
    if len(spk_centroids) >= 2:
        pca_fit = SpeakerSubspaceProjector.fit(
            processed, speaker_ids, rank=None, variance_threshold=0.95
        )
        ratios = pca_fit.explained_variance_ratio
        stats["effective_rank_95"] = float(len(ratios))
        stats["pca_top1_var"] = float(ratios[:1].sum())
        stats["pca_top5_var"] = float(ratios[:5].sum())
        stats["pca_top10_var"] = float(ratios[:10].sum())
    else:
        stats["effective_rank_95"] = 0.0
        stats["pca_top1_var"] = 0.0
        stats["pca_top5_var"] = 0.0
        stats["pca_top10_var"] = 0.0
    return stats


def trim_active_frames(
    frames: np.ndarray,
    energy_ratio: float = 0.25,
    min_frames: int = 4,
) -> np.ndarray:
    """Slice a `[T, D]` trajectory to frames where norm >= `energy_ratio * peak`."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim != 2 or len(arr) <= min_frames:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=1)
    peak = float(norms.max())
    if peak <= EPSILON:
        return arr.copy()
    active = np.flatnonzero(norms >= peak * energy_ratio)
    if active.size == 0 or (int(active[-1]) - int(active[0]) + 1) < min_frames:
        return arr.copy()
    return arr[int(active[0]) : int(active[-1]) + 1].copy()


def calibrate_background_threshold(
    bg_scores: Sequence[float] | np.ndarray,
    sigma_margin: float = 0.5,
    min_margin: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Compute background-only threshold ``peak + max(sigma*std, min_margin)``."""
    arr = np.asarray(
        list(bg_scores) if not isinstance(bg_scores, np.ndarray) else bg_scores,
        dtype=np.float64,
    ).ravel()
    if arr.size == 0:
        raise ValueError("bg_scores must be non-empty")
    if sigma_margin < 0.0 or min_margin < 0.0:
        raise ValueError("sigma_margin and min_margin must be non-negative")

    mean = float(arr.mean())
    std = float(arr.std())
    p99 = float(np.percentile(arr, 99))
    peak = float(arr.max())
    margin = max(float(sigma_margin) * std, float(min_margin))
    threshold = float(peak + margin)
    return threshold, {
        "count": float(arr.size),
        "mean": mean,
        "std": std,
        "p99": p99,
        "peak": peak,
        "sigma_margin": float(sigma_margin),
        "margin": margin,
        "threshold": threshold,
    }


def temporal_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Intersection-over-union for two half-open frame intervals [start, end)."""
    overlap = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return float(overlap / union) if union > 0 else 0.0


@dataclass(frozen=True)
class KWSMatch:
    """Single detected keyword span returned by `TrainingFreeKWSMatcher.scan_stream`."""

    keyword: str
    score: float
    start_frame: int
    end_frame: int
    start_sec: float = 0.0
    end_sec: float = 0.0


class TrainingFreeKWSMatcher:
    """Few-shot template bank with multi-scale sliding matching & Temporal IoU NMS."""

    def __init__(
        self,
        output_length: int = 8,
        projector: SpeakerSubspaceProjector | None = None,
        resample: str = "arc",
    ) -> None:
        self.output_length = output_length
        self.projector = projector
        self.resample = resample
        self._templates: dict[str, np.ndarray] = {}

    def _prepare(self, frames: np.ndarray) -> np.ndarray:
        arr = np.asarray(frames, dtype=np.float64)
        return self.projector.transform(arr) if self.projector is not None else arr

    def enroll(self, keyword: str, trajectories: Iterable[np.ndarray]) -> None:
        """Enroll a keyword from one or more `[T, D]` trajectories."""
        vecs = [
            ordered_arc_fingerprint(
                self._prepare(seq), self.output_length, self.resample
            )
            for seq in trajectories
        ]
        if not vecs:
            raise ValueError("enroll requires at least one trajectory")
        self._templates[keyword] = l2_normalize(np.mean(np.stack(vecs), axis=0))

    def match_utterance(self, frames: np.ndarray) -> list[tuple[str, float]]:
        """Score an utterance trajectory against all enrolled templates."""
        if not self._templates:
            return []
        vec = ordered_arc_fingerprint(
            self._prepare(frames), self.output_length, self.resample
        )
        scores = [
            (kw, float(np.dot(vec, tmpl))) for kw, tmpl in self._templates.items()
        ]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def collect_stream_scores(
        self,
        stream_frames: np.ndarray,
        window_length: int = 20,
        scales: Sequence[float] = (0.55, 0.70, 0.85, 1.0, 1.20),
        hop: int = 1,
    ) -> np.ndarray:
        """Collect per-hop max similarity scores over a background stream."""
        if not self._templates:
            return np.zeros(0, dtype=np.float64)
        stream = self._prepare(stream_frames)
        total = len(stream)
        win_sizes = sorted(
            {max(4, int(round(window_length * scale))) for scale in scales}
        )
        valid_wins = [win for win in win_sizes if win <= total]
        if not valid_wins:
            return np.zeros(0, dtype=np.float64)

        step = max(1, hop)
        min_win = valid_wins[0]
        hop_scores: list[float] = []
        for start in range(0, total - min_win + 1, step):
            best_at_hop = -1.0
            for win in valid_wins:
                end = start + win
                if end > total:
                    break
                vec = ordered_arc_fingerprint(
                    stream[start:end], self.output_length, self.resample
                )
                for tmpl in self._templates.values():
                    s = float(np.dot(vec, tmpl))
                    if s > best_at_hop:
                        best_at_hop = s
            hop_scores.append(best_at_hop)
        return np.asarray(hop_scores, dtype=np.float64)

    def scan_stream(
        self,
        stream_frames: np.ndarray,
        window_length: int = 20,
        scales: Sequence[float] = (0.55, 0.70, 0.85, 1.0, 1.20),
        hop: int = 2,
        threshold: float = 0.55,
        iou_threshold: float = 0.4,
        frame_hop_sec: float = 0.01,
    ) -> list[KWSMatch]:
        """Slide multi-scale windows over `[T, D]` stream and deduplicate via NMS."""
        if not self._templates:
            return []
        stream = self._prepare(stream_frames)
        total = len(stream)
        candidates: list[KWSMatch] = []
        for scale in scales:
            win = max(4, int(round(window_length * scale)))
            if win > total:
                continue
            for start in range(0, total - win + 1, max(1, hop)):
                end = start + win
                vec = ordered_arc_fingerprint(
                    stream[start:end], self.output_length, self.resample
                )
                best_kw, best_score = "", -1.0
                for kw, tmpl in self._templates.items():
                    s = float(np.dot(vec, tmpl))
                    if s > best_score:
                        best_kw, best_score = kw, s
                if best_score >= threshold:
                    candidates.append(
                        KWSMatch(
                            keyword=best_kw,
                            score=best_score,
                            start_frame=start,
                            end_frame=end,
                            start_sec=round(start * frame_hop_sec, 4),
                            end_sec=round(end * frame_hop_sec, 4),
                        )
                    )

        candidates.sort(key=lambda m: m.score, reverse=True)
        kept: list[KWSMatch] = []
        for cand in candidates:
            if all(
                temporal_iou(
                    cand.start_frame, cand.end_frame, prev.start_frame, prev.end_frame
                )
                < iou_threshold
                for prev in kept
            ):
                kept.append(cand)
        kept.sort(key=lambda m: m.start_frame)
        return kept
