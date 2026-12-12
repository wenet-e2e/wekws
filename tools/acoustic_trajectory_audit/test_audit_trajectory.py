import sys
from pathlib import Path

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from audit_trajectory import main as audit_main
from matcher import (
    SpeakerSubspaceProjector,
    TrainingFreeKWSMatcher,
    arc_length_resample,
    calibrate_background_threshold,
    compute_roc_auc,
    compute_speaker_variance_stats,
    ordered_arc_fingerprint,
    temporal_iou,
    trim_active_frames,
)
from wekws_extractor import (
    WeKWSFeatureExtractor,
    _resolve_backbone_feature_dim,
    _run_backbone_hidden,
    load_manifest,
    load_speechcommands_split,
)


def test_arc_length_resample_speed_invariance() -> None:
    t = np.linspace(0.0, 1.0, 40)
    curve = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)
    warped_t = t ** 1.8
    warped = np.stack(
        [np.sin(2 * np.pi * warped_t), np.cos(2 * np.pi * warped_t)], axis=1
    )

    a = arc_length_resample(curve, 12)
    b = arc_length_resample(warped, 12)
    assert np.allclose(a, b, atol=0.06)


def test_speaker_projector_removes_speaker_shift() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(20, 12))
    spk_a = np.ones((1, 12)) * 3.0
    spk_b = np.ones((1, 12)) * -3.0
    proj = SpeakerSubspaceProjector.fit(
        [base + spk_a, base + spk_b], ["A", "B"], rank=1
    )

    out_a = proj.transform(base + spk_a)
    out_b = proj.transform(base + spk_b)
    assert np.allclose(out_a, out_b, atol=1e-6)


def test_ordered_arc_fingerprint_unit_norm_and_order_sensitivity() -> None:
    t = np.linspace(0.0, 1.0, 8)
    seg_a = np.stack([np.ones(6) * (v + 1.0) for v in t], axis=0)
    seg_b = np.stack([np.sin(np.arange(6) + v * 3.0) for v in t], axis=0)
    ab = np.concatenate([seg_a, seg_b], axis=0)
    ba = np.concatenate([seg_b, seg_a], axis=0)

    fp_ab = ordered_arc_fingerprint(ab, output_length=8)
    fp_ba = ordered_arc_fingerprint(ba, output_length=8)
    assert np.isclose(np.linalg.norm(fp_ab), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(fp_ba), 1.0, atol=1e-6)
    assert float(np.dot(fp_ab, fp_ba)) < 0.85


def test_speaker_variance_stats_drops_after_projection() -> None:
    rng = np.random.default_rng(13)
    dim = 12
    kws = {f"kw_{i}": rng.normal(0.0, 0.5, size=(16, dim)) for i in range(3)}
    spks = {f"spk_{i}": np.ones((1, dim)) * (i - 1.5) * 4.0 for i in range(4)}
    seqs, spk_ids, kw_ids = [], [], []
    for s_name, s_off in spks.items():
        for k_name, base in kws.items():
            seqs.append(base + s_off + 0.02 * rng.normal(size=base.shape))
            spk_ids.append(s_name)
            kw_ids.append(k_name)

    raw_stats = compute_speaker_variance_stats(
        seqs, spk_ids, kw_ids, projector=None
    )
    proj = SpeakerSubspaceProjector.fit(
        seqs, spk_ids, rank=1, keyword_ids=kw_ids
    )
    proj_stats = compute_speaker_variance_stats(
        seqs, spk_ids, kw_ids, projector=proj
    )

    assert raw_stats["speaker_to_keyword_ratio"] > 5.0
    assert proj_stats["speaker_variance"] < 0.01 * raw_stats["speaker_variance"]
    assert proj_stats["speaker_to_keyword_ratio"] < 0.05


def test_keyword_centered_subspace_preserves_keywords_under_unbalanced() -> None:
    rng = np.random.default_rng(29)
    dim = 10
    e0 = np.zeros((1, dim))
    e0[0, 0] = 1.0  # pure speaker direction
    e1 = np.zeros((1, dim))
    e1[0, 1] = 1.0  # pure keyword direction

    kw_a = 2.0 * e1 + 0.01 * rng.normal(size=(12, dim))
    kw_b = -2.0 * e1 + 0.01 * rng.normal(size=(12, dim))

    # Unbalanced calibration: S0 mostly A (5 vs 1); S1 mostly B (1 vs 5)
    seqs = (
        [kw_a + 1.5 * e0 for _ in range(5)]
        + [kw_b + 1.5 * e0]
        + [kw_a - 1.5 * e0]
        + [kw_b - 1.5 * e0 for _ in range(5)]
    )
    spks = ["S0"] * 6 + ["S1"] * 6
    kws = ["A"] * 5 + ["B"] + ["A"] + ["B"] * 5

    unbal = SpeakerSubspaceProjector.fit(seqs, spks, rank=1)
    centered = SpeakerSubspaceProjector.fit(
        seqs, spks, rank=1, keyword_ids=kws
    )

    diff_unbal = float(
        np.linalg.norm(
            unbal.transform(kw_a).mean(axis=0)
            - unbal.transform(kw_b).mean(axis=0)
        )
    )
    diff_centered = float(
        np.linalg.norm(
            centered.transform(kw_a).mean(axis=0)
            - centered.transform(kw_b).mean(axis=0)
        )
    )
    assert diff_centered > 3.9
    assert diff_centered > diff_unbal + 1.0


def test_trim_active_frames_slices_low_energy_edges() -> None:
    low = np.ones((15, 6), dtype=np.float64) * 0.1
    high = np.ones((20, 6), dtype=np.float64) * 2.0
    traj = np.concatenate([low, high, low], axis=0)
    trimmed = trim_active_frames(traj, energy_ratio=0.25, min_frames=4)
    assert len(trimmed) == 20
    assert np.allclose(trimmed, high)


def test_compute_roc_auc_exact_and_ties() -> None:
    assert compute_roc_auc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert compute_roc_auc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert compute_roc_auc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert np.isclose(compute_roc_auc([0.9, 0.4], [0.5, 0.2]), 0.75)


def test_streaming_scan_nms_deduplicates_hits() -> None:
    rng = np.random.default_rng(11)
    dim = 12
    phase = np.linspace(0.0, 4.0, 20)[:, None] + np.arange(dim)[None, :] * 0.4
    kw = np.sin(phase)
    matcher = TrainingFreeKWSMatcher(output_length=8)
    matcher.enroll("wake_word", [kw])

    stream = 0.05 * rng.normal(size=(80, dim))
    stream[25:45] = kw
    hits = matcher.scan_stream(
        stream, window_length=20, threshold=0.75, iou_threshold=0.4
    )
    assert len(hits) == 1
    assert hits[0].keyword == "wake_word"
    assert temporal_iou(hits[0].start_frame, hits[0].end_frame, 25, 45) > 0.6


def test_calibrate_background_threshold_eliminates_background_hits() -> None:
    rng = np.random.default_rng(19)
    dim = 10
    phase = np.linspace(0.0, 3.0, 14)[:, None] + np.arange(dim)[None, :] * 0.3
    kw = np.sin(phase)
    bg_stream = 0.08 * rng.normal(size=(60, dim))

    matcher = TrainingFreeKWSMatcher(output_length=8)
    matcher.enroll("cmd", [kw])
    scores = matcher.collect_stream_scores(bg_stream, window_length=14, hop=1)
    thr, stats = calibrate_background_threshold(scores, sigma_margin=0.5)
    assert np.isclose(thr, stats["peak"] + 0.5 * stats["std"])
    assert matcher.scan_stream(
        bg_stream, window_length=14, threshold=thr, hop=1
    ) == []


def test_speechcommands_split_loader_parses_speaker_ids(tmp_path: Path) -> None:
    (tmp_path / "yes").mkdir()
    (tmp_path / "no").mkdir()
    (tmp_path / "yes" / "0a7c2a8d_nohash_0.wav").write_bytes(b"")
    (tmp_path / "no" / "1b4c9b89_nohash_1.wav").write_bytes(b"")
    (tmp_path / "validation_list.txt").write_text(
        "no/1b4c9b89_nohash_1.wav\n", encoding="utf-8"
    )
    (tmp_path / "testing_list.txt").write_text(
        "yes/0a7c2a8d_nohash_0.wav\n", encoding="utf-8"
    )

    test_recs = load_speechcommands_split(tmp_path, "test", ["yes", "no"])
    assert len(test_recs) == 1
    assert test_recs[0].keyword == "yes"
    assert test_recs[0].speaker_id == "0a7c2a8d"


def test_audit_cli_rejects_missing_or_conflicting_args() -> None:
    invalid_cases = [
        ["--config", "c.yaml"],
        [
            "--config",
            "c.yaml",
            "--speechcommands-dir",
            "d",
            "--manifest",
            "m.jsonl",
        ],
        [
            "--config",
            "c.yaml",
            "--speechcommands-dir",
            "d",
            "--cal-manifest",
            "c.jsonl",
        ],
        [
            "--config",
            "c.yaml",
            "--speechcommands-dir",
            "d",
            "--speaker-rank",
            "0",
        ],
        [
            "--config",
            "c.yaml",
            "--speechcommands-dir",
            "d",
            "--keywords",
            "only_one",
        ],
    ]
    for argv in invalid_cases:
        with pytest.raises(SystemExit) as exc_info:
            audit_main(argv)
        assert exc_info.value.code == 2


def test_fsmn_backbone_hook_captures_pre_projection_input_and_dim() -> None:
    class _FakeHookHandle:
        def __init__(self, hooks: list, fn) -> None:
            self._hooks = hooks
            self._fn = fn
            self.removed = False

        def remove(self) -> None:
            self.removed = True
            if self._fn in self._hooks:
                self._hooks.remove(self._fn)

    class _FakeOutLinear2:
        def __init__(self, input_dim: int, output_dim: int) -> None:
            self.input_dim = input_dim
            self.output_dim = output_dim
            self._hooks: list = []

        def register_forward_hook(self, fn) -> _FakeHookHandle:
            self._hooks.append(fn)
            return _FakeHookHandle(self._hooks, fn)

        def __call__(self, inp_tuple):
            arr, cache = inp_tuple
            out = np.zeros(
                (arr.shape[0], arr.shape[1], self.output_dim), dtype=np.float64
            )
            for fn in list(self._hooks):
                fn(self, (inp_tuple,), (out, cache))
            return out, cache

    class _FakeFSMNBackbone:
        def __init__(self, pre_proj: np.ndarray, output_dim: int = 2599) -> None:
            self._pre_proj = pre_proj
            self.out_linear2 = _FakeOutLinear2(pre_proj.shape[-1], output_dim)

        def __call__(self, x, in_cache):
            return self.out_linear2((self._pre_proj, in_cache))

    class _FakeRegularBackbone:
        def __call__(self, x, in_cache):
            return x, in_cache

    pre_proj = np.arange(1 * 10 * 140, dtype=np.float64).reshape(1, 10, 140)
    fsmn_backbone = _FakeFSMNBackbone(pre_proj, output_dim=2599)
    fake_fsmn_model = type(
        "Model", (), {"hdim": 128, "backbone": fsmn_backbone}
    )()

    assert _resolve_backbone_feature_dim(fake_fsmn_model) == 140
    hidden = _run_backbone_hidden(fsmn_backbone, pre_proj, None)
    assert hidden.shape == (1, 10, 140)
    assert np.allclose(hidden, pre_proj)
    assert fsmn_backbone.out_linear2._hooks == []

    reg_x = np.ones((1, 10, 64), dtype=np.float64)
    reg_backbone = _FakeRegularBackbone()
    fake_reg_model = type("Model", (), {"hdim": 64, "backbone": reg_backbone})()
    assert _resolve_backbone_feature_dim(fake_reg_model) == 64
    assert _run_backbone_hidden(reg_backbone, reg_x, None).shape == (1, 10, 64)


def test_infer_output_dim_supports_classifier_and_fsmn_out_linear2() -> None:
    cls_sd = {"classifier.out.3.bias": np.zeros((11,))}
    assert WeKWSFeatureExtractor._infer_output_dim(cls_sd) == 11

    fsmn_sd = {"backbone.out_linear2.linear.weight": np.zeros((2599, 140))}
    assert WeKWSFeatureExtractor._infer_output_dim(fsmn_sd) == 2599


def test_load_manifest_validates_required_keys(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        '{"wav": "clips/a.wav", "keyword": "yes", "speaker_id": "s1"}\n',
        encoding="utf-8",
    )
    recs = load_manifest(good)
    assert len(recs) == 1
    assert recs[0].wav_path == (tmp_path / "clips" / "a.wav").resolve()
    assert recs[0].keyword == "yes" and recs[0].speaker_id == "s1"

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"keyword": "yes", "speaker_id": "s1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="requires 'wav'"):
        load_manifest(bad)
