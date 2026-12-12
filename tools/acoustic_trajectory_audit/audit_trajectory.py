"""White-Box Speaker/Rate Trajectory & Temporal IoU NMS Audit Tool for WeKWS.

Audits any `wenet-e2e/wekws` checkpoint or input representation across 3 steps:
  1. Speaker-Subspace Variance Audit (speaker PCA & speaker/keyword variance).
  2. Cross-Speaker & Speaking-Rate Drift Audit (0.8x / 1.0x / 1.3x).
  3. Streaming Multi-Trigger & Temporal IoU NMS Audit (deduplication & FP).

Example (Google Speech Commands v1 + WeKWS MDTC checkpoint):
  python tools/acoustic_trajectory_audit/audit_trajectory.py \\
    --config examples/speechcommand_v1/s0/conf/mdtc.yaml \\
    --checkpoint exp/mdtc/best.pt \\
    --speechcommands-dir /path/to/speech_commands_v1 \\
    --stage backbone
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from matcher import (
    SpeakerSubspaceProjector,
    TrainingFreeKWSMatcher,
    calibrate_background_threshold,
    compute_roc_auc,
    compute_speaker_variance_stats,
    l2_normalize,
    ordered_arc_fingerprint,
    temporal_iou,
    trim_active_frames,
)
from wekws_extractor import (
    UtteranceRecord,
    WeKWSFeatureExtractor,
    load_manifest,
    load_speechcommands_split,
)

DEFAULT_COMMANDS = "yes,no,up,down,left,right,on,off,stop,go"
DEFAULT_FILLERS = (
    "bed", "bird", "cat", "dog", "tree", "wow", "zero", "one", "two", "four"
)


def _select_stratified(
    records: Sequence[UtteranceRecord],
    keywords: Sequence[str],
    limit: int,
) -> list[UtteranceRecord]:
    by_kw: dict[str, list[UtteranceRecord]] = defaultdict(list)
    for rec in records:
        if rec.keyword in keywords:
            by_kw[rec.keyword].append(rec)
    for kw in by_kw:
        by_kw[kw].sort(key=lambda r: (r.speaker_id, r.wav_path.name))

    selected: list[UtteranceRecord] = []
    idx = 0
    while len(selected) < limit:
        progressed = False
        for kw in keywords:
            items = by_kw.get(kw, [])
            if idx < len(items) and len(selected) < limit:
                selected.append(items[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def _pick_disjoint_enrollment(
    records: Sequence[UtteranceRecord],
    keywords: Sequence[str],
) -> tuple[dict[str, UtteranceRecord], list[UtteranceRecord]]:
    """Select 1 clip per keyword while guaranteeing disjoint query speakers."""
    by_spk: dict[str, dict[str, UtteranceRecord]] = defaultdict(dict)
    for rec in records:
        if rec.keyword in keywords and rec.keyword not in by_spk[rec.speaker_id]:
            by_spk[rec.speaker_id][rec.keyword] = rec

    enroll: dict[str, UtteranceRecord] = {}
    enroll_speakers: set[str] = set()
    ranked_speakers = sorted(by_spk.keys(), key=lambda s: (-len(by_spk[s]), s))
    for spk in ranked_speakers:
        needed = [
            kw for kw in keywords if kw not in enroll and kw in by_spk[spk]
        ]
        if not needed:
            continue
        enroll_speakers.add(spk)
        for kw in needed:
            enroll[kw] = by_spk[spk][kw]
        if len(enroll) == len(keywords):
            break

    queries = [
        r
        for r in records
        if r.speaker_id not in enroll_speakers and r.keyword in enroll
    ]
    if not queries:
        enroll_paths = {rec.wav_path for rec in enroll.values()}
        queries = [
            r
            for r in records
            if r.wav_path not in enroll_paths and r.keyword in enroll
        ]
    return enroll, queries


def _evaluate_cross_speaker_rates(
    enroll_trajs: dict[str, np.ndarray],
    query_records: Sequence[UtteranceRecord],
    extractor: WeKWSFeatureExtractor,
    projector: SpeakerSubspaceProjector | None,
    speed_factors: Sequence[float],
) -> dict[str, dict]:
    keywords = sorted(enroll_trajs.keys())
    trimmed_enroll = {
        kw: trim_active_frames(traj) for kw, traj in enroll_trajs.items()
    }

    def _run_mode(
        queries_extracted: Sequence[tuple[np.ndarray, str]],
        rep_fn,
        use_proj: bool,
    ) -> dict:
        tmpls = {
            kw: rep_fn(
                projector.transform(traj)
                if (use_proj and projector is not None)
                else traj
            )
            for kw, traj in trimmed_enroll.items()
        }
        correct = 0
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        per_kw_stats = {kw: {"total": 0, "correct": 0} for kw in keywords}
        for traj, gold_kw in queries_extracted:
            active = trim_active_frames(traj)
            if len(active) < 2:
                continue
            prepped = (
                projector.transform(active)
                if (use_proj and projector is not None)
                else active
            )
            vec = rep_fn(prepped)
            scores = [
                (kw, float(np.dot(vec, tmpl))) for kw, tmpl in tmpls.items()
            ]
            scores.sort(key=lambda item: item[1], reverse=True)
            pred_kw = scores[0][0]
            per_kw_stats[gold_kw]["total"] += 1
            if pred_kw == gold_kw:
                correct += 1
                per_kw_stats[gold_kw]["correct"] += 1
            for kw, score in scores:
                (pos_scores if kw == gold_kw else neg_scores).append(score)

        total = sum(v["total"] for v in per_kw_stats.values())
        acc = (correct / float(total)) if total else 0.0
        auc = (
            compute_roc_auc(pos_scores, neg_scores)
            if (pos_scores and neg_scores)
            else 0.0
        )
        per_kw_acc = {
            kw: round(v["correct"] / float(v["total"]), 4)
            if v["total"]
            else 0.0
            for kw, v in per_kw_stats.items()
        }
        return {
            "top1_acc": round(acc, 4),
            "roc_auc": round(auc, 4),
            "n_queries": total,
            "per_keyword_acc": per_kw_acc,
        }

    comparators = (
        ("raw_linear", lambda t: ordered_arc_fingerprint(t, 8, "linear"), False),
        ("raw_arc", lambda t: ordered_arc_fingerprint(t, 8, "arc"), False),
        ("proj_arc", lambda t: ordered_arc_fingerprint(t, 8, "arc"), True),
        ("proj_mean", lambda t: l2_normalize(t.mean(axis=0)), True),
    )

    summary: dict[str, dict] = {}
    for sf in speed_factors:
        key = f"{sf:.2f}x"
        extracted = [
            (extractor.extract_wav(r.wav_path, speed_factor=sf), r.keyword)
            for r in query_records
        ]
        summary[key] = {
            mode_name: _run_mode(extracted, rep_fn, use_proj)
            for mode_name, rep_fn, use_proj in comparators
        }
    return summary


def _run_streaming_nms_audit(
    enroll_trajs: dict[str, np.ndarray],
    query_records: Sequence[UtteranceRecord],
    filler_trajs: Sequence[np.ndarray],
    extractor: WeKWSFeatureExtractor,
    projector: SpeakerSubspaceProjector | None,
    speed_factors: Sequence[float],
    stream_keywords: int,
) -> dict[str, float]:
    matcher = TrainingFreeKWSMatcher(
        output_length=8, projector=projector, resample="arc"
    )
    trimmed_enroll = {
        kw: trim_active_frames(traj) for kw, traj in enroll_trajs.items()
    }
    for kw, traj in trimmed_enroll.items():
        matcher.enroll(kw, [traj])

    win_len = max(
        6, int(np.median([len(t) for t in trimmed_enroll.values()]))
    )
    scales = (0.70, 0.85, 1.0, 1.20)

    mid = max(1, len(filler_trajs) // 2)
    cal_bg = np.concatenate(filler_trajs[:mid], axis=0)
    eval_fillers = list(filler_trajs[mid:]) or list(filler_trajs[:mid])

    bg_scores = matcher.collect_stream_scores(
        cal_bg, window_length=win_len, scales=scales, hop=2
    )
    threshold, bg_stats = calibrate_background_threshold(
        bg_scores, sigma_margin=0.5
    )

    # Embed held-out keyword events between non-target filler utterances
    chosen = list(query_records[:stream_keywords])
    stream_chunks: list[np.ndarray] = []
    gt_events: list[tuple[str, int, int]] = []
    cursor = 0
    for idx, rec in enumerate(chosen):
        filler = eval_fillers[idx % len(eval_fillers)]
        stream_chunks.append(filler)
        cursor += len(filler)

        sf = speed_factors[idx % len(speed_factors)]
        kw_traj = extractor.extract_wav(rec.wav_path, speed_factor=sf)
        start_f = cursor
        end_f = cursor + len(kw_traj)
        stream_chunks.append(kw_traj)
        gt_events.append((rec.keyword, start_f, end_f))
        cursor = end_f

    stream_chunks.append(eval_fillers[-1])
    full_stream = np.concatenate(stream_chunks, axis=0)

    # Count raw pre-NMS sliding-window candidates for comparison
    prepped = matcher._prepare(full_stream)
    raw_candidates = 0
    for scale in scales:
        win = max(4, int(round(win_len * scale)))
        if win > len(prepped):
            continue
        for start in range(0, len(prepped) - win + 1, 2):
            vec = ordered_arc_fingerprint(
                prepped[start : start + win],
                matcher.output_length,
                matcher.resample,
            )
            best_s = max(
                float(np.dot(vec, tmpl)) for tmpl in matcher._templates.values()
            )
            if best_s >= threshold:
                raw_candidates += 1

    hits = matcher.scan_stream(
        full_stream,
        window_length=win_len,
        scales=scales,
        hop=2,
        threshold=threshold,
        iou_threshold=0.4,
        frame_hop_sec=extractor.frame_hop_sec,
    )

    used_hits: set[int] = set()
    detected = 0
    confusions = 0
    ious: list[float] = []
    for gold_kw, g0, g1 in gt_events:
        best_i, best_iou = -1, 0.0
        for hi, h in enumerate(hits):
            if hi in used_hits:
                continue
            iou = temporal_iou(h.start_frame, h.end_frame, g0, g1)
            if iou >= 0.2 and iou > best_iou:
                best_i, best_iou = hi, iou
        if best_i >= 0:
            used_hits.add(best_i)
            ious.append(best_iou)
            if hits[best_i].keyword == gold_kw:
                detected += 1
            else:
                confusions += 1

    false_triggers = len(hits) - len(used_hits)
    suppress_ratio = (
        (1.0 - len(hits) / float(raw_candidates)) if raw_candidates > 0 else 0.0
    )
    return {
        "stream_duration_sec": round(
            len(full_stream) * extractor.frame_hop_sec, 2
        ),
        "threshold": round(threshold, 4),
        "bg_peak": round(bg_stats["peak"], 4),
        "embedded_events": float(len(gt_events)),
        "raw_candidates_before_nms": float(raw_candidates),
        "post_nms_hits": float(len(hits)),
        "duplicate_suppression_rate": round(suppress_ratio, 4),
        "detected_events": float(detected),
        "event_recall": round(detected / float(max(1, len(gt_events))), 4),
        "confusions": float(confusions),
        "false_triggers": float(false_triggers),
        "mean_temporal_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def _parse_speed_factors(
    spec: str, parser: argparse.ArgumentParser
) -> tuple[float, ...]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        parser.error("--speed-factors must be a non-empty comma-separated list")
    vals: list[float] = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            parser.error(f"Invalid float {p!r} in --speed-factors")
        if v <= 0.0:
            parser.error(
                f"All values in --speed-factors must be > 0 (got {v})"
            )
        vals.append(v)
    return tuple(vals)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "White-box speaker/rate trajectory and Temporal IoU NMS "
            "audit tool for WeKWS."
        )
    )
    parser.add_argument(
        "--config", required=True, help="Path to WeKWS config.yaml"
    )
    parser.add_argument(
        "--checkpoint", default=None, help="Optional WeKWS checkpoint .pt"
    )
    parser.add_argument(
        "--stage",
        choices=["input", "backbone"],
        default="backbone",
        help="Stage to audit: CMVN input or backbone hidden (default: backbone)",
    )
    parser.add_argument(
        "--speechcommands-dir",
        help="Root dir of Google Speech Commands v1 dataset",
    )
    parser.add_argument(
        "--manifest",
        help="Evaluation JSONL manifest ({wav, keyword, speaker_id})",
    )
    parser.add_argument(
        "--cal-manifest",
        help="Optional separate calibration JSONL manifest",
    )
    parser.add_argument(
        "--keywords",
        default=DEFAULT_COMMANDS,
        help=f"Comma-separated target keywords (default: {DEFAULT_COMMANDS})",
    )
    parser.add_argument(
        "--speed-factors",
        default="0.8,1.0,1.3",
        help="Comma-separated speaking rates (default: 0.8,1.0,1.3)",
    )
    parser.add_argument(
        "--speaker-rank",
        type=int,
        default=3,
        help="Keyword-centered speaker subspace rank (default: 3)",
    )
    parser.add_argument(
        "--max-cal-utts",
        type=int,
        default=300,
        help="Max calibration utterances",
    )
    parser.add_argument(
        "--max-eval-utts",
        type=int,
        default=200,
        help="Max held-out query utterances",
    )
    parser.add_argument(
        "--stream-keywords",
        type=int,
        default=12,
        help="Keyword events in streaming NMS test",
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device (default: cpu)"
    )
    parser.add_argument(
        "--output-json", help="Optional path to write full JSON audit report"
    )
    args = parser.parse_args(argv)

    if bool(args.speechcommands_dir) == bool(args.manifest):
        parser.error(
            "Specify exactly one of --speechcommands-dir or --manifest."
        )
    if args.cal_manifest and not args.manifest:
        parser.error("--cal-manifest requires --manifest.")
    if args.speaker_rank is not None and args.speaker_rank < 1:
        parser.error("--speaker-rank must be >= 1.")
    if (
        args.max_cal_utts < 10
        or args.max_eval_utts < 10
        or args.stream_keywords < 1
    ):
        parser.error(
            "--max-cal-utts, --max-eval-utts >= 10 and --stream-keywords >= 1."
        )

    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    if len(keywords) < 2:
        parser.error(
            "--keywords must specify at least 2 comma-separated keywords."
        )
    speed_factors = _parse_speed_factors(args.speed_factors, parser)

    extractor = WeKWSFeatureExtractor(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        stage=args.stage,
        device=args.device,
    )

    if args.speechcommands_dir:
        cal_pool = load_speechcommands_split(
            args.speechcommands_dir, "val", keywords
        )
        eval_pool = load_speechcommands_split(
            args.speechcommands_dir, "test", keywords
        )
        filler_pool = load_speechcommands_split(
            args.speechcommands_dir, "test", DEFAULT_FILLERS
        )
        if not filler_pool:
            filler_pool = load_speechcommands_split(
                args.speechcommands_dir, "val", None
            )
            filler_pool = [r for r in filler_pool if r.keyword not in keywords]
    else:
        eval_pool = load_manifest(args.manifest)
        cal_pool = (
            load_manifest(args.cal_manifest) if args.cal_manifest else eval_pool
        )
        filler_pool = [r for r in eval_pool if r.keyword not in keywords]
        if not filler_pool:
            filler_pool = [r for r in cal_pool if r.keyword not in keywords]

    cal_records = _select_stratified(cal_pool, keywords, args.max_cal_utts)
    if len({r.speaker_id for r in cal_records}) < 2:
        raise ValueError(
            "Calibration split needs at least two distinct speakers."
        )

    cal_speakers = {r.speaker_id for r in cal_records}
    if not args.manifest or args.cal_manifest:
        disjoint_eval = [
            r for r in eval_pool if r.speaker_id not in cal_speakers
        ]
        if disjoint_eval:
            eval_pool = disjoint_eval

    enroll_recs, remaining_eval = _pick_disjoint_enrollment(
        eval_pool, keywords
    )
    query_records = _select_stratified(
        remaining_eval, sorted(enroll_recs.keys()), args.max_eval_utts
    )

    ckpt_label = args.checkpoint or "random-init"
    print(
        f"=== WeKWS White-Box Trajectory Audit "
        f"({args.stage}, checkpoint={ckpt_label}) ==="
    )
    n_unseen = len({r.speaker_id for r in query_records})
    print(
        f"Feature dim={extractor.feature_dim}, "
        f"hop={extractor.frame_hop_sec:.3f}s | "
        f"Cal={len(cal_records)} utts ({len(cal_speakers)} speakers) | "
        f"Enroll={len(enroll_recs)} kws (1-shot) | "
        f"Eval={len(query_records)} utts ({n_unseen} unseen speakers)"
    )

    # Section 1: Speaker-Subspace Variance Audit
    cal_trajs = [extractor.extract_wav(r.wav_path) for r in cal_records]
    cal_spks = [r.speaker_id for r in cal_records]
    cal_kws = [r.keyword for r in cal_records]

    projector = SpeakerSubspaceProjector.fit(
        cal_trajs,
        cal_spks,
        rank=args.speaker_rank,
        variance_threshold=0.95,
        keyword_ids=cal_kws,
    )

    eval_trajs_1x = [extractor.extract_wav(r.wav_path) for r in query_records]
    eval_spks = [r.speaker_id for r in query_records]
    eval_kws = [r.keyword for r in query_records]

    raw_stats = compute_speaker_variance_stats(
        eval_trajs_1x, eval_spks, eval_kws, projector=None
    )
    proj_stats = compute_speaker_variance_stats(
        eval_trajs_1x, eval_spks, eval_kws, projector=projector
    )

    cal_var_pct = 100.0 * float(projector.explained_variance_ratio.sum())
    print("\n--- [1] Speaker-Subspace Variance Audit (Held-Out Speakers) ---")
    print(
        f"  Calibration subspace rank={projector.basis.shape[1]} "
        f"(explains {cal_var_pct:.1f}% of cal speaker shift)"
    )
    print(
        f"  Test speaker PCA: top1={100.0 * raw_stats['pca_top1_var']:.1f}%, "
        f"top5={100.0 * raw_stats['pca_top5_var']:.1f}%, "
        f"rank_95={int(raw_stats['effective_rank_95'])}"
    )
    print(
        "  Speaker/Keyword Var Ratio: "
        f"raw={raw_stats['speaker_to_keyword_ratio']:.3f} -> "
        f"projected={proj_stats['speaker_to_keyword_ratio']:.3f} "
        f"(speaker_var {raw_stats['speaker_variance']:.3f} -> "
        f"{proj_stats['speaker_variance']:.3f})"
    )

    # Section 2: Cross-Speaker & Speaking-Rate Drift Audit
    enroll_trajs = {
        kw: extractor.extract_wav(rec.wav_path)
        for kw, rec in enroll_recs.items()
    }
    drift_report = _evaluate_cross_speaker_rates(
        enroll_trajs, query_records, extractor, projector, speed_factors
    )

    print("\n--- [2] Cross-Speaker & Speaking-Rate Drift Audit (1-Shot) ---")
    for sf_key, modes in drift_report.items():
        rl = modes["raw_linear"]
        ra = modes["raw_arc"]
        pa = modes["proj_arc"]
        pm = modes["proj_mean"]
        print(
            f"  Speed={sf_key:<6} "
            f"| Raw(linear): Acc={100.0 * rl['top1_acc']:5.1f}% "
            f"AUC={rl['roc_auc']:.4f} "
            f"| Raw(arc): Acc={100.0 * ra['top1_acc']:5.1f}% "
            f"AUC={ra['roc_auc']:.4f} "
            f"| Proj(arc): Acc={100.0 * pa['top1_acc']:5.1f}% "
            f"AUC={pa['roc_auc']:.4f} "
            f"| Proj(mean): Acc={100.0 * pm['top1_acc']:5.1f}% "
            f"AUC={pm['roc_auc']:.4f}"
        )

    normal_key = (
        "1.00x" if "1.00x" in drift_report else next(iter(drift_report))
    )
    kw_accs = sorted(
        drift_report[normal_key]["proj_mean"]["per_keyword_acc"].items(),
        key=lambda kv: kv[1],
    )
    print(
        f"  Per-keyword 1-shot Proj(mean) accuracy (at {normal_key}):"
    )
    print("    " + ", ".join(f"{kw}:{100.0 * acc:.0f}%" for kw, acc in kw_accs))

    # Section 3: Streaming Multi-Trigger & Temporal IoU NMS Audit
    filler_recs = filler_pool[: max(12, args.stream_keywords * 2)]
    filler_trajs = [extractor.extract_wav(r.wav_path) for r in filler_recs]
    stream_report = _run_streaming_nms_audit(
        enroll_trajs,
        query_records,
        filler_trajs,
        extractor,
        projector,
        speed_factors,
        args.stream_keywords,
    )
    print("\n--- [3] Streaming Trigger & Temporal IoU NMS Audit ---")
    print(
        f"  Stream={stream_report['stream_duration_sec']:.1f}s "
        f"({int(stream_report['embedded_events'])} events) | "
        f"bg_peak={stream_report['bg_peak']:.4f} -> "
        f"threshold={stream_report['threshold']:.4f}"
    )
    raw_n = int(stream_report["raw_candidates_before_nms"])
    post_n = int(stream_report["post_nms_hits"])
    suppr = 100.0 * stream_report["duplicate_suppression_rate"]
    print(
        f"  Candidates before NMS={raw_n} -> post-NMS hits={post_n} "
        f"(suppressed {suppr:.1f}%)"
    )
    det_n = int(stream_report["detected_events"])
    emb_n = int(stream_report["embedded_events"])
    print(
        f"  Recall={det_n}/{emb_n} ({100.0 * stream_report['event_recall']:.1f}%), "
        f"confusions={int(stream_report['confusions'])}, "
        f"false_triggers={int(stream_report['false_triggers'])}, "
        f"mean_IoU={stream_report['mean_temporal_iou']:.3f}"
    )

    if args.output_json:
        payload = {
            "stage": args.stage,
            "checkpoint": args.checkpoint,
            "feature_dim": extractor.feature_dim,
            "frame_hop_sec": extractor.frame_hop_sec,
            "subspace_rank": int(projector.basis.shape[1]),
            "speaker_variance_raw": raw_stats,
            "speaker_variance_projected": proj_stats,
            "cross_speaker_rate_drift": drift_report,
            "streaming_nms": stream_report,
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved JSON audit report -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
