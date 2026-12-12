# White-Box Speaker / Rate Trajectory & Temporal IoU NMS Audit Tool

Lightweight, self-contained representation audit toolkit under `tools/` for **`wenet-e2e/wekws`**: extracts `[T, D]` trajectories from any WeKWS `config.yaml` + `.pt` checkpoint (`input` CMVN/MFCC/Fbank vs. `backbone` hidden states) and diagnoses speaker-timbre leakage, speaking-rate brittleness, and streaming duplicate-trigger behavior without modifying `wekws/`.

> **Dependencies:** Pure-NumPy audit math and offline unit tests (`matcher.py`, `test_audit_trajectory.py`) require only `numpy`. Running `audit_trajectory.py` against a real `.pt` checkpoint lazy-imports the `torch`, `torchaudio`, and `pyyaml` stack already installed in WeKWS.

---

## Practical Example: Auditing WeKWS `MDTC` & `DS-TCN` on Speech Commands v1

We trained a standard WeKWS `MDTC` model (`examples/speechcommand_v1/s0/conf/mdtc.yaml`, `hidden_dim=64`, MFCC-80, `GlobalClassifier`, **`93.14%`** 10-keyword test accuracy) and compared four representations using **strictly disjoint** speaker splits (`validation_list.txt` 300 utterances / 29 speakers for keyword-centered speaker calibration; `testing_list.txt` 200 utterances / 29 unseen speakers for 1-shot cross-speaker & rate evaluation):

| Audited Setup (`stage`) | Speaker/Keyword Var Ratio (`Raw -> Rank-3 Proj`) | `1.0x` 1-Shot Acc (`Proj(arc)` / `Proj(mean)`) | `1.0x` ROC-AUC (`Raw(arc)` -> `Proj(arc)` / `Proj(mean)`) | Streaming NMS (`24.3s`, 12 events) |
| :--- | :---: | :---: | :---: | :--- |
| Input `MFCC-80` (`input`) | `9.552 -> 6.967` | `15.5%` / `20.0%` | `0.5276 -> 0.5360` / `0.5697` | `0` hits (`0` FP) |
| Untrained `MDTC` (`backbone`) | `11.538 -> 8.195` | `13.0%` / `17.0%` | `0.5170 -> 0.5163` / `0.5329` | `0` hits (`1` FP) |
| **Trained `MDTC` (`backbone`, 93.14% acc)** | **`0.682 -> 0.560`** | **`53.0%` / `80.5%`** | **`0.7354 -> 0.8603` / `0.9496`** | **`36 -> 3` hits (`91.7%` suppr., `0` conf, `0` FP, `mIoU=0.695`)** |
| Pretrained Chinese `DS-TCN` (`kws_wenwen_dstcn`, out-of-domain) | `13.798 -> 6.840` | `16.5%` / `19.5%` | `0.5390 -> 0.5401` / `0.5889` | `0` hits (`0` FP) |

> **FSMN-CTC architecture support verified:** Tested end-to-end against ModelScope `thuduj12/kws_wenwen_fsmn_ctc` (`feature_extraction_conf.feature_type=fbank`, `frame_skip=3`, `hop=0.030s`) on AISHELL-1 Mandarin clips — `WeKWSFeatureExtractor` intercepts the pre-projection `out_linear2` input (`[T, 140]` rather than 2,599-dim CTC logits), reducing raw `Speaker/Keyword Var Ratio` from `1.376` (`input`, `400d`) to `0.774` (`backbone`, `140d`).

---

## Key Insights This Tool Surfaces for WeKWS Developers

1. **Quantifying Speaker-Variance Collapse vs. Domain Mismatch:**
   - Raw `MFCC-80` and randomly initialized `MDTC` are dominated by speaker identity (`Speaker/Keyword Var Ratio = 9.55`–`11.54`). Converged `MDTC` training collapses speaker variance **14×** (`9.552 -> 0.682`, further reduced to `0.560` after rank-3 projection).
   - Running the same audit on an out-of-domain checkpoint (`thuduj12/kws_wenwen_dstcn`, trained on Mandarin wake words) immediately flags failure (`Speaker/Keyword Var Ratio = 13.798`, top-1 speaker PCA `65.6%`) **using unlabeled/disjoint verification data alone**.
2. **Exposing `GlobalClassifier` Pooling Bias & `speed_perturb: false` Drift:**
   - On `MDTC` (`GlobalClassifier` pools time frames before classification), utterance-mean 1-shot matching achieves `80.5%` Acc / `0.9496` AUC at `1.0x` (`yes`/`on`/`off` = `100%`, `down`/`right`/`up` = `95%`), whereas frame-ordered `Proj(arc)` sits at `53.0%` / `0.8603` and 1-shot outlier takes are immediately isolated (e.g., `go: 0%` with classifier probability `0.231`).
   - Because `examples/speechcommand_v1/s0/conf/mdtc.yaml` sets `speed_perturb: false`, speaking-rate shifts cut `Proj(mean)` accuracy by **22–25 points** (`80.5% -> 58.5%` at `0.80x`, `55.0%` at `1.30x`), giving a concrete signal to enable speed perturbation or train frame-aligned CTC/KWS models for streaming localization.
3. **Verifying Streaming Duplicate Suppression (`Temporal IoU NMS`):**
   - Over a continuous 24.3s mixed filler + multi-rate keyword stream (`threshold=0.6153`, calibrated strictly from non-target filler frames), raw sliding windows fire **36** overlapping triggers; Temporal IoU NMS merges them into **3** clean events (**`91.7%` duplicate suppression**, **`0` confusions**, **`0` false triggers**, `mean_IoU = 0.695`), while confirming why `GlobalClassifier` backbones only localize high-confidence non-warped bursts (`3/12` vs. CTC/frame-level models).

---

## Quick Start

### 1. Audit a WeKWS Model on Google Speech Commands v1
```bash
# Audit trained backbone representations (default stage=backbone, rank=3)
python tools/acoustic_trajectory_audit/audit_trajectory.py \
  --config examples/speechcommand_v1/s0/conf/mdtc.yaml \
  --checkpoint exp/mdtc/best_mdtc.pt \
  --stage backbone \
  --speechcommands-dir /path/to/speech_commands_v1

# Compare against raw CMVN acoustic input features
python tools/acoustic_trajectory_audit/audit_trajectory.py \
  --config examples/speechcommand_v1/s0/conf/mdtc.yaml \
  --stage input \
  --speechcommands-dir /path/to/speech_commands_v1
```

### 2. Audit Any Custom WeKWS Model via JSONL Manifest
Prepare a JSONL manifest (`{"wav": "/abs/or/rel/path.wav", "keyword": "hi_xiaowen", "speaker_id": "spk_01"}`) and pass `--manifest` (plus optional `--cal-manifest` for a separate calibration speaker pool):
```bash
python tools/acoustic_trajectory_audit/audit_trajectory.py \
  --config examples/hi_xiaowen/s0/conf/ds_tcn.yaml \
  --checkpoint exp/ds_tcn/avg_30.pt \
  --manifest eval_manifest.jsonl \
  --cal-manifest cal_manifest.jsonl \
  --keywords "Hi_Xiaowen,Nihao_Wenwen" \
  --output-json audit_report.json
```

### 3. Run Zero-Download Offline Unit Tests
```bash
pytest tools/acoustic_trajectory_audit/test_audit_trajectory.py -v
```

---

## Directory Layout

```text
tools/acoustic_trajectory_audit/
├── audit_trajectory.py       # CLI tool running the 3 WeKWS white-box audits
├── wekws_extractor.py        # Lazy-imported WeKWS KWSModel / Kaldi feature & dataset adapter
├── matcher.py                # Pure-NumPy core: subspace PCA, arc-length alignment, ROC-AUC, NMS
├── test_audit_trajectory.py  # Zero-download offline pytest suite (14 tests)
└── README.md                 # Documentation, insights, and CLI usage
```

## Reference

Adapted from [disentangle-acoustic-print](https://github.com/leeoisaboy/disentangle-acoustic-print).
