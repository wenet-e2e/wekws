"""WeKWS feature/backbone extractor and dataset helpers for trajectory auditing.

Lazy-imports `torch`, `torchaudio`, `yaml`, and `wekws` so the pure-NumPy matcher
and offline unit tests run without heavy dependencies.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class UtteranceRecord:
    """Single labeled utterance entry used for calibration or held-out audit."""

    wav_path: Path
    keyword: str
    speaker_id: str


def _ensure_wekws_on_path(config_path: Path) -> None:
    """Add repository root to sys.path when run inside a `wenet-e2e/wekws` tree."""
    candidates = [
        Path(__file__).resolve().parents[2],
        config_path.resolve().parent,
    ]
    for cand in candidates:
        model_file = cand / "wekws" / "model" / "kws_model.py"
        if model_file.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def load_manifest(manifest_path: str | Path) -> list[UtteranceRecord]:
    """Load JSONL manifest (`{"wav": ..., "keyword": ..., "speaker_id": ...}`)."""
    path = Path(manifest_path)
    records: list[UtteranceRecord] = []
    with path.open("r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not all(k in item for k in ("wav", "keyword", "speaker_id")):
                raise ValueError(
                    f"Manifest row {line_no} in {path} requires "
                    "'wav', 'keyword', 'speaker_id'"
                )
            wav = Path(item["wav"])
            if not wav.is_absolute():
                wav = (path.parent / wav).resolve()
            records.append(
                UtteranceRecord(
                    wav_path=wav,
                    keyword=str(item["keyword"]),
                    speaker_id=str(item["speaker_id"]),
                )
            )
    return records


def load_speechcommands_split(
    root_dir: str | Path,
    split: str,
    keywords: Sequence[str] | None = None,
) -> list[UtteranceRecord]:
    """Load Speech Commands v1 `val`, `test`, or `train` split with speaker IDs.

    Speaker ID is parsed from filenames (`<speaker_id>_nohash_<idx>.wav`).
    """
    root = Path(root_dir)
    if split not in ("train", "val", "test"):
        raise ValueError(
            f"split must be 'train', 'val', or 'test' (got {split!r})"
        )

    val_file = root / "validation_list.txt"
    test_file = root / "testing_list.txt"
    val_set = (
        set(val_file.read_text(encoding="utf-8").splitlines())
        if val_file.exists()
        else set()
    )
    test_set = (
        set(test_file.read_text(encoding="utf-8").splitlines())
        if test_file.exists()
        else set()
    )
    if split in ("val", "test") and not (val_file.exists() and test_file.exists()):
        raise FileNotFoundError(
            f"Expected validation_list.txt and testing_list.txt inside {root}"
        )

    allowed = set(keywords) if keywords is not None else None
    records: list[UtteranceRecord] = []
    for kw_dir in sorted(root.iterdir()):
        if not kw_dir.is_dir() or kw_dir.name.startswith("_"):
            continue
        kw = kw_dir.name
        if allowed is not None and kw not in allowed:
            continue
        for wav_path in sorted(kw_dir.glob("*.wav")):
            rel = f"{kw}/{wav_path.name}"
            in_val = rel in val_set
            in_test = rel in test_set
            if split == "val" and not in_val:
                continue
            if split == "test" and not in_test:
                continue
            if split == "train" and (in_val or in_test):
                continue
            speaker_id = wav_path.stem.split("_nohash_")[0]
            records.append(
                UtteranceRecord(
                    wav_path=wav_path, keyword=kw, speaker_id=speaker_id
                )
            )
    return records


def _unwrap_first_tensor(obj: Any) -> Any:
    """Recursively unwrap tuple/list wrappers (e.g. FSMN `(tensor, cache)`)."""
    cur = obj
    while isinstance(cur, (tuple, list)) and cur:
        cur = cur[0]
    return cur


def _resolve_backbone_feature_dim(model: Any) -> int:
    """Return actual dimension extracted by `_run_backbone_hidden`."""
    backbone = getattr(model, "backbone", None)
    out_linear2 = getattr(backbone, "out_linear2", None)
    if out_linear2 is not None:
        if hasattr(out_linear2, "input_dim"):
            return int(out_linear2.input_dim)
        linear = getattr(out_linear2, "linear", None)
        if linear is not None and hasattr(linear, "in_features"):
            return int(linear.in_features)
    return int(model.hdim)


def _run_backbone_hidden(backbone: Any, x: Any, in_cache: Any) -> Any:
    """Run `backbone(x, in_cache)` and intercept pre-projection FSMN states."""
    captured: list[Any] = []
    hook = None
    # FSMN ends with out_linear1 -> out_linear2 (vocab projection); read input
    out_linear2 = getattr(backbone, "out_linear2", None)
    if out_linear2 is not None and hasattr(out_linear2, "register_forward_hook"):
        def _cap(_m: Any, inp: Any, _out: Any) -> None:
            ten = _unwrap_first_tensor(inp)
            captured.append(ten.detach() if hasattr(ten, "detach") else ten)

        hook = out_linear2.register_forward_hook(_cap)
    try:
        backbone_out, _ = backbone(x, in_cache)
    finally:
        if hook is not None:
            hook.remove()
    return captured[0] if captured else backbone_out


class WeKWSFeatureExtractor:
    """Extract `[T, D]` trajectories from a WeKWS `KWSModel` (`input`/`backbone`)."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path | None = None,
        stage: str = "backbone",
        device: str = "cpu",
    ) -> None:
        if stage not in ("input", "backbone"):
            raise ValueError("stage must be 'input' or 'backbone'")

        import torch
        import torchaudio
        import yaml

        cfg_path = Path(config_path)
        _ensure_wekws_on_path(cfg_path)
        from wekws.model.kws_model import init_model

        self._torch = torch
        self._torchaudio = torchaudio
        self.stage = stage
        self.device = torch.device(device)

        with cfg_path.open("r", encoding="utf-8") as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)

        dataset_conf = configs.get("dataset_conf", {})
        resample_conf = dataset_conf.get("resample_conf", {})
        self.sample_rate = int(resample_conf.get("resample_rate", 16000))
        feature_ext_conf = dataset_conf.get("feature_extraction_conf") or {}
        self.feats_type = str(
            dataset_conf.get("feats_type")
            or feature_ext_conf.get("feature_type")
            or "fbank"
        )
        feats_conf = dict(
            dataset_conf.get(f"{self.feats_type}_conf")
            or feature_ext_conf
            or {}
        )
        self.num_mel_bins = int(feats_conf.get("num_mel_bins", 40))
        self.num_ceps = int(feats_conf.get("num_ceps", self.num_mel_bins))
        self.frame_shift_ms = float(feats_conf.get("frame_shift", 10.0))
        self.frame_length_ms = float(feats_conf.get("frame_length", 25.0))
        self.context_expansion = bool(
            dataset_conf.get("context_expansion", False)
        )
        ctx_conf = dataset_conf.get("context_expansion_conf", {})
        self.ctx_left = int(ctx_conf.get("left", 0))
        self.ctx_right = int(ctx_conf.get("right", 0))
        self.frame_skip = int(dataset_conf.get("frame_skip", 1))
        self.frame_hop_sec = (
            (self.frame_shift_ms / 1000.0) * max(1, self.frame_skip)
        )

        model_conf = dict(configs["model"])
        base_dim = (
            self.num_ceps if self.feats_type == "mfcc" else self.num_mel_bins
        )
        if self.context_expansion:
            base_dim *= 1 + self.ctx_left + self.ctx_right
        model_conf.setdefault("input_dim", base_dim)

        state_dict: dict[str, Any] | None = None
        if checkpoint_path is not None:
            raw_ckpt = torch.load(str(checkpoint_path), map_location="cpu")
            state_dict = (
                raw_ckpt.get("state_dict", raw_ckpt)
                if isinstance(raw_ckpt, dict)
                else raw_ckpt
            )
            if "output_dim" not in model_conf:
                model_conf["output_dim"] = self._infer_output_dim(state_dict)
        else:
            model_conf.setdefault("output_dim", 2)

        cmvn_conf = model_conf.get("cmvn")
        if isinstance(cmvn_conf, dict) and cmvn_conf.get("cmvn_file"):
            cmvn_file = Path(cmvn_conf["cmvn_file"])
            if not cmvn_file.exists():
                sibling = cfg_path.parent / cmvn_file.name
                if sibling.exists():
                    model_conf["cmvn"] = dict(
                        cmvn_conf, cmvn_file=str(sibling)
                    )
                else:
                    model_conf["cmvn"] = None

        self.model = init_model(model_conf)
        if state_dict is not None:
            self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.feature_dim = (
            int(model_conf["input_dim"])
            if stage == "input"
            else _resolve_backbone_feature_dim(self.model)
        )

    @staticmethod
    def _infer_output_dim(state_dict: dict[str, Any]) -> int:
        for needle in ("classifier", "out_linear2"):
            candidates = [
                v
                for k, v in state_dict.items()
                if needle in k and k.endswith(".bias")
            ]
            if candidates:
                return int(candidates[-1].shape[0])
        weights = [
            v
            for k, v in state_dict.items()
            if "out_linear2" in k and k.endswith(".weight")
        ]
        if weights:
            return int(weights[-1].shape[0])
        return 2

    def _apply_context_and_skip(self, feat: Any) -> Any:
        if self.context_expansion and (self.ctx_left > 0 or self.ctx_right > 0):
            padded = self._torch.nn.functional.pad(
                feat.unsqueeze(0),
                (0, 0, self.ctx_left, self.ctx_right),
                mode="replicate",
            ).squeeze(0)
            slices = [
                padded[i : i + feat.size(0)]
                for i in range(1 + self.ctx_left + self.ctx_right)
            ]
            feat = self._torch.cat(slices, dim=-1)
        if self.frame_skip > 1:
            feat = feat[:: self.frame_skip]
        return feat

    def extract_waveform(
        self, waveform: Any, sample_rate: int | None = None
    ) -> np.ndarray:
        """Compute `[T, D]` trajectory from a mono tensor or 1D numpy array."""
        torch = self._torch
        kaldi = self._torchaudio.compliance.kaldi
        if isinstance(waveform, np.ndarray):
            wav = torch.from_numpy(waveform).float()
        else:
            wav = waveform.float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sample_rate is not None and int(sample_rate) != self.sample_rate:
            wav = self._torchaudio.functional.resample(
                wav, int(sample_rate), self.sample_rate
            )

        wav_scaled = wav * float(1 << 15)
        if self.feats_type == "mfcc":
            mat = kaldi.mfcc(
                wav_scaled,
                num_ceps=self.num_ceps,
                num_mel_bins=self.num_mel_bins,
                frame_length=self.frame_length_ms,
                frame_shift=self.frame_shift_ms,
                dither=0.0,
                energy_floor=0.0,
                sample_frequency=self.sample_rate,
            )
        else:
            mat = kaldi.fbank(
                wav_scaled,
                num_mel_bins=self.num_mel_bins,
                frame_length=self.frame_length_ms,
                frame_shift=self.frame_shift_ms,
                dither=0.0,
                energy_floor=0.0,
                sample_frequency=self.sample_rate,
            )

        mat = self._apply_context_and_skip(mat)
        x = mat.unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.model.global_cmvn is not None:
                x = self.model.global_cmvn(x)
            if self.stage == "input":
                return x.squeeze(0).cpu().numpy().astype(np.float64)
            x = self.model.preprocessing(x)
            in_cache = torch.zeros(
                0, 0, 0, dtype=torch.float, device=self.device
            )
            hidden = _run_backbone_hidden(self.model.backbone, x, in_cache)
            return hidden.squeeze(0).cpu().numpy().astype(np.float64)

    def extract_wav(
        self, wav_path: str | Path, speed_factor: float = 1.0
    ) -> np.ndarray:
        """Load WAV, optionally warp speaking rate, and extract `[T, D]`."""
        wav, sr = self._torchaudio.load(str(wav_path))
        if int(sr) != self.sample_rate:
            wav = self._torchaudio.functional.resample(
                wav, int(sr), self.sample_rate
            )
            sr = self.sample_rate
        if abs(float(speed_factor) - 1.0) > 1e-3:
            if hasattr(self._torchaudio.functional, "speed"):
                wav, _ = self._torchaudio.functional.speed(
                    wav, orig_freq=sr, factor=float(speed_factor)
                )
            else:
                target_len = max(
                    400, int(round(wav.size(-1) / float(speed_factor)))
                )
                wav = self._torch.nn.functional.interpolate(
                    wav.unsqueeze(0),
                    size=target_len,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0)
        return self.extract_waveform(wav, sample_rate=sr)
