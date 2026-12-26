"""Player appearance re-identification (OSNet x1.0) and segment-level sidecar storage.

Why this exists alongside torso kit color:
Torso kit descriptors separate teams cleanly, but they cannot separate two teammates wearing the same shirt.
Measured on real 2026-10-17 match footage (pixel-exact 1920-wide crops, simultaneous same-team distractors):

* ``color_torso_lab_hsv``: AUC 0.826, Rank-1 54.4% (3.0 s gap); Rank 84/158 and 64/96 on verified 56 s breaks
* ``yolo26n-reid.onnx``:   AUC 0.903, Rank-1 70.8% (3.0 s gap)
* ``dinov2_small``:        AUC 0.909, Rank-1 73.2% (3.0 s gap)
* ``osnet_x1_0_msmt17``:   AUC 0.924, Rank-1 78.6% (3.0 s gap); Rank 6/158 and 6/96 on 56 s breaks
* ``osnet_x1_0_soccernet``: AUC 0.917, Rank-1 85.9% (3.0 s gap); Rank 3/158 and 3/96 on 56 s breaks
* ``osnet_x1_0_sportsmot``: AUC 0.943, Rank-1 86.5% (3.0 s gap; 0.985 on >= 100 px crops);
                            Rank 1/158 (sim 0.931) and 2/96 (sim 0.864) on verified 56 s breaks

OSNet x1.0 is ~8.5 MB, pure PyTorch (no torchreid/boxmot dependency), and runs at ~260 crops/s on a Quadro P2200.

Sidecar layout (``<segment_dir>/reid.npz``)::

    det_row     (K,)      int32   index into the Stage A segment's detections (invariant to calibration refits)
    det_frame   (K,)      int32   global Stage A frame index of each embedded crop
    emb         (K, 512)  float16 L2-normalized appearance embeddings
    meta_json   scalar    str     model name, weights, decode width, total_frames, num_detections

Because embeddings are keyed by Stage A ``det_row`` (``PitchDetections.det_index``), refitting the pitch
calibration or re-running Stage B reuses the sidecar without touching video again.

Architecture adapted from KaiyangZhou/deep-person-reid (MIT) and Roboflow re-ID (Apache-2.0).
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REID_FILE = "reid.npz"
DEFAULT_MODEL = "osnet_x1_0_sportsmot"
EMBEDDING_DIM = 512
INPUT_SIZE = (256, 128)  # (height, width)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

REPO_ROOT = Path(__file__).resolve().parents[3]
REID_MODELS_DIR = REPO_ROOT / "data" / "models" / "reid"

_TRACKING_ENCODERS_URL = (
    "https://storage.googleapis.com/com-roboflow-marketing/trackers/trackers_reid_finetuned_encoders"
)
PRETRAINED_MODELS: dict[str, dict[str, str]] = {
    "osnet_x1_0_sportsmot": {
        "filename": "osnet_x1_0_sportsmot.safetensors",
        "url": f"{_TRACKING_ENCODERS_URL}/reid_sportsmot_osnet_x1_0/weights.safetensors",
    },
    "osnet_x1_0_soccernet": {
        "filename": "osnet_x1_0_soccernet.safetensors",
        "url": f"{_TRACKING_ENCODERS_URL}/reid_soccernet_osnet_x1_0/weights.safetensors",
    },
}


# ---------------------------------------------------------------------------
# Pure-PyTorch OSNet x1.0 (inference-oriented, zero extra dependencies)
# ---------------------------------------------------------------------------


def _build_osnet_x1_0():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvLayer(nn.Module):
        def __init__(self, in_c: int, out_c: int, k: int, s: int = 1, p: int = 0, groups: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False, groups=groups)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x))

    class LightConv3x3(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False, groups=out_c)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        def __init__(self, in_c: int, reduction: int = 16) -> None:
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            mid_c = in_c // reduction
            self.fc1 = nn.Conv2d(in_c, mid_c, 1, bias=True)
            self.fc2 = nn.Conv2d(mid_c, in_c, 1, bias=True)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = F.relu(self.fc1(self.global_avgpool(x)), inplace=True)
            return x * self.gate_activation(self.fc2(w))

    class OSBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int, bottleneck_reduction: int = 4) -> None:
            super().__init__()
            mid_c = out_c // bottleneck_reduction
            self.conv1 = Conv1x1(in_c, mid_c)
            self.conv2a = LightConv3x3(mid_c, mid_c)
            self.conv2b = nn.Sequential(LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c))
            self.conv2c = nn.Sequential(
                LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c), LightConv3x3(mid_c, mid_c)
            )
            self.conv2d = nn.Sequential(
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
                LightConv3x3(mid_c, mid_c),
            )
            self.gate = ChannelGate(mid_c)
            self.conv3 = Conv1x1Linear(mid_c, out_c)
            self.downsample = Conv1x1Linear(in_c, out_c) if in_c != out_c else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x if self.downsample is None else self.downsample(x)
            x1 = self.conv1(x)
            x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
            return F.relu(identity + self.conv3(x2), inplace=True)

    class OSNet(nn.Module):
        def __init__(self, feature_dim: int = EMBEDDING_DIM) -> None:
            super().__init__()
            channels = [64, 256, 384, 512]
            self.conv1 = ConvLayer(3, channels[0], 7, s=2, p=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = nn.Sequential(
                OSBlock(channels[0], channels[1]),
                OSBlock(channels[1], channels[1]),
                nn.Sequential(Conv1x1(channels[1], channels[1]), nn.AvgPool2d(2, stride=2)),
            )
            self.conv3 = nn.Sequential(
                OSBlock(channels[1], channels[2]),
                OSBlock(channels[2], channels[2]),
                nn.Sequential(Conv1x1(channels[2], channels[2]), nn.AvgPool2d(2, stride=2)),
            )
            self.conv4 = nn.Sequential(
                OSBlock(channels[2], channels[3]),
                OSBlock(channels[3], channels[3]),
            )
            self.conv5 = Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channels[3], feature_dim),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.maxpool(self.conv1(x))
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            v = self.global_avgpool(x).view(x.size(0), -1)
            return self.fc(v)

    return OSNet()


def resolve_reid_weights(model: str = DEFAULT_MODEL, weights: str | Path | None = None) -> Path:
    """Return a local weights path, downloading the named pretrained OSNet checkpoint on first use."""
    if weights is not None:
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"ReID weights not found: {path}")
        return path
    spec = PRETRAINED_MODELS.get(model)
    if spec is None:
        known = ", ".join(sorted(PRETRAINED_MODELS))
        raise ValueError(f"unknown ReID model {model!r}; expected one of: {known} (or pass --weights)")
    target = REID_MODELS_DIR / spec["filename"]
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    REID_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    urllib.request.urlretrieve(spec["url"], tmp)
    os.replace(tmp, target)
    return target


class ReIDEncoder:
    """Batched OSNet x1.0 appearance encoder returning L2-normalized 512-d float32 embeddings."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        weights: str | Path | None = None,
        device: str = "cuda",
        hflip: bool = False,
        batch_size: int = 64,
    ) -> None:
        import torch
        from safetensors.torch import load_file

        self.model_name = model
        self.weights_path = resolve_reid_weights(model, weights)
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.hflip = bool(hflip)
        self.batch_size = max(1, int(batch_size))

        net = _build_osnet_x1_0()
        if self.weights_path.suffix == ".safetensors":
            state = load_file(str(self.weights_path))
        else:
            raw = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
            state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
            state = {k.removeprefix("module."): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        net.load_state_dict(state, strict=False)
        self._net = net.to(self.device).eval()
        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def encode(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Embed a list of BGR player crops into an ``(N, 512)`` L2-normalized float32 array."""
        import torch

        if not crops_bgr:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        h, w = INPUT_SIZE
        resized = [
            cv2.resize(crop[:, :, ::-1], (w, h), interpolation=cv2.INTER_LINEAR)
            for crop in crops_bgr
        ]
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(resized), self.batch_size):
                batch = np.stack(resized[start : start + self.batch_size])
                x = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).float()
                x = (x.to(self.device) / 255.0 - self._mean) / self._std
                y = torch.nn.functional.normalize(self._net(x), dim=1)
                if self.hflip:
                    yf = torch.nn.functional.normalize(self._net(torch.flip(x, dims=[3])), dim=1)
                    y = torch.nn.functional.normalize(y + yf, dim=1)
                outs.append(y.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Segment sidecar persistence and prototype lookup
# ---------------------------------------------------------------------------


@dataclass
class ReIDStore:
    """Sparse per-detection ReID embeddings for a Stage A segment, keyed by ``det_row``."""

    det_row: np.ndarray  # (K,) int32, sorted ascending
    emb: np.ndarray  # (K, D) float32 or float16, L2-normalized rows
    meta: dict

    def __post_init__(self) -> None:
        self.det_row = np.asarray(self.det_row, dtype=np.int32)
        self.emb = np.asarray(self.emb, dtype=np.float32)
        if len(self.det_row) > 1 and np.any(self.det_row[:-1] > self.det_row[1:]):
            order = np.argsort(self.det_row, kind="stable")
            self.det_row = self.det_row[order]
            self.emb = self.emb[order]

    def __len__(self) -> int:
        return int(len(self.det_row))

    def prototype_for_det_rows(
        self, det_rows: np.ndarray, *, edge: str | None = None, max_crops: int = 4
    ) -> np.ndarray | None:
        """L2-normalized appearance prototype over embedded crops in ``det_rows``, or ``None``.

        ``det_rows`` should be ordered chronologically when ``edge`` is ``"head"`` or ``"tail"`` so only the
        first or last ``max_crops`` embedded detections are averaged. Using endpoint crops prevents long merged
        chains from smearing unrelated observations into a generic centroid.
        """
        if len(self.det_row) == 0 or len(det_rows) == 0:
            return None
        query = np.asarray(det_rows, dtype=np.int32)
        idx = np.searchsorted(self.det_row, query)
        valid = idx < len(self.det_row)
        hits = idx[valid]
        matched = hits[self.det_row[hits] == query[valid]]
        if len(matched) == 0:
            return None
        if edge == "head" and len(matched) > max_crops:
            matched = matched[:max_crops]
        elif edge == "tail" and len(matched) > max_crops:
            matched = matched[-max_crops:]
        proto = self.emb[matched].mean(axis=0)
        norm = float(np.linalg.norm(proto))
        if norm < 1e-8 or not np.isfinite(norm):
            return None
        return (proto / norm).astype(np.float32, copy=False)


def prototype_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance ``1 - dot(a, b)`` in ``[0, 2]`` between two L2-normalized prototypes."""
    return float(1.0 - np.clip(float(np.dot(a, b)), -1.0, 1.0))


def save_reid_sidecar(
    segment_dir: str | Path,
    det_row: np.ndarray,
    det_frame: np.ndarray,
    emb: np.ndarray,
    meta: dict,
) -> Path:
    """Atomically write ``<segment_dir>/reid.npz``."""
    target = Path(segment_dir) / REID_FILE
    order = np.argsort(det_row, kind="stable")
    det_row_sorted = np.asarray(det_row[order], dtype=np.int32)
    det_frame_sorted = np.asarray(det_frame[order], dtype=np.int32)
    emb_f16 = np.asarray(emb[order], dtype=np.float16)
    tmp = target.with_name(target.name + ".tmp.npz")
    np.savez(
        tmp,
        det_row=det_row_sorted,
        det_frame=det_frame_sorted,
        emb=emb_f16,
        meta_json=np.asarray(json.dumps(meta)),
    )
    os.replace(tmp, target)
    return target


def load_reid_sidecar(
    segment_dir: str | Path,
    *,
    expected_detections: int | None = None,
) -> ReIDStore | None:
    """Load ``<segment_dir>/reid.npz`` when present and compatible with the segment, else ``None``."""
    path = Path(segment_dir) / REID_FILE
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item())) if "meta_json" in data.files else {}
            if expected_detections is not None:
                stored = meta.get("num_detections")
                if stored is not None and int(stored) != int(expected_detections):
                    return None
            return ReIDStore(det_row=data["det_row"], emb=data["emb"], meta=meta)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
