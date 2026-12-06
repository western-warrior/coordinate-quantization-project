#!/usr/bin/env python3
"""
MPI Sintel coordinate-precision robustness experiment.

Compares three depth-perception pipelines under coordinate quantization:
  1) DELAUNAY: ORB temporal correspondences -> calibrated camera triangulation
     -> Delaunay (piecewise-linear) interpolation.
  2) LUCAS_KANADE: Shi-Tomasi points -> pyramidal Lucas-Kanade tracks ->
     calibrated camera triangulation -> inverse-distance interpolation.
  3) KNN: scene-disjoint supervised K-nearest-neighbor metric-depth regressor
     trained on Sintel GT depth at full coordinate precision, then evaluated with
     coordinates snapped to the requested grid. A built-in ablation evaluates
     k in {2, 4, 8, 16, 32} by default.

Ground truth is ALWAYS Sintel's provided .dpt depth for evaluation. KNN may use
.dpt only in training scenes/folds; evaluation scenes are held out by scene.
Delaunay/LK never use test-frame GT to construct predictions.

Coordinate quantization q:
  q = 0: no coordinate quantization (subpixel coordinates retained where present)
  q >= 1: x,y coordinates are rounded to the nearest q-pixel grid location.

Default project layout (script can sit at project root):
  <project>/
    sintel_quantization_experiment.py
    Sintel/training/albedo/
    Sintel/training/camdata_left/
    Sintel/training/clean/
    Sintel/training/depth/
    Sintel/training/depth_viz/
    Sintel/training/final/

Each invocation creates:
  <project>/sintel_quant_run_YYYYMMDD_HHMMSS[_suffix]/
    config.json
    methodology.md
    requirements.txt
    aggregate/*.csv
    figures/*.png
    videos/<scene>/<pass>/*.csv

Install dependencies:
  pip install numpy pandas scipy scikit-learn opencv-python torch matplotlib tqdm

Typical run:
  python sintel_quantization_experiment.py

Explicit root/pass example:
  python sintel_quantization_experiment.py --sintel-root ./Sintel --passes clean final

Quick smoke test:
  python sintel_quantization_experiment.py --passes clean --max-scenes 4 \
      --max-frames-per-scene 5 --eval-pixels 1000 --ordinal-pairs 3000 \
      --knn-train-per-scene 500

Notes:
- The primary paper figure is figures/ordinal_accuracy_vs_coordinate_precision.png.
- "Processed KB/frame" is an implementation-level logical array-payload estimate,
  not hardware memory bandwidth. See methodology.md generated with each run.
- Churn is reported in two forms:
    (a) quantization churn: |inverse-depth(q) - inverse-depth(q=0)|,
    (b) temporal churn: |inverse-depth(t) - inverse-depth(t-1)|,
  each correlated (Spearman) with Sintel GT inverse depth. Quantization churn is
  the primary churn statistic for the coordinate-precision hypothesis.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy
    from scipy.spatial import Delaunay, QhullError, cKDTree
    from scipy.stats import spearmanr
    import sklearn
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
except ImportError as e:
    raise SystemExit(
        f"Missing dependency: {e}.\nInstall with:\n"
        "  pip install numpy pandas scipy scikit-learn opencv-python torch matplotlib tqdm"
    )


TAG_FLOAT = 202021.25
KNN_K_VALUES = (2, 4, 8, 16, 32)
METHODS = ("DELAUNAY", "LUCAS_KANADE") + tuple(f"KNN_K{k}" for k in KNN_K_VALUES)
DEFAULT_QUANT = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
EPS = 1e-8


def pretty_method(method: str) -> str:
    if method.startswith("KNN_K"):
        return f"KNN (k={method.split('KNN_K', 1)[1]})"
    return method.replace("_", " ")


def knn_k_from_method(method: str) -> Optional[int]:
    if method.startswith("KNN_K"):
        try:
            return int(method.split("KNN_K", 1)[1])
        except ValueError:
            return None
    return None


def ordered_methods(methods: Iterable[str]) -> List[str]:
    present = set(map(str, methods))
    base = [m for m in ("DELAUNAY", "LUCAS_KANADE") if m in present]
    knn = sorted((m for m in present if m.startswith("KNN_K")),
                 key=lambda m: knn_k_from_method(m) or 10**9)
    other = sorted(present - set(base) - set(knn))
    return base + knn + other


@dataclass(frozen=True)
class FrameRecord:
    scene: str
    stem: str
    depth: Path
    cam: Path
    clean: Optional[Path]
    final: Optional[Path]
    albedo: Optional[Path]


@dataclass
class MethodOutput:
    pred_depth: np.ndarray
    support_count: int
    processed_bytes: int
    aux_count: int = 0


@dataclass
class BaseCorrespondences:
    orb_p1: np.ndarray
    orb_p2: np.ndarray
    orb_descriptor_bytes: int
    lk_p1: np.ndarray
    lk_p2: np.ndarray
    lk_track_bytes: int


class StreamingGzipCSV:
    """Append rows to a .csv.gz without holding them all in memory."""

    def __init__(self, path: Path, fieldnames: Sequence[str]):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self.fh = gzip.open(path, "wt", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=self.fieldnames, extrasaction="ignore")
        self.writer.writeheader()

    def writerows(self, rows: Iterable[dict]):
        self.writer.writerows(rows)

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare Delaunay, Lucas-Kanade, and KNN depth perception under coordinate quantization on MPI Sintel."
    )
    script_root = Path(__file__).resolve().parent
    p.add_argument("--sintel-root", type=Path, default=script_root / "Sintel",
                   help="Path to Sintel root or Sintel/training (default: ./Sintel next to script).")
    p.add_argument("--output-root", type=Path, default=script_root,
                   help="Project root where a new run folder is created (default: script directory).")
    p.add_argument("--passes", nargs="+", choices=["clean", "final"], default=["clean", "final"],
                   help="Image render passes to evaluate. Default: clean final.")
    p.add_argument("--quantization", nargs="+", type=int, default=list(DEFAULT_QUANT),
                   help="Coordinate grid sizes in pixels. Must include 0. Default: 0 1 2 4 8 16 32 64 128 256.")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto", help="Torch device for image feature extraction: auto/cpu/cuda/mps.")

    # Evaluation density / GT protocol.
    p.add_argument("--eval-pixels", type=int, default=6000,
                   help="Approximately uniform GT evaluation pixels per frame.")
    p.add_argument("--ordinal-pairs", type=int, default=20000,
                   help="Random GT pixel pairs per frame for ordinal accuracy.")
    p.add_argument("--ordinal-tie-rel", type=float, default=0.02,
                   help="Relative depth difference <= this is an ordinal tie. Default 0.02 (2%%).")
    p.add_argument("--min-depth-m", type=float, default=1e-3)
    p.add_argument("--max-depth-m", type=float, default=1000.0,
                   help="Evaluation/training depth cap. Increase if your analysis needs farther Sintel pixels.")

    # Sparse temporal geometry.
    p.add_argument("--max-features", type=int, default=2500)
    p.add_argument("--orb-ratio", type=float, default=0.75)
    p.add_argument("--lk-fb-threshold", type=float, default=1.5,
                   help="Forward-backward LK consistency threshold in pixels before coordinate quantization.")
    p.add_argument("--max-reprojection-error", type=float, default=3.0,
                   help="Triangulation reprojection threshold in pixels, measured after coordinate quantization.")
    p.add_argument("--idw-neighbors", type=int, default=4)

    # KNN model / scene-disjoint folds.
    p.add_argument("--knn-folds", type=int, default=5,
                   help="Scene-disjoint cross-validation folds; each scene is evaluated once.")
    p.add_argument("--knn-neighbors", nargs="+", type=int, default=list(KNN_K_VALUES),
                   help="K values for the KNN ablation. Default: 2 4 8 16 32.")
    p.add_argument("--knn-train-per-scene", type=int, default=2500,
                   help="Approximate GT training pixels sampled from each training scene per fold/pass.")
    p.add_argument("--knn-train-frames-per-scene", type=int, default=8,
                   help="Number of evenly spaced frames used to obtain KNN training pixels from each training scene.")

    # Outputs / debug controls.
    p.add_argument("--csv-pixel-samples-per-frame", type=int, default=250,
                   help="Per method/q/frame pixel prediction rows saved to compressed CSV. 0 disables.")
    p.add_argument("--max-scenes", type=int, default=0,
                   help="Debug cap; 0 means all scenes.")
    p.add_argument("--max-frames-per-scene", type=int, default=0,
                   help="Debug cap; 0 means all frames.")
    p.add_argument("--no-progress", action="store_true")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_training_root(root: Path) -> Path:
    root = root.expanduser().resolve()
    if (root / "training").is_dir():
        return root / "training"
    if (root / "depth").is_dir() and (root / "camdata_left").is_dir():
        return root
    raise FileNotFoundError(
        f"Could not find Sintel training folders under {root}. Expected either "
        f"{root/'training'/'depth'} or {root/'depth'}."
    )


def create_run_dir(output_root: Path) -> Path:
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_root / f"sintel_quant_run_{stamp}"
    run = base
    i = 1
    while run.exists():
        run = output_root / f"{base.name}_{i:02d}"
        i += 1
    (run / "aggregate").mkdir(parents=True)
    (run / "figures").mkdir(parents=True)
    (run / "videos").mkdir(parents=True)
    return run


def discover_dataset(training: Path, passes: Sequence[str], max_scenes: int = 0,
                     max_frames_per_scene: int = 0) -> Dict[str, List[FrameRecord]]:
    depth_root = training / "depth"
    cam_root = training / "camdata_left"
    clean_root = training / "clean"
    final_root = training / "final"
    albedo_root = training / "albedo"
    if not depth_root.is_dir() or not cam_root.is_dir():
        raise FileNotFoundError("Required depth/ and camdata_left/ folders were not found.")
    for ps in passes:
        if not (training / ps).is_dir():
            raise FileNotFoundError(f"Requested pass '{ps}' is missing: {training/ps}")

    scenes = sorted(p.name for p in depth_root.iterdir() if p.is_dir())
    if max_scenes > 0:
        scenes = scenes[:max_scenes]
    out: Dict[str, List[FrameRecord]] = {}

    for scene in scenes:
        depth_files = {p.stem: p for p in sorted((depth_root / scene).glob("*.dpt"))}
        cam_files = {p.stem: p for p in sorted((cam_root / scene).glob("*.cam"))}
        clean_files = {p.stem: p for p in sorted((clean_root / scene).glob("*.png"))} if (clean_root / scene).is_dir() else {}
        final_files = {p.stem: p for p in sorted((final_root / scene).glob("*.png"))} if (final_root / scene).is_dir() else {}
        albedo_files = {p.stem: p for p in sorted((albedo_root / scene).glob("*.png"))} if (albedo_root / scene).is_dir() else {}

        stems = sorted(set(depth_files) & set(cam_files))
        stems = [s for s in stems if all(s in (clean_files if ps == "clean" else final_files) for ps in passes)]
        if max_frames_per_scene > 0:
            stems = stems[:max_frames_per_scene]
        if len(stems) < 2:
            warnings.warn(f"Skipping scene {scene}: fewer than 2 aligned frames.")
            continue

        out[scene] = [
            FrameRecord(
                scene=scene,
                stem=s,
                depth=depth_files[s],
                cam=cam_files[s],
                clean=clean_files.get(s),
                final=final_files.get(s),
                albedo=albedo_files.get(s),
            )
            for s in stems
        ]

    if len(out) < 2:
        raise RuntimeError("Need at least two valid scenes for scene-disjoint KNN evaluation.")
    return out


def image_path(rec: FrameRecord, pass_name: str) -> Path:
    p = rec.clean if pass_name == "clean" else rec.final
    if p is None:
        raise FileNotFoundError(f"Missing {pass_name} image for {rec.scene}/{rec.stem}")
    return p


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_depth(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        check = np.fromfile(f, dtype=np.float32, count=1)
        if len(check) != 1 or not np.isclose(float(check[0]), TAG_FLOAT):
            raise ValueError(f"Bad Sintel depth tag in {path}: {check}")
        width = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        height = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        depth = np.fromfile(f, dtype=np.float32, count=width * height)
    if depth.size != width * height:
        raise ValueError(f"Depth payload size mismatch in {path}")
    return depth.reshape(height, width)


def read_cam(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        check = np.fromfile(f, dtype=np.float32, count=1)
        if len(check) != 1 or not np.isclose(float(check[0]), TAG_FLOAT):
            raise ValueError(f"Bad Sintel camera tag in {path}: {check}")
        K = np.fromfile(f, dtype=np.float64, count=9).reshape(3, 3)
        E = np.fromfile(f, dtype=np.float64, count=12).reshape(3, 4)
    return K, E


def valid_depth_mask(d: np.ndarray, min_d: float, max_d: float) -> np.ndarray:
    return np.isfinite(d) & (d >= min_d) & (d <= max_d)


def quantize_xy(xy: np.ndarray, q: int, width: int, height: int) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    if q <= 0:
        out = xy.copy()
    else:
        out = np.round(xy / float(q)) * float(q)
    out[:, 0] = np.clip(out[:, 0], 0, width - 1)
    out[:, 1] = np.clip(out[:, 1], 0, height - 1)
    return out.astype(np.float32, copy=False)


def make_eval_coords(height: int, width: int, target: int) -> np.ndarray:
    target = max(16, target)
    aspect = width / max(height, 1)
    ny = max(4, int(round(math.sqrt(target / max(aspect, EPS)))))
    nx = max(4, int(round(target / ny)))
    xs = np.linspace(0, width - 1, nx).round().astype(np.int32)
    ys = np.linspace(0, height - 1, ny).round().astype(np.int32)
    xx, yy = np.meshgrid(xs, ys)
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    coords = np.unique(coords.astype(np.int32), axis=0).astype(np.float32)
    return coords


def sample_array_at_xy(arr: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    xi = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, w - 1)
    yi = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, h - 1)
    return arr[yi, xi]


def torch_feature_map(rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """Dense 10D appearance/coordinate feature map for the KNN baseline."""
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 8.0
    kl = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=device, dtype=torch.float32).view(1, 1, 3, 3)
    with torch.inference_mode():
        gx = F.conv2d(gray, kx, padding=1)
        gy = F.conv2d(gray, ky, padding=1)
        gm = torch.sqrt(gx * gx + gy * gy + 1e-12)
        lap = F.conv2d(gray, kl, padding=1)
        yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w).expand(1, 1, h, w)
        feat = torch.cat([xx, yy, r, g, b, gray, gx, gy, gm, lap], dim=1)
        out = feat.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float32)
    return out


def feature_rows(feature_map: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h, w, _ = feature_map.shape
    xi = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, w - 1)
    yi = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, h - 1)
    return feature_map[yi, xi, :]


def get_base_correspondences(rgb1: np.ndarray, rgb2: np.ndarray, args: argparse.Namespace) -> BaseCorrespondences:
    gray1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2GRAY)

    # ORB matching for Delaunay branch.
    orb = cv2.ORB_create(nfeatures=args.max_features, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    orb_p1, orb_p2 = [], []
    descriptor_bytes = 0
    if des1 is not None:
        descriptor_bytes += des1.nbytes
    if des2 is not None:
        descriptor_bytes += des2.nbytes
    if des1 is not None and des2 is not None and len(kp1) >= 2 and len(kp2) >= 2:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        try:
            raw = matcher.knnMatch(des1, des2, k=2)
            for pair in raw:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < args.orb_ratio * n.distance:
                    orb_p1.append(kp1[m.queryIdx].pt)
                    orb_p2.append(kp2[m.trainIdx].pt)
        except cv2.error:
            pass
    orb_p1 = np.asarray(orb_p1, dtype=np.float32).reshape(-1, 2)
    orb_p2 = np.asarray(orb_p2, dtype=np.float32).reshape(-1, 2)

    # Forward-backward Lucas-Kanade tracking.
    corners = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=args.max_features,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=7,
        useHarrisDetector=False,
    )
    lk_p1 = np.empty((0, 2), dtype=np.float32)
    lk_p2 = np.empty((0, 2), dtype=np.float32)
    if corners is not None and len(corners) > 0:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        p2, st_f, _ = cv2.calcOpticalFlowPyrLK(
            gray1, gray2, corners, None, winSize=(21, 21), maxLevel=3, criteria=criteria
        )
        if p2 is not None and st_f is not None:
            p1_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                gray2, gray1, p2, None, winSize=(21, 21), maxLevel=3, criteria=criteria
            )
            if p1_back is not None and st_b is not None:
                a = corners.reshape(-1, 2)
                b = p2.reshape(-1, 2)
                back = p1_back.reshape(-1, 2)
                ok = (st_f.reshape(-1) > 0) & (st_b.reshape(-1) > 0)
                fb = np.linalg.norm(a - back, axis=1)
                ok &= np.isfinite(fb) & (fb <= args.lk_fb_threshold)
                lk_p1 = a[ok].astype(np.float32)
                lk_p2 = b[ok].astype(np.float32)
    lk_track_bytes = lk_p1.nbytes + lk_p2.nbytes
    return BaseCorrespondences(
        orb_p1=orb_p1,
        orb_p2=orb_p2,
        orb_descriptor_bytes=descriptor_bytes,
        lk_p1=lk_p1,
        lk_p2=lk_p2,
        lk_track_bytes=lk_track_bytes,
    )


def triangulate_depth(
    p1: np.ndarray,
    p2: np.ndarray,
    K1: np.ndarray,
    E1: np.ndarray,
    K2: np.ndarray,
    E2: np.ndarray,
    max_reproj: float,
    min_depth: float,
    max_depth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate world points and return (p1, z-depth in camera-1 coordinates)."""
    if len(p1) < 2:
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32)
    P1 = K1 @ E1
    P2 = K2 @ E2
    try:
        X4 = cv2.triangulatePoints(P1.astype(np.float64), P2.astype(np.float64),
                                   p1.T.astype(np.float64), p2.T.astype(np.float64))
    except cv2.error:
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32)
    w = X4[3]
    good = np.isfinite(X4).all(axis=0) & (np.abs(w) > 1e-10)
    if not np.any(good):
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32)
    X = np.full((len(p1), 3), np.nan, dtype=np.float64)
    X[good] = (X4[:3, good] / X4[3:4, good]).T
    Xh = np.column_stack([X, np.ones(len(X), dtype=np.float64)])
    cam1 = (E1 @ Xh.T).T
    cam2 = (E2 @ Xh.T).T
    z1 = cam1[:, 2]
    z2 = cam2[:, 2]

    def project(P: np.ndarray, Xh_: np.ndarray) -> np.ndarray:
        ph = (P @ Xh_.T).T
        xy = ph[:, :2] / np.maximum(np.abs(ph[:, 2:3]), EPS) * np.sign(ph[:, 2:3])
        return xy

    pr1 = project(P1, Xh)
    pr2 = project(P2, Xh)
    e1 = np.linalg.norm(pr1 - p1, axis=1)
    e2 = np.linalg.norm(pr2 - p2, axis=1)
    good &= np.isfinite(z1) & np.isfinite(z2) & (z1 >= min_depth) & (z1 <= max_depth) & (z2 > 0)
    good &= np.isfinite(e1) & np.isfinite(e2) & (e1 <= max_reproj) & (e2 <= max_reproj)
    return p1[good].astype(np.float32), z1[good].astype(np.float32)


def dedupe_support(points: np.ndarray, depths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, depths
    rounded = np.round(points, 4)
    uniq, inv = np.unique(rounded, axis=0, return_inverse=True)
    out_d = np.empty(len(uniq), dtype=np.float32)
    for i in range(len(uniq)):
        out_d[i] = float(np.median(depths[inv == i]))
    return uniq.astype(np.float32), out_d


def delaunay_interpolate(points: np.ndarray, depths: np.ndarray, query: np.ndarray) -> Tuple[np.ndarray, int]:
    points, depths = dedupe_support(points, depths)
    n = len(points)
    if n == 0:
        return np.full(len(query), np.nan, dtype=np.float32), 0
    if n < 3:
        tree = cKDTree(points)
        _, idx = tree.query(query, k=1)
        return depths[np.asarray(idx)].astype(np.float32), 0

    pred = np.full(len(query), np.nan, dtype=np.float64)
    triangle_count = 0
    try:
        tri = Delaunay(points, qhull_options="QJ")
        triangle_count = int(len(tri.simplices))
        simplex = tri.find_simplex(query)
        inside = simplex >= 0
        if np.any(inside):
            s = simplex[inside]
            T = tri.transform[s, :2]
            r = query[inside] - tri.transform[s, 2]
            bary12 = np.einsum("nij,nj->ni", T, r)
            bary = np.column_stack([bary12, 1.0 - bary12.sum(axis=1)])
            verts = tri.simplices[s]
            pred[inside] = np.sum(depths[verts] * bary, axis=1)
    except (QhullError, ValueError, FloatingPointError):
        pass

    missing = ~np.isfinite(pred) | (pred <= 0)
    if np.any(missing):
        tree = cKDTree(points)
        _, idx = tree.query(query[missing], k=1)
        pred[missing] = depths[np.asarray(idx)]
    return pred.astype(np.float32), triangle_count


def idw_interpolate(points: np.ndarray, depths: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    points, depths = dedupe_support(points, depths)
    n = len(points)
    if n == 0:
        return np.full(len(query), np.nan, dtype=np.float32)
    tree = cKDTree(points)
    kk = max(1, min(k, n))
    dist, idx = tree.query(query, k=kk)
    if kk == 1:
        return depths[np.asarray(idx)].astype(np.float32)
    dist = np.asarray(dist, dtype=np.float64)
    idx = np.asarray(idx)
    w = 1.0 / np.maximum(dist, 1e-3) ** 2
    exact = dist < 1e-7
    pred = np.sum(w * depths[idx], axis=1) / np.sum(w, axis=1)
    any_exact = exact.any(axis=1)
    if np.any(any_exact):
        rows = np.where(any_exact)[0]
        first_exact = exact[rows].argmax(axis=1)
        pred[rows] = depths[idx[rows, first_exact]]
    return pred.astype(np.float32)


def run_delaunay(
    base: BaseCorrespondences, q: int, shape: Tuple[int, int], K1: np.ndarray, E1: np.ndarray,
    K2: np.ndarray, E2: np.ndarray, query: np.ndarray, gray_pair_bytes: int,
    args: argparse.Namespace,
) -> MethodOutput:
    h, w = shape
    p1 = quantize_xy(base.orb_p1, q, w, h) if len(base.orb_p1) else base.orb_p1
    p2 = quantize_xy(base.orb_p2, q, w, h) if len(base.orb_p2) else base.orb_p2
    sp, sd = triangulate_depth(p1, p2, K1, E1, K2, E2, args.max_reprojection_error,
                               args.min_depth_m, args.max_depth_m)
    pred, triangles = delaunay_interpolate(sp, sd, query)
    processed = gray_pair_bytes + base.orb_descriptor_bytes + p1.nbytes + p2.nbytes + sp.nbytes + sd.nbytes
    processed += triangles * 3 * np.dtype(np.int32).itemsize
    return MethodOutput(pred, len(sp), processed, triangles)


def run_lk(
    base: BaseCorrespondences, q: int, shape: Tuple[int, int], K1: np.ndarray, E1: np.ndarray,
    K2: np.ndarray, E2: np.ndarray, query: np.ndarray, gray_pair_bytes: int,
    args: argparse.Namespace,
) -> MethodOutput:
    h, w = shape
    p1 = quantize_xy(base.lk_p1, q, w, h) if len(base.lk_p1) else base.lk_p1
    p2 = quantize_xy(base.lk_p2, q, w, h) if len(base.lk_p2) else base.lk_p2
    sp, sd = triangulate_depth(p1, p2, K1, E1, K2, E2, args.max_reprojection_error,
                               args.min_depth_m, args.max_depth_m)
    pred = idw_interpolate(sp, sd, query, args.idw_neighbors)
    processed = gray_pair_bytes + base.lk_track_bytes + p1.nbytes + p2.nbytes + sp.nbytes + sd.nbytes
    return MethodOutput(pred, len(sp), processed, args.idw_neighbors)


def build_knn_models(
    scene_records: Dict[str, List[FrameRecord]],
    train_scenes: Sequence[str],
    pass_name: str,
    device: torch.device,
    args: argparse.Namespace,
    fold_seed: int,
) -> Tuple[Dict[int, Pipeline], int]:
    rng = np.random.default_rng(fold_seed)
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    iterator = tqdm(train_scenes, desc=f"KNN train {pass_name}", leave=False, disable=args.no_progress)
    for scene in iterator:
        recs = scene_records[scene]
        n_frames = min(args.knn_train_frames_per_scene, len(recs))
        idxs = np.unique(np.linspace(0, len(recs) - 1, n_frames).round().astype(int))
        quota = max(1, int(math.ceil(args.knn_train_per_scene / max(len(idxs), 1))))
        scene_X, scene_y = [], []
        for fi in idxs:
            rec = recs[int(fi)]
            rgb = read_rgb(image_path(rec, pass_name))
            depth = read_depth(rec.depth)
            fmap = torch_feature_map(rgb, device)
            valid = np.flatnonzero(valid_depth_mask(depth, args.min_depth_m, args.max_depth_m).ravel())
            if len(valid) == 0:
                continue
            take = min(quota, len(valid))
            chosen = rng.choice(valid, size=take, replace=False)
            yy, xx = np.unravel_index(chosen, depth.shape)
            xy = np.column_stack([xx, yy]).astype(np.float32)
            feats = feature_rows(fmap, xy)
            vals = depth[yy, xx].astype(np.float32)
            scene_X.append(feats)
            scene_y.append(np.log(np.maximum(vals, args.min_depth_m)))
            del fmap
        if scene_X:
            sx = np.concatenate(scene_X, axis=0)
            sy = np.concatenate(scene_y, axis=0)
            if len(sx) > args.knn_train_per_scene:
                keep = rng.choice(len(sx), args.knn_train_per_scene, replace=False)
                sx, sy = sx[keep], sy[keep]
            X_parts.append(sx)
            y_parts.append(sy)

    if not X_parts:
        raise RuntimeError("No valid KNN training samples were found.")
    X = np.concatenate(X_parts, axis=0).astype(np.float32)
    y = np.concatenate(y_parts, axis=0).astype(np.float32)
    models: Dict[int, Pipeline] = {}
    for requested_k in args.knn_neighbors:
        effective_k = max(1, min(int(requested_k), len(X)))
        model = Pipeline([
            ("scale", StandardScaler()),
            ("knn", KNeighborsRegressor(
                n_neighbors=effective_k, weights="distance", algorithm="auto", n_jobs=-1
            )),
        ])
        model.fit(X, y)
        models[int(requested_k)] = model
    # Training arrays are shared conceptually by the ablation; report their logical payload once.
    model_bytes = X.nbytes + y.nbytes
    return models, model_bytes


def run_knn(model: Pipeline, fmap: np.ndarray, q: int, query: np.ndarray,
            rgb_bytes: int) -> MethodOutput:
    h, w, _ = fmap.shape
    qxy = quantize_xy(query, q, w, h)
    feats = feature_rows(fmap, qxy).astype(np.float32)
    logd = model.predict(feats)
    pred = np.exp(logd).astype(np.float32)
    processed = rgb_bytes + fmap.nbytes + qxy.nbytes + feats.nbytes + pred.nbytes
    return MethodOutput(pred, len(feats), processed, 0)


def ordinal_labels(a: np.ndarray, b: np.ndarray, tie_rel: float) -> np.ndarray:
    scale = np.maximum(np.minimum(np.abs(a), np.abs(b)), EPS)
    tie = np.abs(a - b) / scale <= tie_rel
    labels = np.where(a < b, -1, 1).astype(np.int8)
    labels[tie] = 0
    return labels


def generate_pairs(n: int, count: int, seed: int) -> np.ndarray:
    if n < 2 or count <= 0:
        return np.empty((0, 2), dtype=np.int32)
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, size=count, endpoint=False)
    b = rng.integers(0, n, size=count, endpoint=False)
    same = a == b
    while np.any(same):
        b[same] = rng.integers(0, n, size=int(same.sum()), endpoint=False)
        same = a == b
    return np.column_stack([a, b]).astype(np.int32)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3 or np.nanstd(x) < EPS or np.nanstd(y) < EPS:
        return float("nan"), int(len(x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(x, y).correlation
    return (float(r) if np.isfinite(r) else float("nan")), int(len(x))


def metric_row(
    scene: str,
    pass_name: str,
    frame: str,
    q: int,
    method: str,
    gt: np.ndarray,
    pred: np.ndarray,
    pairs: np.ndarray,
    tie_rel: float,
    support_count: int,
    processed_bytes: int,
    runtime_sec: float,
    aux_count: int,
    baseline_pred: Optional[np.ndarray] = None,
    prev_pred: Optional[np.ndarray] = None,
    prev_gt: Optional[np.ndarray] = None,
) -> dict:
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
    g = gt[valid].astype(np.float64)
    p = pred[valid].astype(np.float64)
    n = len(g)
    row = {
        "scene": scene, "pass": pass_name, "frame": frame,
        "quantization_px": q, "method": method,
        "n_depth": n, "eval_points": len(gt), "coverage": n / max(len(gt), 1),
        "support_count": int(support_count), "aux_count": int(aux_count),
        "processed_kb": processed_bytes / 1024.0,
        "runtime_sec": float(runtime_sec),
        "absrel_sum": 0.0, "sqerr_sum": 0.0, "logsqerr_sum": 0.0,
        "abserr_sum": 0.0, "delta1_count": 0, "delta2_count": 0, "delta3_count": 0,
        "depth_spearman": float("nan"), "depth_spearman_n": 0,
        "ord_total": 0, "ord_correct": 0,
        "ord_closer_total": 0, "ord_closer_correct": 0,
        "ord_tie_total": 0, "ord_tie_correct": 0,
        "ord_farther_total": 0, "ord_farther_correct": 0,
        "quant_churn_spearman_invgt": float("nan"), "quant_churn_n": 0,
        "quant_churn_mean": float("nan"),
        "temporal_churn_spearman_invgt": float("nan"), "temporal_churn_n": 0,
        "temporal_excess_churn_spearman_invgt": float("nan"),
        "temporal_churn_mean": float("nan"), "gt_temporal_churn_mean": float("nan"),
    }
    if n > 0:
        err = p - g
        row["absrel_sum"] = float(np.sum(np.abs(err) / np.maximum(g, EPS)))
        row["sqerr_sum"] = float(np.sum(err * err))
        row["logsqerr_sum"] = float(np.sum((np.log(np.maximum(p, EPS)) - np.log(np.maximum(g, EPS))) ** 2))
        row["abserr_sum"] = float(np.sum(np.abs(err)))
        ratio = np.maximum(p / np.maximum(g, EPS), g / np.maximum(p, EPS))
        row["delta1_count"] = int(np.sum(ratio < 1.25))
        row["delta2_count"] = int(np.sum(ratio < 1.25 ** 2))
        row["delta3_count"] = int(np.sum(ratio < 1.25 ** 3))
        row["depth_spearman"], row["depth_spearman_n"] = safe_spearman(p, g)

    # Ground-truth ordinal labels; predictions are only evaluated against these labels.
    if len(pairs) > 0:
        ia, ib = pairs[:, 0], pairs[:, 1]
        m = (ia < len(gt)) & (ib < len(gt))
        ia, ib = ia[m], ib[m]
        pv = np.isfinite(pred[ia]) & (pred[ia] > 0) & np.isfinite(pred[ib]) & (pred[ib] > 0)
        gv = np.isfinite(gt[ia]) & (gt[ia] > 0) & np.isfinite(gt[ib]) & (gt[ib] > 0)
        use = pv & gv
        if np.any(use):
            ia, ib = ia[use], ib[use]
            gl = ordinal_labels(gt[ia], gt[ib], tie_rel)
            pl = ordinal_labels(pred[ia], pred[ib], tie_rel)
            row["ord_total"] = int(len(gl))
            row["ord_correct"] = int(np.sum(gl == pl))
            for label, name in [(-1, "closer"), (0, "tie"), (1, "farther")]:
                lm = gl == label
                row[f"ord_{name}_total"] = int(np.sum(lm))
                row[f"ord_{name}_correct"] = int(np.sum(pl[lm] == label))

    inv_gt = 1.0 / np.maximum(gt.astype(np.float64), EPS)
    inv_pred = 1.0 / np.maximum(pred.astype(np.float64), EPS)

    # Primary churn for coordinate-precision hypothesis: deviation from q=0 prediction.
    if baseline_pred is not None:
        base_valid = np.isfinite(baseline_pred) & (baseline_pred > 0) & np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0)
        if np.any(base_valid):
            inv_base = 1.0 / np.maximum(baseline_pred[base_valid].astype(np.float64), EPS)
            qc = np.abs(inv_pred[base_valid] - inv_base)
            row["quant_churn_mean"] = float(np.mean(qc))
            row["quant_churn_spearman_invgt"], row["quant_churn_n"] = safe_spearman(qc, inv_gt[base_valid])

    # Secondary temporal churn diagnostic.
    if prev_pred is not None and prev_gt is not None:
        tm = (np.isfinite(prev_pred) & (prev_pred > 0) & np.isfinite(pred) & (pred > 0) &
              np.isfinite(prev_gt) & (prev_gt > 0) & np.isfinite(gt) & (gt > 0))
        if np.any(tm):
            inv_prev = 1.0 / np.maximum(prev_pred[tm].astype(np.float64), EPS)
            inv_gt_prev = 1.0 / np.maximum(prev_gt[tm].astype(np.float64), EPS)
            raw = np.abs(inv_pred[tm] - inv_prev)
            gt_raw = np.abs(inv_gt[tm] - inv_gt_prev)
            excess = np.abs(raw - gt_raw)
            row["temporal_churn_mean"] = float(np.mean(raw))
            row["gt_temporal_churn_mean"] = float(np.mean(gt_raw))
            row["temporal_churn_spearman_invgt"], row["temporal_churn_n"] = safe_spearman(raw, inv_gt[tm])
            row["temporal_excess_churn_spearman_invgt"], _ = safe_spearman(excess, inv_gt[tm])
    return row


def finalize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    n = out["n_depth"].replace(0, np.nan)
    out["abs_rel"] = out["absrel_sum"] / n
    out["rmse_m"] = np.sqrt(out["sqerr_sum"] / n)
    out["log_rmse"] = np.sqrt(out["logsqerr_sum"] / n)
    out["mae_m"] = out["abserr_sum"] / n
    out["delta1"] = out["delta1_count"] / n
    out["delta2"] = out["delta2_count"] / n
    out["delta3"] = out["delta3_count"] / n
    ot = out["ord_total"].replace(0, np.nan)
    out["ordinal_accuracy"] = out["ord_correct"] / ot
    recalls = []
    for name in ("closer", "tie", "farther"):
        den = out[f"ord_{name}_total"].replace(0, np.nan)
        recalls.append(out[f"ord_{name}_correct"] / den)
    out["balanced_ordinal_accuracy"] = pd.concat(recalls, axis=1).mean(axis=1, skipna=True)
    return out


def weighted_fisher(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    v = np.clip(v[m], -0.999999, 0.999999)
    w = w[m]
    return float(np.tanh(np.average(np.arctanh(v), weights=w)))


def aggregate_group(g: pd.DataFrame) -> pd.Series:
    n = float(g["n_depth"].sum())
    ord_total = float(g["ord_total"].sum())
    result = {
        "frames": int(len(g)),
        "n_depth": int(n),
        "coverage": float(np.average(g["coverage"], weights=np.maximum(g["eval_points"], 1))),
        "abs_rel": float(g["absrel_sum"].sum() / n) if n else np.nan,
        "rmse_m": float(math.sqrt(g["sqerr_sum"].sum() / n)) if n else np.nan,
        "log_rmse": float(math.sqrt(g["logsqerr_sum"].sum() / n)) if n else np.nan,
        "mae_m": float(g["abserr_sum"].sum() / n) if n else np.nan,
        "delta1": float(g["delta1_count"].sum() / n) if n else np.nan,
        "delta2": float(g["delta2_count"].sum() / n) if n else np.nan,
        "delta3": float(g["delta3_count"].sum() / n) if n else np.nan,
        "ordinal_accuracy": float(g["ord_correct"].sum() / ord_total) if ord_total else np.nan,
        "processed_kb_per_frame": float(g["processed_kb"].mean()),
        "runtime_sec_per_frame": float(g["runtime_sec"].mean()),
        "support_count_mean": float(g["support_count"].mean()),
        "depth_spearman": weighted_fisher(g["depth_spearman"], g["depth_spearman_n"]),
        "quant_churn_spearman_invgt": weighted_fisher(g["quant_churn_spearman_invgt"], g["quant_churn_n"]),
        "temporal_churn_spearman_invgt": weighted_fisher(g["temporal_churn_spearman_invgt"], g["temporal_churn_n"]),
        "temporal_excess_churn_spearman_invgt": weighted_fisher(g["temporal_excess_churn_spearman_invgt"], g["temporal_churn_n"]),
        "quant_churn_mean": float(np.average(g["quant_churn_mean"].dropna(), weights=np.maximum(g.loc[g["quant_churn_mean"].notna(), "quant_churn_n"], 1))) if g["quant_churn_mean"].notna().any() else np.nan,
        "temporal_churn_mean": float(np.average(g["temporal_churn_mean"].dropna(), weights=np.maximum(g.loc[g["temporal_churn_mean"].notna(), "temporal_churn_n"], 1))) if g["temporal_churn_mean"].notna().any() else np.nan,
    }
    class_recalls = []
    for name in ("closer", "tie", "farther"):
        den = float(g[f"ord_{name}_total"].sum())
        num = float(g[f"ord_{name}_correct"].sum())
        result[f"ordinal_recall_{name}"] = num / den if den else np.nan
        if den:
            class_recalls.append(num / den)
    result["balanced_ordinal_accuracy"] = float(np.mean(class_recalls)) if class_recalls else np.nan
    return pd.Series(result)


def grouped_aggregate(frame_df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    if frame_df.empty:
        return pd.DataFrame()
    records = []
    key_list = list(keys)
    grouped = frame_df.groupby(key_list, dropna=False, sort=True)
    for key_vals, g in grouped:
        if len(key_list) == 1 and not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        rec = {k: v for k, v in zip(key_list, key_vals)}
        rec.update(aggregate_group(g).to_dict())
        records.append(rec)
    return pd.DataFrame(records)


def write_methodology(run: Path, args: argparse.Namespace, training: Path, device: torch.device,
                      scenes: Sequence[str]) -> None:
    qtxt = ", ".join(map(str, args.quantization))
    text = f"""# Sintel coordinate-precision experiment methodology

## Dataset and ground truth

Input root: `{training}`

Evaluated scenes: {len(scenes)}. Image passes: {', '.join(args.passes)}.
Sintel `.dpt` files are the **only evaluation ground truth**. They are read as metric depth in meters.
Camera `.cam` files provide the intrinsic 3x3 matrix and extrinsic 3x4 matrix used as `x = K E X`.
`clean/` and `final/` are camera-feed inputs. `albedo/` and `depth_viz/` are intentionally not used as predictors or evaluation targets, preventing alternate render/visualization information from leaking into the comparison.

Depth-valid interval for this run: [{args.min_depth_m}, {args.max_depth_m}] meters.

## Coordinate precision intervention

Quantization levels: {qtxt} px.

- `q=0`: exact/unquantized coordinates (including subpixel ORB/LK coordinates).
- `q>=1`: every observed/query coordinate is rounded to the nearest `q`-pixel grid location and clipped to the image.
- RGB intensity values are **not** quantized. This is a coordinate-precision experiment, not bit-depth quantization.

## Compared methods

### DELAUNAY
ORB correspondences are found between the current frame and an adjacent frame. The matched coordinates are quantized, then triangulated with Sintel camera matrices. Positive, finite points passing a {args.max_reprojection_error}px reprojection threshold are retained. Their metric z-depths are interpolated over evaluation pixels using a Delaunay triangulation with nearest-support fallback outside the convex hull.

### LUCAS_KANADE
Shi-Tomasi features are tracked with pyramidal Lucas-Kanade optical flow and filtered by a {args.lk_fb_threshold}px forward/backward consistency check. Coordinates are then quantized and camera-triangulated exactly as above. Sparse depths are interpolated using {args.idw_neighbors}-neighbor inverse-distance weighting.

### KNN
A supervised K-nearest-neighbor regressor predicts log metric depth from a 10D feature vector: normalized x/y, RGB, grayscale, Sobel x/y, gradient magnitude, and Laplacian. KNN is trained at `q=0` on Sintel GT pixels from **other scenes only** and evaluated on held-out scenes. The test coordinate is snapped to the requested grid before its image/coordinate feature is sampled. Scene-disjoint {args.knn_folds}-fold evaluation ensures every scene is evaluated without same-scene GT in its KNN training set. The KNN ablation evaluates **k = {', '.join(map(str, args.knn_neighbors))}** using identical training samples, folds, features, queries, quantization levels, and GT pairs; only the neighbor count varies.

## Primary endpoint: ground-truth ordinal accuracy

For {args.ordinal_pairs} sampled pairs per frame, Sintel GT decides whether pixel A is closer, tied, or farther than pixel B. A pair is a GT tie when the relative difference is <= {100*args.ordinal_tie_rel:.3g}%. The prediction is scored by whether its three-way ordering matches the GT ordering.

- **Ordinal accuracy** = all correctly ordered GT pairs / all evaluable GT pairs.
- **Balanced ordinal accuracy** = macro-average recall across the GT classes present (closer, tie, farther).

The headline figure is `figures/ordinal_accuracy_vs_coordinate_precision.png` and is frame/pair weighted across all selected passes and scenes.

## Depth metrics against Sintel GT

AbsRel, RMSE, log-RMSE, MAE, delta<1.25, delta<1.25^2, delta<1.25^3, depth Spearman correlation, and prediction coverage are saved. No test-frame scale/shift alignment is performed.

## Churn hypothesis

Primary **quantization churn** at each q>0 is the absolute change in predicted inverse depth relative to that method's q=0 prediction at the same frame/pixel. Its pixelwise Spearman correlation with Sintel GT inverse depth tests whether coordinate quantization causes larger representation/depth changes for closer geometry.

Secondary **temporal churn** is absolute predicted inverse-depth change between consecutive output frames at the same screen coordinate. `temporal_excess_churn` compares this against the corresponding GT inverse-depth temporal change. Correlations are computed per frame and aggregated with a sample-weighted Fisher transform.

## Processed KB/frame

`processed_kb` is a reproducible **logical array-payload estimate per output frame**, not measured DRAM/GPU bandwidth:
- DELAUNAY/LK include the two grayscale input frames plus their correspondence/support arrays (and ORB descriptors / Delaunay triangle indices where applicable).
- KNN includes the RGB frame, dense 10D feature map, quantized query coordinates, query feature rows, and predictions.
- Persistent model storage and KNN training payload are excluded from this per-frame number.

## Important interpretation limits

1. Delaunay is not inherently a depth estimator; here it is the interpolation structure on camera-triangulated ORB correspondences.
2. LK optical flow is not inherently depth; here it supplies correspondences for calibrated triangulation.
3. Camera triangulation assumes static-world correspondences. Sintel has independently moving objects, so failures on dynamic objects are part of the measured behavior rather than being corrected with GT.
4. KNN is supervised while the two temporal geometry pipelines are not. The KNN scene split prevents direct GT leakage, but the methods have different information sources; describe this explicitly in the paper.
5. Results are a robustness comparison under the stated operationalizations, not a universal ranking of Delaunay, Lucas-Kanade, and KNN as abstract algorithms.

## Dataset references

- MPI Sintel depth and camera data: https://sintel.is.tue.mpg.de/depth
- MPI Sintel benchmark/downloads: https://sintel.is.tue.mpg.de/downloads
- Butler, Wulff, Stanley, and Black, *A naturalistic open source movie for optical flow evaluation*, ECCV 2012.

## Runtime environment

Python: {platform.python_version()}  
OS: {platform.platform()}  
Torch device: {device}  
NumPy: {np.__version__}; pandas: {pd.__version__}; SciPy: {scipy.__version__}; scikit-learn: {sklearn.__version__}; OpenCV: {cv2.__version__}; Torch: {torch.__version__}.
"""
    (run / "methodology.md").write_text(text, encoding="utf-8")


def save_config(run: Path, args: argparse.Namespace, training: Path, device: torch.device,
                scenes: Sequence[str]) -> None:
    cfg = vars(args).copy()
    for k, v in list(cfg.items()):
        if isinstance(v, Path):
            cfg[k] = str(v)
    cfg.update({
        "resolved_training_root": str(training),
        "run_dir": str(run),
        "torch_device": str(device),
        "scenes": list(scenes),
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "opencv": cv2.__version__, "torch": torch.__version__,
    })
    (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    req = (
        f"numpy=={np.__version__}\n"
        f"pandas=={pd.__version__}\n"
        f"scipy=={scipy.__version__}\n"
        f"scikit-learn=={sklearn.__version__}\n"
        f"opencv-python>={cv2.__version__}\n"
        f"torch=={torch.__version__.split('+')[0]}\n"
        f"matplotlib=={matplotlib.__version__}\n"
        "tqdm\n"
    )
    (run / "requirements.txt").write_text(req, encoding="utf-8")


def pixel_sample_rows(scene: str, pass_name: str, frame: str, q: int, method: str,
                      coords: np.ndarray, gt: np.ndarray, pred: np.ndarray,
                      n_save: int, seed: int) -> List[dict]:
    if n_save <= 0 or len(coords) == 0:
        return []
    rng = np.random.default_rng(seed)
    n = min(n_save, len(coords))
    idx = rng.choice(len(coords), size=n, replace=False)
    rows = []
    for i in idx:
        rows.append({
            "scene": scene, "pass": pass_name, "frame": frame, "quantization_px": q, "method": method,
            "knn_k": knn_k_from_method(method),
            "x": float(coords[i, 0]), "y": float(coords[i, 1]),
            "gt_depth_m": float(gt[i]) if np.isfinite(gt[i]) else np.nan,
            "pred_depth_m": float(pred[i]) if np.isfinite(pred[i]) else np.nan,
            "gt_inverse_depth": float(1.0 / gt[i]) if np.isfinite(gt[i]) and gt[i] > 0 else np.nan,
            "pred_inverse_depth": float(1.0 / pred[i]) if np.isfinite(pred[i]) and pred[i] > 0 else np.nan,
        })
    return rows


def process_scene(
    recs: List[FrameRecord], pass_name: str, knn_models: Dict[int, Pipeline], knn_model_bytes: int,
    run: Path, device: torch.device, args: argparse.Namespace, fold_id: int,
) -> List[dict]:
    scene = recs[0].scene
    outdir = run / "videos" / scene / pass_name
    outdir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    pixel_writer = None
    if args.csv_pixel_samples_per_frame > 0:
        pixel_writer = StreamingGzipCSV(
            outdir / "pixel_predictions.csv.gz",
            ["scene", "pass", "frame", "quantization_px", "method", "knn_k", "x", "y",
             "gt_depth_m", "pred_depth_m", "gt_inverse_depth", "pred_inverse_depth"],
        )

    prev_pred: Dict[Tuple[int, str], np.ndarray] = {}
    prev_gt: Optional[np.ndarray] = None
    iterator = tqdm(range(len(recs)), desc=f"{pass_name}/{scene}", leave=False, disable=args.no_progress)

    try:
        for t in iterator:
            rec = recs[t]
            # Every frame gets a temporal neighbor; final frame uses the previous frame.
            nt = t + 1 if t + 1 < len(recs) else t - 1
            nrec = recs[nt]
            rgb = read_rgb(image_path(rec, pass_name))
            rgb2 = read_rgb(image_path(nrec, pass_name))
            if rgb.shape != rgb2.shape:
                raise ValueError(f"Image shape mismatch in {scene}: {rec.stem} vs {nrec.stem}")
            h, w = rgb.shape[:2]
            depth = read_depth(rec.depth)
            if depth.shape != (h, w):
                raise ValueError(f"Image/depth shape mismatch: {scene}/{rec.stem}: {rgb.shape[:2]} vs {depth.shape}")
            K1, E1 = read_cam(rec.cam)
            K2, E2 = read_cam(nrec.cam)
            eval_xy = make_eval_coords(h, w, args.eval_pixels)
            gt = sample_array_at_xy(depth, eval_xy).astype(np.float32)
            gt_valid = valid_depth_mask(gt, args.min_depth_m, args.max_depth_m)
            gt = np.where(gt_valid, gt, np.nan).astype(np.float32)
            pairs = generate_pairs(len(eval_xy), args.ordinal_pairs,
                                   args.seed + fold_id * 1000003 + t * 1009)

            base = get_base_correspondences(rgb, rgb2, args)
            gray_pair_bytes = h * w * 2  # two uint8 grayscale frames
            fmap = torch_feature_map(rgb, device)
            baseline: Dict[str, np.ndarray] = {}
            current_for_prev: Dict[Tuple[int, str], np.ndarray] = {}

            for q in args.quantization:
                method_outputs: Dict[str, MethodOutput] = {}

                start = time.perf_counter()
                d_out = run_delaunay(base, q, (h, w), K1, E1, K2, E2, eval_xy,
                                     gray_pair_bytes, args)
                d_time = time.perf_counter() - start
                method_outputs["DELAUNAY"] = d_out

                start = time.perf_counter()
                lk_out = run_lk(base, q, (h, w), K1, E1, K2, E2, eval_xy,
                                gray_pair_bytes, args)
                lk_time = time.perf_counter() - start
                method_outputs["LUCAS_KANADE"] = lk_out

                times = {"DELAUNAY": d_time, "LUCAS_KANADE": lk_time}
                for k, knn_model in sorted(knn_models.items()):
                    start = time.perf_counter()
                    knn_out = run_knn(knn_model, fmap, q, eval_xy, rgb.nbytes)
                    knn_time = time.perf_counter() - start
                    method_name = f"KNN_K{k}"
                    method_outputs[method_name] = knn_out
                    times[method_name] = knn_time

                active_methods = ["DELAUNAY", "LUCAS_KANADE"] + [f"KNN_K{k}" for k in args.knn_neighbors]
                for mi, method in enumerate(active_methods):
                    out = method_outputs[method]
                    if q == 0:
                        baseline[method] = out.pred_depth.copy()
                    base_pred = baseline.get(method) if q != 0 else None
                    pp = prev_pred.get((q, method))
                    r = metric_row(
                        scene=scene, pass_name=pass_name, frame=rec.stem, q=q, method=method,
                        gt=gt, pred=out.pred_depth, pairs=pairs, tie_rel=args.ordinal_tie_rel,
                        support_count=out.support_count, processed_bytes=out.processed_bytes,
                        runtime_sec=times[method], aux_count=out.aux_count,
                        baseline_pred=base_pred, prev_pred=pp, prev_gt=prev_gt,
                    )
                    r["knn_fold"] = fold_id
                    r["knn_k"] = knn_k_from_method(method)
                    r["knn_model_kb"] = knn_model_bytes / 1024.0 if method.startswith("KNN_K") else 0.0
                    rows.append(r)
                    current_for_prev[(q, method)] = out.pred_depth.copy()

                    if pixel_writer is not None:
                        pr = pixel_sample_rows(
                            scene, pass_name, rec.stem, q, method, eval_xy, gt, out.pred_depth,
                            args.csv_pixel_samples_per_frame,
                            args.seed + t * 100003 + q * 101 + mi,
                        )
                        pixel_writer.writerows(pr)

            prev_pred = current_for_prev
            prev_gt = gt.copy()
            del fmap, rgb, rgb2, depth, base
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if pixel_writer is not None:
            pixel_writer.close()

    raw_df = pd.DataFrame(rows)
    final_df = finalize_metric_columns(raw_df)
    final_df.to_csv(outdir / "frame_metrics.csv", index=False)
    video_summary = grouped_aggregate(raw_df, ["scene", "pass", "quantization_px", "method"])
    video_summary.to_csv(outdir / "video_metrics.csv", index=False)
    return rows


def make_figures(run: Path, precision: pd.DataFrame, overall_methods: pd.DataFrame) -> None:
    figdir = run / "figures"
    figdir.mkdir(exist_ok=True)
    p = precision[precision["pass"] == "ALL"].copy()
    if p.empty:
        return
    qorder = sorted(p["quantization_px"].unique())
    x = np.arange(len(qorder))

    def line_metric(metric: str, ylabel: str, filename: str, title: str, percent: bool = False):
        plt.figure(figsize=(10.5, 6.2))
        for method in ordered_methods(p["method"].unique()):
            d = p[p["method"] == method].set_index("quantization_px").reindex(qorder)
            y = d[metric].to_numpy(dtype=float)
            if percent:
                y = 100.0 * y
            plt.plot(x, y, marker="o", linewidth=2.2, label=pretty_method(method))
        plt.xticks(x, [str(q) for q in qorder])
        plt.xlabel("Coordinate quantization grid / precision (pixels; 0 = unquantized)")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figdir / filename, dpi=220)
        plt.close()

    line_metric(
        "ordinal_accuracy", "Ground-truth ordinal accuracy (%)",
        "ordinal_accuracy_vs_coordinate_precision.png",
        "MPI Sintel: ordinal accuracy vs coordinate precision",
        percent=True,
    )
    line_metric(
        "balanced_ordinal_accuracy", "Balanced GT ordinal accuracy (%)",
        "balanced_ordinal_accuracy_vs_coordinate_precision.png",
        "MPI Sintel: balanced ordinal accuracy vs coordinate precision",
        percent=True,
    )
    line_metric("abs_rel", "AbsRel (lower is better)", "absrel_vs_coordinate_precision.png",
                "Metric depth error vs coordinate precision")
    line_metric("rmse_m", "RMSE (meters; lower is better)", "rmse_vs_coordinate_precision.png",
                "Metric depth RMSE vs coordinate precision")
    line_metric("delta1", "δ < 1.25 accuracy (%)", "delta1_vs_coordinate_precision.png",
                "Metric depth δ1 vs coordinate precision", percent=True)

    # Dedicated KNN k-ablation figure: identical protocol, only k varies.
    knn_methods = [m for m in ordered_methods(p["method"].unique()) if m.startswith("KNN_K")]
    if knn_methods:
        plt.figure(figsize=(10.5, 6.2))
        for method in knn_methods:
            d = p[p["method"] == method].set_index("quantization_px").reindex(qorder)
            plt.plot(x, 100 * d["ordinal_accuracy"].to_numpy(dtype=float),
                     marker="o", linewidth=2, label=pretty_method(method))
        plt.xticks(x, [str(q) for q in qorder])
        plt.xlabel("Coordinate quantization grid / precision (pixels; 0 = unquantized)")
        plt.ylabel("Ground-truth ordinal accuracy (%)")
        plt.title("MPI Sintel: KNN k ablation — ordinal accuracy vs coordinate precision")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figdir / "knn_ablation_ordinal_accuracy_vs_coordinate_precision.png", dpi=220)
        plt.close()

    # Pass-specific main figures.
    for pass_name in sorted(precision["pass"].unique()):
        if pass_name == "ALL":
            continue
        pp = precision[precision["pass"] == pass_name]
        if pp.empty:
            continue
        plt.figure(figsize=(10.5, 6.2))
        for method in ordered_methods(pp["method"].unique()):
            d = pp[pp["method"] == method].set_index("quantization_px").reindex(qorder)
            plt.plot(x, 100 * d["ordinal_accuracy"].to_numpy(dtype=float), marker="o", linewidth=2, label=pretty_method(method))
        plt.xticks(x, [str(q) for q in qorder])
        plt.xlabel("Coordinate quantization grid (pixels; 0 = unquantized)")
        plt.ylabel("Ground-truth ordinal accuracy (%)")
        plt.title(f"MPI Sintel {pass_name.title()}: ordinal accuracy vs coordinate precision")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figdir / f"ordinal_accuracy_vs_coordinate_precision_{pass_name}.png", dpi=220)
        plt.close()

    if not overall_methods.empty:
        method_order = ordered_methods(overall_methods["method"].unique())
        om = overall_methods.set_index("method").reindex(method_order).reset_index()

        def bar_metric(metric: str, ylabel: str, filename: str, title: str, percent: bool = False):
            vals = om[metric].to_numpy(dtype=float)
            if percent:
                vals = 100 * vals
            plt.figure(figsize=(8.5, 5.8))
            plt.bar([pretty_method(m) for m in om["method"]], vals)
            plt.ylabel(ylabel)
            plt.title(title)
            plt.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(figdir / filename, dpi=220)
            plt.close()

        bar_metric("ordinal_accuracy", "Ordinal accuracy (%)", "overall_ordinal_accuracy_bar.png",
                   "Overall ground-truth ordinal accuracy", percent=True)
        bar_metric("balanced_ordinal_accuracy", "Balanced ordinal accuracy (%)",
                   "overall_balanced_ordinal_accuracy_bar.png", "Overall balanced ordinal accuracy", percent=True)
        bar_metric("processed_kb_per_frame", "Estimated processed KB per output frame",
                   "overall_processed_kb_per_frame_bar.png", "Average logical processing payload")
        bar_metric("quant_churn_spearman_invgt", "Spearman ρ",
                   "overall_quantization_churn_spearman_bar.png",
                   "Quantization churn vs Sintel inverse depth (q > 0)")
        bar_metric("temporal_churn_spearman_invgt", "Spearman ρ",
                   "overall_temporal_churn_spearman_bar.png",
                   "Temporal prediction churn vs Sintel inverse depth")


def build_aggregate_outputs(run: Path, frame_rows: List[dict]) -> None:
    raw = pd.DataFrame(frame_rows)
    full = finalize_metric_columns(raw)
    aggdir = run / "aggregate"
    full.to_csv(aggdir / "frame_metrics_all.csv", index=False)

    video = grouped_aggregate(raw, ["scene", "pass", "quantization_px", "method"])
    video.to_csv(aggdir / "video_metrics_all.csv", index=False)

    by_pass_precision = grouped_aggregate(raw, ["pass", "quantization_px", "method"])
    all_precision = grouped_aggregate(raw, ["quantization_px", "method"])
    all_precision.insert(0, "pass", "ALL")
    precision = pd.concat([by_pass_precision, all_precision], ignore_index=True)
    precision.to_csv(aggdir / "ordinal_and_depth_vs_coordinate_precision.csv", index=False)

    # Overall method summary across every selected q/pass/frame.
    overall = grouped_aggregate(raw, ["method"])

    # For the primary quantization-churn statistic, q=0 is undefined/zero by construction.
    qpos = raw[raw["quantization_px"] > 0]
    if not qpos.empty:
        churn = grouped_aggregate(qpos, ["method"])[
            ["method", "quant_churn_spearman_invgt", "quant_churn_mean"]
        ].rename(columns={
            "quant_churn_spearman_invgt": "quant_churn_spearman_invgt_q_gt_0",
            "quant_churn_mean": "quant_churn_mean_q_gt_0",
        })
        overall = overall.merge(churn, on="method", how="left")
        overall["quant_churn_spearman_invgt"] = overall["quant_churn_spearman_invgt_q_gt_0"]
        overall["quant_churn_mean"] = overall["quant_churn_mean_q_gt_0"]
    overall.to_csv(aggdir / "overall_method_summary.csv", index=False)

    # Churn table by coordinate precision (q=0 retained for completeness).
    churn_precision = grouped_aggregate(raw, ["quantization_px", "method"])[
        ["quantization_px", "method", "quant_churn_spearman_invgt", "quant_churn_mean",
         "temporal_churn_spearman_invgt", "temporal_excess_churn_spearman_invgt", "temporal_churn_mean"]
    ]
    churn_precision.to_csv(aggdir / "churn_vs_coordinate_precision.csv", index=False)

    # Dedicated KB table.
    kb = raw.groupby(["method", "quantization_px"], as_index=False).agg(
        processed_kb_per_frame=("processed_kb", "mean"),
        runtime_sec_per_frame=("runtime_sec", "mean"),
        frames=("frame", "count"),
    )
    kb.to_csv(aggdir / "processed_kb_and_runtime.csv", index=False)

    # Dedicated KNN ablation tables, kept separate so k values are never pooled.
    knn_raw = raw[raw["method"].astype(str).str.startswith("KNN_K")].copy()
    if not knn_raw.empty:
        knn_raw["knn_k"] = knn_raw["method"].map(knn_k_from_method)
        knn_precision = grouped_aggregate(knn_raw, ["knn_k", "quantization_px", "pass"])
        knn_precision.to_csv(aggdir / "knn_ablation_vs_coordinate_precision.csv", index=False)
        knn_summary = grouped_aggregate(knn_raw, ["knn_k"])
        knn_summary.to_csv(aggdir / "knn_ablation_overall_summary.csv", index=False)

    make_figures(run, precision, overall)


def deterministic_scene_folds(scenes: Sequence[str], n_splits: int, seed: int) -> List[Tuple[List[str], List[str]]]:
    scenes = list(sorted(scenes))
    n_splits = max(2, min(n_splits, len(scenes)))
    rng = np.random.default_rng(seed)
    order = np.array(scenes, dtype=object)
    rng.shuffle(order)
    chunks = np.array_split(order, n_splits)
    folds = []
    all_set = set(scenes)
    for c in chunks:
        test = list(map(str, c.tolist()))
        train = sorted(all_set - set(test))
        folds.append((train, test))
    return folds


def validate_args(args: argparse.Namespace) -> None:
    qs = sorted(set(args.quantization))
    if 0 not in qs:
        raise ValueError("--quantization must include 0 because q=0 is the baseline for the churn analysis.")
    if any(q < 0 for q in qs):
        raise ValueError("Quantization values must be >= 0.")
    args.quantization = qs
    if args.eval_pixels < 16:
        raise ValueError("--eval-pixels must be >= 16.")
    if args.ordinal_pairs < 1:
        raise ValueError("--ordinal-pairs must be >= 1.")
    if not (0 <= args.ordinal_tie_rel < 1):
        raise ValueError("--ordinal-tie-rel must be in [0,1).")
    if args.min_depth_m <= 0 or args.max_depth_m <= args.min_depth_m:
        raise ValueError("Depth bounds are invalid.")
    args.knn_neighbors = sorted(set(int(k) for k in args.knn_neighbors))
    if not args.knn_neighbors or any(k < 1 for k in args.knn_neighbors):
        raise ValueError("--knn-neighbors must contain one or more positive integers.")


def main() -> int:
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    training = resolve_training_root(args.sintel_root)
    scene_records = discover_dataset(training, args.passes, args.max_scenes, args.max_frames_per_scene)
    scenes = sorted(scene_records)
    run = create_run_dir(args.output_root)
    save_config(run, args, training, device, scenes)
    write_methodology(run, args, training, device, scenes)

    print(f"Run folder: {run}")
    print(f"Sintel training root: {training}")
    print(f"Scenes: {len(scenes)} | passes: {args.passes} | q: {args.quantization} | device: {device}")
    print(f"KNN ablation k values: {args.knn_neighbors}")
    print("Evaluation ground truth: Sintel .dpt depth only. KNN is held out by scene.")

    all_rows: List[dict] = []
    folds = deterministic_scene_folds(scenes, args.knn_folds, args.seed)
    fold_manifest = []

    for pass_name in args.passes:
        for fold_id, (train_scenes, test_scenes) in enumerate(folds):
            print(f"\n[{pass_name}] fold {fold_id + 1}/{len(folds)} | train scenes={len(train_scenes)} | test scenes={len(test_scenes)}")
            models, model_bytes = build_knn_models(
                scene_records, train_scenes, pass_name, device, args,
                fold_seed=args.seed + fold_id * 7919 + (0 if pass_name == "clean" else 100000),
            )
            fold_manifest.append({
                "pass": pass_name, "fold": fold_id,
                "train_scenes": ";".join(train_scenes), "test_scenes": ";".join(test_scenes),
                "knn_model_kb_estimate": model_bytes / 1024.0,
                "knn_k_values": ";".join(map(str, args.knn_neighbors)),
            })
            for scene in test_scenes:
                scene_rows = process_scene(
                    scene_records[scene], pass_name, models, model_bytes, run, device, args, fold_id
                )
                all_rows.extend(scene_rows)
                # Save a rolling aggregate checkpoint so long runs retain completed work.
                pd.DataFrame(all_rows).to_csv(run / "aggregate" / "frame_metrics_checkpoint_raw.csv", index=False)
            del models
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    pd.DataFrame(fold_manifest).to_csv(run / "aggregate" / "knn_scene_folds.csv", index=False)
    if not all_rows:
        raise RuntimeError("No evaluation rows were produced.")
    build_aggregate_outputs(run, all_rows)
    checkpoint = run / "aggregate" / "frame_metrics_checkpoint_raw.csv"
    if checkpoint.exists():
        checkpoint.unlink()

    print("\nFinished.")
    print(f"Primary figure: {run / 'figures' / 'ordinal_accuracy_vs_coordinate_precision.png'}")
    print(f"Overall metrics: {run / 'aggregate' / 'overall_method_summary.csv'}")
    print(f"Precision curve CSV: {run / 'aggregate' / 'ordinal_and_depth_vs_coordinate_precision.csv'}")
    print(f"KNN ablation CSV: {run / 'aggregate' / 'knn_ablation_vs_coordinate_precision.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
