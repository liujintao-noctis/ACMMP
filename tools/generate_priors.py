#!/usr/bin/env python3
"""Generate aligned DA3 / MoGe priors in ACMMP .dmb format.

Modes:
  - da3:      multi-view pose-conditioned DA3-BASE depth/conf + derived normals/edges
  - moge:     monocular MoGe ViT-L depth/normal/edge aligned per view to sparse points
  - da3_moge: DA3-BASE multi-view depth/conf + normals from MoGe v1 depth + union edges
  - da3_analytic: DA3-BASE only with plane normals fitted before grid alignment
  - da3_moge_fast: DA3-BASE + batched, resolution/token-capped MoGe ViT-L v1

--max-edge follows LoadScene pixel centers. For loaders requiring priors at the
input image size, use --resized-scene NEW_DIR and pass NEW_DIR to --input.
--holdout-fraction runs an independent train-only fit for validation. The
production maps and original median_sparse_rel_err use all available anchors.
The default 4x3 grid suits views with a few hundred anchors. For dense
COLMAP tracks, try --local-grid 20x15 and check the held-out errors.

Stage times are additive. In da3_moge_fast, moge_sec includes only the
unhidden part of loading plus inference. The entire host-side weight load is
reported separately in moge_cpu_load_sec. Optional scene export is timed
separately from total_sec.

Alignment never touches GT depth maps: it uses scene sparse.csv (or COLMAP sparse/0),
falling back to robust high-confidence (cost < 0.08) master MVS anchors if absent.
--align-windows aligns each DA3 prediction separately before merging overlaps.
--moge-version 2 requires a checkpoint with a normal head, e.g. moge-2-vitl-normal.
--fast-local loads complete local checkpoints without initializing throwaway
weights (PyTorch >= 2.1). It keeps the same model, views, sampling and alignment.
Local da3_moge_fast uses four-view windows with stride two by default. Identical
FP32 inputs to DA3-LARGE's local blocks are reused automatically. All multi-view
layers still see every view.
--moge-min-weak-fraction enables a preview trade-off in da3_moge_fast. Stronger
views keep DA3 depth/confidence and derive normals directly from DA3 depth.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .acmmp_io import colmap_image_records, read_dmb, read_pair_ids
else:
    from acmmp_io import colmap_image_records, read_dmb, read_pair_ids


def write_dmb(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype="<f4")
    if arr.ndim == 2:
        h, w = arr.shape
        c = 1
    elif arr.ndim == 3:
        h, w, c = arr.shape
    else:
        raise ValueError(f"Unexpected array shape: {arr.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(struct.pack("<4I", 1, h, w, c))
        f.write(memoryview(np.ascontiguousarray(arr)))


def read_cam(cam_path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    tokens = cam_path.read_text().split()
    if len(tokens) < 31 or tokens[0] != "extrinsic" or tokens[17] != "intrinsic":
        raise ValueError(f"Invalid camera file: {cam_path}")
    T_cw = np.array([float(x) for x in tokens[1:17]], dtype=np.float64).reshape(4, 4)
    K = np.array([float(x) for x in tokens[18:27]], dtype=np.float64).reshape(3, 3)
    dmin_raw = float(tokens[27])
    dmax_raw = float(tokens[30])
    dmin, dmax = dmin_raw * 0.6, dmax_raw * 1.2
    if (not np.isfinite(T_cw).all() or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not 0 < dmin < dmax < np.inf):
        raise ValueError(f"Invalid pose, intrinsics or depth range: {cam_path}")
    return K, T_cw, dmin, dmax


def load_sparse_csv(scene_dir: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    p = scene_dir / "sparse.csv"
    if not p.is_file():
        return {}
    buckets: dict[int, list[tuple[float, float, float]]] = {}
    with p.open() as f:
        for row in csv.DictReader(f):
            vid = int(row["view_id"])
            buckets.setdefault(vid, []).append((float(row["u"]), float(row["v"]), float(row["z"])))
    out = {}
    for vid, pts in buckets.items():
        arr = np.array(pts, dtype=np.float64)
        out[vid] = (arr[:, 0], arr[:, 1], arr[:, 2])
    return out


def _read_colmap_view_map(scene_dir: Path) -> tuple[dict[int, int], dict[str, int]]:
    colmap_to_vid: dict[int, int] = {}
    name_to_vid: dict[str, int] = {}
    mapping_csv = scene_dir / "selection" / "mapping.csv"
    if mapping_csv.is_file():
        with mapping_csv.open() as f:
            for r in csv.DictReader(f):
                if r.get("output_id", "") != "":
                    cid = int(r["colmap_id"])
                    if cid in colmap_to_vid:
                        raise ValueError(f"Duplicate COLMAP image {cid} in {mapping_csv}")
                    colmap_to_vid[cid] = int(r["output_id"])
        if len(set(colmap_to_vid.values())) != len(colmap_to_vid):
            raise ValueError(f"Duplicate output ID in {mapping_csv}")
        # An unselected camera can share a basename with a selected one.
        # When the selector provided explicit IDs, only those IDs may vote.
        if colmap_to_vid:
            return colmap_to_vid, {}
    scene_json = scene_dir / "scene.json"
    if scene_json.is_file():
        entries = json.loads(scene_json.read_text())
        if not isinstance(entries, list):
            raise ValueError(f"Expected a list of views in {scene_json}")
        basenames = {}
        for item in entries:
            if not isinstance(item, dict) or not item.get("name") or "id" not in item:
                raise ValueError(f"Missing view name or ID in {scene_json}")
            name = item["name"]
            if not isinstance(name, str) or name in name_to_vid:
                raise ValueError(f"Ambiguous image {name} in {scene_json}, supply selection/mapping.csv")
            vid = name_to_vid[name] = int(item["id"])
            base = Path(name).name
            basenames[base] = vid if base not in basenames else None
        for base, vid in basenames.items():
            if vid is not None:
                name_to_vid.setdefault(base, vid)
    return colmap_to_vid, name_to_vid


def _colmap_view(img_id, name, by_id, by_name, selected, seen):
    vid = by_id.get(img_id) if by_id else by_name.get(name, by_name.get(Path(name).name))
    if vid not in selected:
        return None
    if vid in seen:
        raise ValueError(f"Multiple COLMAP images match view {vid}, supply selection/mapping.csv")
    seen.add(vid)
    return vid


def _load_colmap_sparse_txt(
    colmap_dir: Path,
    view_set: set[int],
    colmap_to_vid: dict[int, int],
    name_to_vid: dict[str, int],
) -> dict[int, tuple]:
    cam_sizes: dict[int, tuple[int, int]] = {}
    cam_txt = colmap_dir / "cameras.txt"
    if cam_txt.is_file():
        with cam_txt.open() as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                cam_sizes[int(p[0])] = (int(p[2]), int(p[3]))

    pts3d: dict[int, tuple[float, float, float]] = {}
    with (colmap_dir / "points3D.txt").open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 8:
                continue
            err = float(p[7])
            tlen = (len(p) - 8) // 2
            if err <= 2.0 and tlen >= 3:
                pts3d[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
    if not pts3d:
        return {}

    ids = np.array(sorted(pts3d), dtype=np.int64)
    xyz = np.array([pts3d[int(i)] for i in ids], dtype=np.float64)
    del pts3d

    out: dict[int, tuple] = {}
    seen = set()
    for hdr, observations in colmap_image_records(colmap_dir / "images.txt"):
        img_id = int(hdr[0])
        qw, qx, qy, qz = map(float, hdr[1:5])
        tz = float(hdr[7])
        cam_id = int(hdr[8])
        vid = _colmap_view(img_id, hdr[9], colmap_to_vid, name_to_vid, view_set, seen)
        if vid is None:
            continue
        obs_tokens = observations.split()
        if len(obs_tokens) % 3:
            raise ValueError(f"Incomplete COLMAP observations for image {img_id}")
        if len(obs_tokens) < 60:
            continue
        # Passing point IDs through float64 loses low bits above 2**53.
        p3d = np.asarray(obs_tokens[2::3], dtype=np.int64)
        keep = p3d >= 0
        if keep.sum() < 20:
            continue
        p3d = p3d[keep]
        uv = np.asarray([obs_tokens[::3], obs_tokens[1::3]], dtype=np.float64).T[keep]
        pos = np.searchsorted(ids, p3d).clip(max=len(ids) - 1)
        valid = ids[pos] == p3d
        if valid.sum() < 20:
            continue
        rz = np.array([2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)])
        z = xyz[pos[valid]] @ rz + tz
        front = z > 0
        if front.sum() >= 20:
            u = uv[valid, 0][front] - 0.5
            v = uv[valid, 1][front] - 0.5
            if cam_id in cam_sizes:
                out[vid] = (u, v, z[front], cam_sizes[cam_id])
            else:
                out[vid] = (u, v, z[front])
    return out


def load_colmap_sparse(
    scene_dir: Path, colmap_dir: Path | None, view_ids: list[int]
) -> dict[int, tuple]:
    if colmap_dir is None:
        return {}
    colmap_to_vid, name_to_vid = _read_colmap_view_map(scene_dir)
    if not colmap_to_vid and not name_to_vid:
        raise ValueError(f"COLMAP alignment needs selection/mapping.csv or scene.json in {scene_dir}")
    view_set = set(view_ids)
    if not (colmap_dir / "points3D.bin").is_file():
        if (colmap_dir / "points3D.txt").is_file() and (colmap_dir / "images.txt").is_file():
            return _load_colmap_sparse_txt(colmap_dir, view_set, colmap_to_vid, name_to_vid)
        raise FileNotFoundError(f"Missing COLMAP points or images in {colmap_dir}")
    cam_sizes = {}
    if (colmap_dir / "cameras.bin").is_file():
        if __package__:
            from .colmap_reader import read_cameras_binary
        else:
            from colmap_reader import read_cameras_binary
        cameras = read_cameras_binary(colmap_dir / "cameras.bin")
        cam_sizes = {cid: (cam.width, cam.height) for cid, cam in cameras.items()}

    def read_next(fid, n, fmt):
        data = fid.read(n)
        if len(data) != n:
            raise ValueError(f"Truncated COLMAP record: {fid.name}")
        return struct.unpack("<" + fmt, data)

    pts3d = {}
    with (colmap_dir / "points3D.bin").open("rb") as fid:
        file_size = os.fstat(fid.fileno()).st_size
        np_ = read_next(fid, 8, "Q")[0]
        for _ in range(np_):
            pid, x, y, z, _r, _g, _b, err = read_next(fid, 43, "QdddBBBd")
            tlen = read_next(fid, 8, "Q")[0]
            if fid.tell() + 8 * tlen > file_size:
                raise ValueError(f"Truncated COLMAP track for point {pid}")
            fid.seek(8 * tlen, 1)
            if err <= 2.0 and tlen >= 3:
                pts3d[pid] = (x, y, z)

    if not pts3d:
        return {}
    # IDs can be sparse. Search sorted IDs without allocating max_id entries.
    ids = np.array(sorted(pts3d), dtype=np.uint64)
    xyz = np.array([pts3d[int(i)] for i in ids])
    del pts3d
    out = {}
    seen = set()
    with (colmap_dir / "images.bin").open("rb") as fid:
        file_size = os.fstat(fid.fileno()).st_size
        ni = read_next(fid, 8, "Q")[0]
        for _ in range(ni):
            img_id, qw, qx, qy, qz, _, _, tz, cam_id = read_next(fid, 64, "I7dI")
            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if ch == b"\x00":
                    break
                if not ch:
                    raise ValueError("Truncated COLMAP image name")
                name_bytes.extend(ch)
            img_name = name_bytes.decode("utf-8")
            n2d = read_next(fid, 8, "Q")[0]
            if fid.tell() + 24 * n2d > file_size:
                raise ValueError(f"Truncated COLMAP observations for image {img_id}")
            vid = _colmap_view(img_id, img_name, colmap_to_vid, name_to_vid, view_set, seen)
            if vid is None:
                fid.seek(24 * n2d, 1)
                continue
            raw = fid.read(24 * n2d)
            records = np.frombuffer(raw, dtype=[("u", "<f8"), ("v", "<f8"), ("id", "<u8")],
                                    count=n2d)
            idx = np.searchsorted(ids, records["id"]).clip(max=len(ids) - 1)
            valid = ids[idx] == records["id"]
            # Only the third row of T_cw is needed for camera z.
            rz = [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]
            z = xyz[idx[valid]] @ rz + tz
            front = z > 0
            if front.sum() >= 20:
                points = records[valid][front]
                out[vid] = (points["u"] - 0.5, points["v"] - 0.5, z[front])
                if cam_id in cam_sizes:
                    out[vid] += (cam_sizes[cam_id],)
    return out


def load_observations(args, ids):
    sparse = load_sparse_csv(args.scene) or load_colmap_sparse(args.scene, args.colmap_dir, ids)
    print(f"[INFO] scene={args.scene.name} views={len(ids)} sparse_views={len(sparse)}", flush=True)
    return sparse


def load_anchor_fallback(
    master_run_dir: Path | None, vid: int, w: int, h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if master_run_dir is None:
        return None
    d_path = master_run_dir / f"2333_{vid:08d}" / "depths_geom.dmb"
    c_path = master_run_dir / f"2333_{vid:08d}" / "costs.dmb"
    if not (d_path.is_file() and c_path.is_file()):
        return None
    depth = read_dmb(d_path, 1)
    cost = read_dmb(c_path, 1)
    if depth.shape != cost.shape:
        raise ValueError(f"Mismatched depth and cost maps for view {vid}")
    valid = np.isfinite(depth) & np.isfinite(cost) & (depth > 0) & (cost < 0.08)
    ys, xs = np.nonzero(valid)
    if len(xs) < 40:
        return None
    step = max(1, len(xs) // 800)
    xs, ys = xs[::step], ys[::step]
    return ((xs + 0.5) * w / depth.shape[1] - 0.5,
            (ys + 0.5) * h / depth.shape[0] - 0.5, depth[ys, xs].astype(np.float64))


def robust_scale_align(pred: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Robust scale-only IRLS/median alignment: target ≈ s * pred (preserves ray geometry)."""
    mask = (pred > 1e-4) & (target > 1e-4) & np.isfinite(pred) & np.isfinite(target)
    p = pred[mask]
    t = target[mask]
    if p.size < 10:
        return 1.0, 0.0, float("nan")
    ratios = t / p
    s = float(np.median(ratios))
    for _ in range(3):
        rel = np.abs(s * p - t) / np.maximum(t, 1e-4)
        inliers = rel < max(0.10, 2.5 * float(np.median(rel)))
        if inliers.sum() < 8:
            break
        s = float(np.sum(p[inliers] * t[inliers]) / max(np.sum(p[inliers] ** 2), 1e-9))
    rel = np.abs(s * p - t) / np.maximum(t, 1e-4)
    return s, 0.0, float(np.median(rel))


def robust_affine_align(pred: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Robust Huber-like IRLS affine alignment in depth: target ≈ a * pred + b."""
    mask = (pred > 1e-4) & (target > 1e-4) & np.isfinite(pred) & np.isfinite(target)
    p = pred[mask]
    t = target[mask]
    if p.size < 20:
        return robust_scale_align(pred, target)
    w = np.ones_like(p)
    a, b = float(np.median(t / p)), 0.0
    for _ in range(5):
        A = np.column_stack([p, np.ones_like(p)])
        Aw = A * w[:, None]
        tw = t * w
        sol, *_ = np.linalg.lstsq(Aw, tw, rcond=None)
        a_new, b_new = float(sol[0]), float(sol[1])
        if a_new <= 0.05 or not np.isfinite(a_new + b_new):
            return robust_scale_align(pred, target)
        a, b = a_new, b_new
        res = np.abs(a * p + b - t)
        mad = max(1e-4, 1.4826 * float(np.median(res)))
        w = np.minimum(1.0, (1.5 * mad) / np.maximum(res, 1e-6))
    rel = np.abs(a * p + b - t) / np.maximum(t, 1e-4)
    return a, b, float(np.median(rel))


def target_size(size: tuple[int, int], max_edge: int) -> tuple[int, int]:
    """Use the same positive round-half-up rule as LoadScene, never enlarge."""
    if not max_edge or max(size) <= max_edge:
        return size
    scale = max_edge / max(size)
    return tuple(max(1, int(n * scale + 0.5)) for n in size)


def scaled_intrinsics(K: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> np.ndarray:
    scaled = K.astype(np.float64, copy=True)
    for axis in (0, 1):
        ratio = dst[axis] / src[axis]
        scaled[axis, axis] *= ratio
        scaled[axis, 2] = (scaled[axis, 2] + 0.5) * ratio - 0.5
    return scaled


def _axis_weights(x, size, count):
    q = np.clip(x / max(1, size - 1), 0, 1) * (count - 1)
    left = np.minimum(q.astype(np.int32), count - 2)
    return left, q - left


def _basis(u, v, size, grid):
    """Four non-zero entries of the bilinear basis at each observation."""
    nx, ny = grid
    i, x = _axis_weights(u, size[0], nx)
    j, y = _axis_weights(v, size[1], ny)
    indices = (j * nx + i)[:, None] + np.array([0, 1, nx, nx + 1])
    weights = np.column_stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y))
    return indices, weights


def _expand_grid(values, size):
    # cv2.resize has a half-pixel offset for the outer nodes. Use exactly the
    # same endpoint interpolation here as in the sparse least-squares system.
    w, h = size
    i, x = _axis_weights(np.arange(w), w, values.shape[1])
    j, y = _axis_weights(np.arange(h), h, values.shape[0])
    x, y = x.astype(np.float32), y.astype(np.float32)[:, None]
    rows = np.ascontiguousarray(values[:, i] * (1 - x) + values[:, i + 1] * x)
    # Keep the original float32 endpoint arithmetic. Indexing all rows at
    # once materializes several image-sized temporaries per worker and field.
    out = np.empty((h, w), dtype=rows.dtype)
    for start in range(0, h, 128):
        region = slice(start, start + 128)
        lo, t = j[region], y[region]
        out[region] = rows[lo] * (1 - t) + rows[lo + 1] * t
    return out


@dataclass
class Alignment:
    scale: float
    shift: float
    # Vertex values are absolute slopes and intercepts, not deltas.
    field: np.ndarray | None = None

    def apply(self, depth):
        if self.field is None:
            return self.scale * depth + self.shift
        size = depth.shape[::-1]
        return _expand_grid(self.field[0], size) * depth + _expand_grid(self.field[1], size)

    def predict(self, pred, u, v, size):
        if self.field is None:
            return self.scale * pred + self.shift
        idx, w = _basis(u, v, size, self.field[0].shape[::-1])
        a, b = self.field.reshape(2, -1)
        return (w * (a[idx] * pred[:, None] + b[idx])).sum(axis=1)


@lru_cache(maxsize=8)
def _grid_laplacian(nx, ny):
    """Graph Laplacian for the sum of squared differences on 4-neighbor edges."""
    nodes = np.arange(nx * ny).reshape(ny, nx)
    L = np.zeros((nodes.size, nodes.size))
    for i, j in ((nodes[:, :-1], nodes[:, 1:]), (nodes[:-1], nodes[1:])):
        L[i, j] = L[j, i] = -1
    np.fill_diagonal(L, -L.sum(axis=1))
    return L


def fit_local_affine(pred, target, u, v, size, grid=(4, 3), smoothness=0.04, prior=0.004):
    """Robustly fit two smooth correction fields around the global IRLS model.

    Write z = a*p+b + (a*p)*ds + median(z)*dt. Both corrections are
    dimensionless so the Laplacian and the global prior are unit independent.
    Minimize a Huber loss on relative residuals. Use a symmetric depth
    denominator to bound leverage from erroneously small or distant anchors.
    """
    valid = (np.isfinite(pred) & np.isfinite(target) & np.isfinite(u) & np.isfinite(v)
             & (pred > 1e-4) & (target > 1e-4))
    p, z = pred[valid].astype(np.float64), target[valid].astype(np.float64)
    a, b, _ = robust_affine_align(p, z)
    if len(p) < 30:
        return Alignment(a, b)

    nx, ny = grid
    k = nx * ny
    idx, w = _basis(u[valid], v[valid], size, grid)
    ref = float(np.median(z))
    base = a * p + b
    denom = np.maximum(0.5 * (np.abs(base) + z), 0.1 * ref)
    rhs = (z - base) / denom
    # Each row touches only 8 coefficients, independent of grid size. Accumulate
    # just their outer products rather than forming a dense N x (2*nx*ny) design.
    columns = np.column_stack((idx, idx + k))
    X = np.column_stack((w * (a * p)[:, None], w * ref)) / denom[:, None]
    outer_idx = (columns[:, :, None] * (2 * k) + columns[:, None, :]).ravel()
    products = (X[:, :, None] * X[:, None, :]).reshape(len(p), 64)
    support = np.bincount(idx.ravel(), weights=w.ravel(), minlength=k)
    penalty = smoothness * _grid_laplacian(nx, ny)
    # A vertex with no data gets 21x the usual global-prior weight.
    penalty.flat[::k + 1] += prior * (1 + 20 / (1 + support))
    delta = np.zeros(2 * k)
    for step in range(6):
        residual = np.abs((X * delta[columns]).sum(axis=1) - rhs)
        cutoff = max(0.003, float(np.median(residual)))
        weights = np.minimum(1, cutoff / np.maximum(residual, 1e-8))
        if step >= 2:
            weights[residual > max(0.08, 6 * cutoff)] = 0
        H = np.bincount(outer_idx, (products * weights[:, None]).ravel(),
                        minlength=4 * k * k).reshape(2 * k, 2 * k)
        H[:k, :k] += penalty
        H[k:, k:] += penalty
        g = np.bincount(columns.ravel(), (X * (rhs * weights)[:, None]).ravel(), minlength=2 * k)
        ok, solution = cv2.solve(H, g[:, None], flags=cv2.DECOMP_CHOLESKY)
        if not ok or not np.isfinite(solution).all():
            return Alignment(a, b)
        delta = solution[:, 0]

    ds, dt = delta.reshape(2, ny, nx)
    # Limit the whole correction together, preserving its pivot and a positive
    # slope even for an ill-conditioned patch with almost constant depth.
    bound = np.maximum(1, np.maximum(np.abs(ds) / 0.65, np.abs(dt) / 0.5))
    field = np.stack((a * (1 + ds / bound), b + ref * dt / bound))
    return Alignment(a, b, field.astype(np.float32))


def _unit_normals(x, y, z):
    length = cv2.sqrt(x * x + y * y + z * z)
    bad = (length < 1e-10) | ~np.isfinite(length)
    length[bad] = 1
    normal = cv2.merge((x / length, y / length, z / length))
    normal[bad] = (0, 0, -1)
    return normal


def depth_to_normal(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Fit a local plane in inverse depth and orient its normal toward the camera.

    A perspective plane has affine inverse depth r. The binomially weighted
    5x5 slope filters below equal a local linear fit. Bilateral in log depth
    makes smoothing relative to range. Don't differentiate across silhouettes.
    """
    valid = np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 1e-6).astype(np.float32)
    smooth = cv2.bilateralFilter(cv2.log(safe), 5, 0.025, 2.0)
    r = cv2.exp(-smooth)
    r[~valid] = 0

    du = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=5, scale=1.0 / 128)
    dv = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=5, scale=1.0 / 128)
    # Both Sobel stencils see the entire window, including diagonal holes.
    jumps = cv2.morphologyEx(r, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0.06 * r
    du[jumps] = dv[jumps] = 0
    u = np.arange(depth.shape[1], dtype=np.float32) - float(K[0, 2])
    v = np.arange(depth.shape[0], dtype=np.float32) - float(K[1, 2])
    z = u * du + v[:, None] * dv - r
    return _unit_normals(-float(K[0, 0]) * du, -float(K[1, 1]) * dv, z)


def compute_depth_edges(depth: np.ndarray, rel_thresh: float = 0.06, dilate: bool = True) -> np.ndarray:
    """Mark both sides of 8-connected depth jumps and optionally dilate by one pixel."""
    d = np.asarray(depth, dtype=np.float32)
    valid = (d > 0) & np.isfinite(d)
    # A jump to *any* neighbor is equivalent to a jump to the min or max.
    lo = cv2.erode(np.where(valid, d, np.finfo(np.float32).max), None)
    hi = cv2.dilate(np.where(valid, d, 0), None)
    jump = ((d - lo > rel_thresh * np.maximum(lo, 1e-4)) |
            (hi - d > rel_thresh * np.maximum(d, 1e-4)))
    mask = (valid & jump).astype(np.uint8) * 255
    return cv2.dilate(mask, None) if dilate else mask


def resize_edges(edge, size):
    """Use any-positive coverage on shrink, so a thin barrier cannot vanish."""
    if edge.shape[::-1] == size:
        return edge
    if size[0] < edge.shape[1] or size[1] < edge.shape[0]:
        coverage = cv2.resize(edge.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        return (coverage > 0).astype(np.uint8) * 255
    return cv2.resize(edge, size, interpolation=cv2.INTER_NEAREST)


def find_image(scene_dir: Path, vid: int) -> Path:
    for ext in (".jpg", ".png"):
        p = scene_dir / "images" / f"{vid:08d}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing image for view {vid} in {scene_dir}")


@dataclass
class View:
    vid: int
    path: Path
    K: np.ndarray
    T_cw: np.ndarray
    dmin: float
    dmax: float
    original: tuple[int, int]
    size: tuple[int, int]

    @property
    def output_K(self):
        return scaled_intrinsics(self.K, self.original, self.size)


def read_view(scene, vid, max_edge):
    from PIL import Image

    path = find_image(scene, vid)
    # Header only. Inference will decode the images.
    with Image.open(path) as image:
        size = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            size = size[::-1]
    camera = read_cam(scene / "cams" / f"{vid:08d}_cam.txt")
    return View(vid, path, *camera, size, target_size(size, max_edge))


def _write_png(path, pixels):
    ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"Failed to encode {path}")
    with path.open("xb") as f:
        f.write(data)


def export_resized_scene(scene, dest, views, pool):
    """Lossless input for older LoadScene versions validating native dimensions."""
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "images").mkdir()
    (dest / "cams").mkdir()
    (dest / "pair.txt").write_bytes((scene / "pair.txt").read_bytes())

    def export(view):
        name = f"{view.vid:08d}"
        pixels = cv2.imread(str(view.path), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError(f"Cannot decode {view.path}")
        if view.size != view.original:
            pixels = cv2.resize(pixels, view.size)
        _write_png(dest / "images" / f"{name}.png", pixels)
        cam = f"{name}_cam.txt"
        tokens = (scene / "cams" / cam).read_text().split()
        lines = ["extrinsic", *(" ".join(tokens[i:i+4]) for i in range(1, 17, 4)),
                 "intrinsic", *(" ".join(map(str, row)) for row in view.output_K),
                 " ".join(tokens[27:])]
        (dest / "cams" / cam).write_text("\n".join(lines) + "\n")

    list(pool.map(export, views))


def _anchor_pixels(view, obs):
    u, v, z = obs[:3]
    src_size = obs[3] if len(obs) == 4 else view.original
    if min(src_size) <= 0:
        raise ValueError(f"Invalid source dimensions for view {view.vid}")
    w, h = view.size
    x = (u + 0.5) * w / src_size[0] - 0.5
    y = (v + 0.5) * h / src_size[1] - 0.5
    in_frame = (x >= -.5) & (x < w - .5) & (y >= -.5) & (y < h - .5)
    i = np.where(in_frame, x, 0).round().clip(0, w - 1).astype(np.int32)
    j = np.where(in_frame, y, 0).round().clip(0, h - 1).astype(np.int32)
    return i, j, z, in_frame & np.isfinite(z) & (z > 1e-4)


def _fit_depth(args, view, p, z, i, j, mask):
    if args.align == "local_affine":
        return fit_local_affine(p[mask], z[mask], i[mask], j[mask], view.size,
                                args.local_grid, args.local_smoothness, args.local_prior)
    solver = robust_affine_align if args.align == "affine" else robust_scale_align
    a, b, _ = solver(p[mask], z[mask])
    return Alignment(a, b)


def _holdout(args, view, count):
    rng = np.random.default_rng(args.holdout_seed + view.vid)
    split = np.zeros(count, dtype=bool)
    split[rng.permutation(count)[:round(args.holdout_fraction * count)]] = True
    return split


def align_depth(raw, view, obs, args):
    """Evaluate validation fits independently, then refit the production field."""
    metrics = {"med_rel_err": None, "train_med_rel_err": None, "heldout_med_rel_err": None,
               "n_sparse": 0, "n_train": 0, "n_heldout": 0}
    alignment = Alignment(1.0, 0.0)
    if obs is None:
        obs = load_anchor_fallback(args.master_run, view.vid, *view.original)
    if obs is not None:
        i, j, z, finite = _anchor_pixels(view, obs)
        p = raw[j, i]
        valid = finite & (p > 1e-4) & np.isfinite(p)
        metrics["n_sparse"] = int(valid.sum())

        def fit(mask):
            return _fit_depth(args, view, p, z, i, j, mask)

        def error(model, mask):
            estimate = model.predict(p[mask], i[mask], j[mask], view.size)
            return round(float(np.median(np.abs(estimate - z[mask]) / z[mask])), 7)

        if args.holdout_fraction:
            # Split before validity filtering for the same test IDs in every mode.
            split = _holdout(args, view, len(z))
            train, test = valid & ~split, valid & split
            if train.sum() >= 10 and test.any():
                check = fit(train)
                metrics.update(n_train=int(train.sum()), n_heldout=int(test.sum()),
                               train_med_rel_err=error(check, train),
                               heldout_med_rel_err=error(check, test))
        if valid.sum() >= 10:
            alignment = fit(valid)
            metrics["med_rel_err"] = error(alignment, valid)

    metrics.update(scale=round(alignment.scale, 6), shift=round(alignment.shift, 6))
    if alignment.field is not None:
        scales, shifts = alignment.field
        metrics.update(scale_range=[float(scales.min()), float(scales.max())],
                       shift_range=[float(shifts.min()), float(shifts.max())])
    depth = alignment.apply(raw)
    valid = (np.isfinite(depth) & (depth >= view.dmin) & (depth <= view.dmax) & (raw > 0))
    depth[~valid] = 0
    med = metrics["med_rel_err"]
    quality = 1.0 if med is None else float(np.clip(1 - (med - 0.05) / 0.25, 0.15, 1))
    metrics.update(view_id=view.vid, size=view.size, align_q=round(quality, 4),
                   valid_ratio=round(float(valid.mean()), 4))
    return depth, valid, quality, metrics


def da3_class(args):
    import types
    for _mod in ("moviepy", "moviepy.editor", "evo", "evo.core", "pycolmap"):
        if _mod not in sys.modules:
            sys.modules[_mod] = types.ModuleType(_mod)
    if "depth_anything_3.utils.pose_align" not in sys.modules:
        _pa = types.ModuleType("depth_anything_3.utils.pose_align")
        _pa.align_poses_umeyama = None
        sys.modules["depth_anything_3.utils.pose_align"] = _pa
    if "depth_anything_3.utils.export" not in sys.modules:
        _exp = types.ModuleType("depth_anything_3.utils.export")
        _exp.export = lambda *a, **kw: None
        sys.modules["depth_anything_3.utils.export"] = _exp
    if args.da3_repo is not None:
        sys.path.insert(0, str(args.da3_repo / "src"))
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3


def moge_class(args):
    if args.moge_repo is not None:
        sys.path.insert(0, str(args.moge_repo))
        utils3d_dir = args.moge_repo.parent / "utils3d-moge"
        if utils3d_dir.is_dir():
            sys.path.insert(0, str(utils3d_dir))
    if args.moge_version == 2:
        from moge.model.v2 import MoGeModel
    else:
        from moge.model.v1 import MoGeModel

    return MoGeModel


def _assign_checkpoint(cls, config, state):
    """Construct a model without filling large matrices that will be replaced."""
    import torch

    # DINO reads scalar drop-path schedules during construction, so a blanket
    # meta device context fails. Redirect only uninitialized allocations. This
    # mode is thread-local: MoGe can load while the producer is running DA3.
    class EmptyWeights(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.empty and kwargs.get("device") is None:
                kwargs = dict(kwargs, device="meta")
            return func(*args, **kwargs)

    with EmptyWeights():
        model = cls(**config)
    # Safetensors stores a shared parameter only once (the DA3 auxiliary
    # layer norm, for example). Restore only aliases proven by object identity.
    params = model.state_dict(keep_vars=True)
    aliases = {id(x): name for name, x in params.items() if name in state}
    for name, x in params.items():
        if name not in state and id(x) in aliases:
            state[name] = state[aliases[id(x)]]
        if name in state and state[name].dtype != x.dtype:
            raise ValueError(f"checkpoint dtype mismatch for {name}")
    model.load_state_dict(state, strict=True, assign=True)
    if any(x.is_meta for x in model.buffers()):
        raise ValueError("checkpoint left an uninitialized model buffer")
    return model


def _load_model(cls, location, fast_local, *, da3=False):
    if not fast_local:
        return cls.from_pretrained(location)
    path = Path(location)
    if da3:
        from safetensors.torch import load_file
        config = json.loads((path / "config.json").read_text())
        state = load_file(str(path / "model.safetensors"), device="cpu")
        model = _assign_checkpoint(cls, config, state)
        # The generator consumes depth and confidence, never the RGB preview.
        if hasattr(model, "_add_processed_images"):
            model._add_processed_images = lambda prediction, imgs_cpu: prediction
        return model
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return _assign_checkpoint(cls, checkpoint["model_config"], checkpoint["model"])


class _LocalBlockCache:
    """Reuse two identical inputs of one *per-image* DINOv2 block in eval mode."""

    def __init__(self):
        self.tokens = self.output = self.prefix = None
        self.hits = 0

    def before(self, block, inputs, kwargs):
        import torch

        self.prefix = None
        if (block.training or torch.is_grad_enabled() or len(inputs) != 1
                or any(value is not None for value in kwargs.values())):
            self.tokens = self.output = None
            return
        x = inputs[0]
        # Run partial final windows and any other layout at the original batch size.
        if (not torch.is_tensor(x) or x.ndim != 3 or x.size(0) != 4
                or x.dtype != torch.float32 or x.layout != torch.strided
                or not x.is_contiguous()):
            self.tokens = self.output = None
            return
        # Match actual tokens, including positional embeddings and signed zeros.
        prev_output = self.output
        self.output = None
        if (self.tokens is not None and prev_output is not None
                and x.device == self.tokens.device
                and torch.equal(x[:2].view(torch.int32), self.tokens.view(torch.int32))):
            self.prefix = prev_output
            self.hits += 1
        self.tokens = x[2:].clone()
        if self.prefix is not None:
            return (x[2:],), kwargs

    def after(self, block, inputs, output):
        import torch

        if self.tokens is None:
            return
        # DA3 writes camera tokens in place after the local prefix. Keep an
        # independent copy and restore the full window before returning.
        self.output = output[-2:].clone()
        if self.prefix is not None:
            result = torch.cat((self.prefix, output), dim=0)
            self.prefix = None
            return result


def _cache_da3_blocks(stack, model, args):
    if (args.mode != "da3_moge_fast" or not args.fast_local
            or (args.chunk_size, args.stride) != (4, 2)):
        return []
    backbone = getattr(getattr(model, "model", None), "backbone", None)
    encoder = getattr(backbone, "pretrained", None)
    blocks = getattr(encoder, "blocks", ())
    # Only this local prefix precedes camera conditioning, rotary positions
    # and global attention in the validated DA3-LARGE architecture.
    if (getattr(backbone, "name", None) != "vitl" or getattr(encoder, "alt_start", None) != 8
            or getattr(encoder, "rope_start", None) != 8 or len(blocks) != 24):
        return []
    caches = []
    for index in range(encoder.alt_start):
        block = blocks[index]
        cache = _LocalBlockCache()
        stack.callback(block.register_forward_pre_hook(cache.before, with_kwargs=True).remove)
        stack.callback(block.register_forward_hook(cache.after).remove)
        caches.append(cache)
    return caches


def run_da3_chunks(model, views, args):
    """Release a view as soon as its last overlapping prediction arrives."""
    import torch

    n = len(views)
    pending = {}
    for start in range(0, n, args.stride):
        end = min(n, start + args.chunk_size)
        chunk = views[start:end]
        print(f"  [DA3] views [{start}:{end}] / {n}", flush=True)
        with torch.no_grad():
            pred = model.inference(
                image=[str(v.path) for v in chunk],
                extrinsics=np.stack([v.T_cw for v in chunk]).astype(np.float32),
                intrinsics=np.stack([v.K for v in chunk]).astype(np.float32),
                align_to_input_ext_scale=False, process_res=args.process_res, use_ray_pose=False,
            )
        conf = pred.conf if pred.conf is not None else np.ones_like(pred.depth)
        for i, pair in enumerate(zip(pred.depth, conf), start):
            pending.setdefault(i, []).append(pair)
        for i in range(start, n if end == n else start + args.stride):
            yield views[i], pending.pop(i)
        if end == n:
            break


def _moge_batches(views, batch_size, max_edge):
    batch = []
    for view in views:
        size = target_size(view.original, max_edge)
        if batch and (len(batch) == batch_size or size != batch[0][1]):
            yield batch
            batch = []
        batch.append((view, size))
    if batch:
        yield batch


def _weak_fraction(view):
    """8-bit texture proxy on a quarter-size grayscale decode, independent of GT."""
    gray = cv2.imread(str(view.path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None:
        raise ValueError(f"Cannot decode {view.path}")
    gray = gray.astype(np.float32)
    mean = cv2.blur(gray, (3, 3))
    return float(np.mean(cv2.blur(gray * gray, (3, 3)) - mean * mean < 16.0))


def _moge_rgb(view, size):
    bgr = cv2.imread(str(view.path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode {view.path}")
    if size != view.original:
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_moge(model, views, args, device, pool):
    """Prefetch one batch. Keep v2 camera normals independent of depth alignment."""
    import torch

    fast = args.mode == "da3_moge_fast"
    batches = iter(_moge_batches(views, args.moge_batch_size if fast else 1,
                                 args.moge_max_edge if fast else 0))

    def prepare():
        return [(v, pool.submit(_moge_rgb, v, size)) for v, size in next(batches, [])]

    batch = prepare()
    count = 0
    while batch:
        images = np.stack([future.result() for _, future in batch])
        upcoming = prepare()
        fovs = [np.degrees(2 * np.arctan(0.5 * v.original[0] / v.K[0, 0])) for v, _ in batch]
        inp = torch.from_numpy(images).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
        with torch.inference_mode():
            out = model.infer(inp.div_(255), fov_x=torch.tensor(fovs, device=device, dtype=torch.float32),
                              resolution_level=6, num_tokens=args.moge_tokens if fast else None,
                              force_projection=False, use_fp16=False)
            depth = out["depth"]
            valid = torch.isfinite(depth) & (depth > 0)
            if out.get("mask") is not None:
                valid &= out["mask"]
            depths = depth.masked_fill(~valid, 0).float().cpu().numpy()
            normals = None
            if args.moge_version == 2:
                if out.get("normal") is None:
                    raise ValueError("MoGe v2 requires a -normal checkpoint")
                normals = out["normal"].masked_fill(~valid[..., None], 0).float().cpu().numpy()
        for k, (view, _) in enumerate(batch):
            yield view, depths[k] if normals is None else (depths[k], normals[k])
        count += len(batch)
        if count % 24 == 0 or count == len(views):
            print(f"  [MoGe] {count}/{len(views)}", flush=True)
        batch = upcoming


def _bounded_map(pool, limit, fn, inputs):
    """Bound queued work, propagate worker failures and preserve pair.txt order."""
    pending = deque()
    for item in inputs:
        if len(pending) == limit:
            yield pending.popleft().result()
        pending.append(pool.submit(fn, *item))
    while pending:
        yield pending.popleft().result()


def _timed(inputs, times, key):
    # Measure the producer, excluding waits on the bounded CPU queue.
    start = time.perf_counter()
    for item in inputs:
        times[key] += time.perf_counter() - start
        yield item
        start = time.perf_counter()
    times[key] += time.perf_counter() - start


def _merge(maps, size):
    # Typical overlap is one or two chunks. Avoid stacking full-resolution
    # views just to take a median of one value or the mean of two.
    resized = []
    for data in maps:
        data = np.asarray(data, np.float32)
        resized.append(cv2.resize(data, size) if data.shape[::-1] != size else data)
    if len(resized) == 1:
        return resized[0]
    if len(resized) == 2:
        return cv2.addWeighted(resized[0], 0.5, resized[1], 0.5, 0)
    return np.median(np.stack(resized), axis=0)


def _fuse_aligned(windows):
    """Robust consensus around the best calibrated measurement on each ray.

    A DA3 window has its own baseline normalization. Only depths already in
    scene units enter here. Use a measured layer as pivot to avoid interpolating
    a third surface at a foreground/background disagreement.
    """
    first = windows[0][0]
    # A pixel depends only on the windows at that pixel. Keep the sparse
    # validation vectors intact and bound the scratch for dense predictions.
    if first.ndim != 2 or first.shape[0] <= 32:
        return _fuse_region(windows)
    depth, agreement = np.empty_like(first), np.empty_like(first)
    for start in range(0, first.shape[0], 32):
        region = slice(start, start + 32)
        block = [(d[region], w[region]) for d, w in windows]
        depth[region], agreement[region] = _fuse_region(block)
    return depth, agreement


def _fuse_region(windows):
    best = np.zeros_like(windows[0][0])
    pivot = np.zeros_like(best)
    for depth, weight in windows:
        take = weight > best
        np.copyto(pivot, depth, where=take)
        np.maximum(best, weight, out=best)
    total = np.zeros_like(best)
    mass = np.zeros_like(best)
    support = np.zeros_like(best)
    scale = np.maximum(0.025 * pivot, 1e-6)
    for depth, weight in windows:
        residual = np.minimum(np.abs(depth - pivot) / scale, 1.)
        robust = weight * np.square(1. - np.square(residual))
        total += robust * depth
        mass += robust
        support += weight
    np.divide(total, mass, out=total, where=mass > 0)
    # A discrepant window loses influence and lowers the output confidence.
    np.divide(mass, support, out=mass, where=support > 0)
    return total, mass


def align_windows(view, pairs, args, obs):
    """Fit all overlapping predictions independently with a common holdout."""
    if obs is None:
        obs = load_anchor_fallback(args.master_run, view.vid, *view.original)
    if obs is None:
        obs = (np.empty(0),) * 3
    i, j, z, finite = _anchor_pixels(view, obs)
    split = _holdout(args, view, len(z))
    windows, validation, fits = [], [], []
    for depth, confidence in pairs:
        raw = _merge((depth,), view.size)
        samples = raw[j, i]
        valid = finite & (samples > 1e-4) & np.isfinite(samples)
        if valid.sum() < 10:
            continue
        conf = _merge((confidence,), view.size)
        conf = np.where(np.isfinite(conf) & (conf > 0), conf, 0).astype(np.float32)

        def fit(mask, dense):
            model = _fit_depth(args, view, samples, z, i, j, mask)
            estimate = model.predict(samples, i, j, view.size)
            err = float(np.median(np.abs(estimate[mask] - z[mask]) / z[mask]))
            aligned = model.apply(raw) if dense else estimate
            keep = ((aligned >= view.dmin) & (aligned <= view.dmax) &
                    ((raw > 0) if dense else valid))
            weight = np.where(keep, conf if dense else conf[j, i], 0) / (1 + (err / .02)**2)
            return (np.where(keep, aligned, 0), weight), (model.scale, model.shift, err)

        if split.any() and (valid & ~split).sum() >= 10:
            validation.append(fit(valid & ~split, False)[0])
        dense, alignment = fit(valid, True)
        windows.append(dense)
        fits.append(dict(zip(("scale", "shift", "med_rel_err"), alignment)))
    if windows:
        d, agreement = _fuse_aligned(windows)
    else:
        # No metric evidence. Never blend uncalibrated chunks or report full
        # confidence for a depth map with an arbitrary scale.
        d = np.zeros(view.size[::-1], dtype=np.float32)
        agreement = d
    valid = d > 0

    def error(pred, mask):
        mask = mask & finite & (pred > 0)
        err = np.abs(pred[mask] - z[mask]) / z[mask]
        return (int(mask.sum()), round(float(np.median(err)), 7) if err.size else None)

    n, med = error(d[j, i], finite)
    check = _fuse_aligned(validation)[0] if validation else np.zeros_like(z)
    nt, train = error(check, ~split)
    nh, held = error(check, split)
    quality = 0. if med is None else float(np.clip(1 - (med - .05) / .25, .15, 1))
    stats = dict(view_id=view.vid, size=view.size, n_sparse=n, n_train=nt, n_heldout=nh,
                 med_rel_err=med, train_med_rel_err=train, heldout_med_rel_err=held,
                 align_q=round(quality, 4), valid_ratio=round(float(valid.mean()), 4),
                 window_count=len(pairs), window_fits=fits,
                 mean_agreement=round(float(agreement.mean()), 4))
    return d, valid, quality, stats, agreement


@dataclass
class Deferred:
    """Only network-size confidence, a packed mask and optional edges survive DA3."""
    stats: dict
    confidence: tuple
    samples: np.ndarray
    valid: np.ndarray
    quality: float
    edges: np.ndarray | None


def _save_geometry(directory, vid, normal, edge):
    write_dmb(directory / f"{vid:08d}_normal.dmb", normal)
    _write_png(directory / f"{vid:08d}_edge.png", edge)


def _save_conf(directory, vid, conf, valid, stats):
    write_dmb(directory / f"{vid:08d}_conf.dmb", conf)
    stats["conf_mean"] = round(float(conf.sum(dtype=np.float64) / max(1, valid.sum())), 4)


def _model_normals(depth, view):
    # Fit normals at the network's own pixel pitch. Differentiating an
    # upsampled depth, or the bilinear calibration field, can introduce
    # artificial stair steps or cell seams into otherwise smooth surfaces.
    K = scaled_intrinsics(view.K, view.original, depth.shape[::-1])
    normals = depth_to_normal(depth, K)
    if depth.shape[::-1] != view.size:
        normals = _unit_normals(*cv2.split(cv2.resize(normals, view.size)))
    return normals


def _post_da3(view, pairs, args, sparse, combined):
    depths, confs = zip(*pairs)
    if args.align_windows:
        d, valid, quality, stats, agreement = align_windows(view, pairs, args, sparse.get(view.vid))
        native = depths[0].shape[::-1]
        # Keep the streaming memory bound: don't retain a full confidence map per view.
        conf = _merge(confs, native)
        confs = (np.nan_to_num(conf, nan=0., posinf=0., neginf=0.) *
                 cv2.resize(agreement, native, interpolation=cv2.INTER_AREA),)
    else:
        raw = _merge(depths, view.size)
        d, valid, quality, stats = align_depth(raw, view, sparse.get(view.vid), args)
        # One non-finite prediction must not poison the scene-wide percentiles.
        confs = tuple(np.nan_to_num(c, nan=0., posinf=0., neginf=0.)
                      if not np.isfinite(c).all() else c for c in confs)
    edge = compute_depth_edges(d)
    # Compute edges on the output grid, but fit normals at the model resolution.
    model_depth = None
    if args.mode in ("da3_analytic", "da3_moge_fast"):
        native = depths[0].shape[::-1]
        if args.align_windows:
            model_depth = cv2.resize(d, native, interpolation=cv2.INTER_NEAREST)
        else:
            model_depth = raw if native == view.size else _merge(depths, native)
    stats["edge_ratio"] = round(float(np.count_nonzero(edge) / edge.size), 4)
    write_dmb(args.out / f"{view.vid:08d}_depth.dmb", d)
    if not combined or args.also_save_da3_dir:
        if model_depth is None:
            normal = depth_to_normal(d, view.output_K)
        else:
            normal = _model_normals(model_depth, view)
            normal[~valid] = (0, 0, -1)
        if not combined:
            _save_geometry(args.out, view.vid, normal, edge)
        if args.also_save_da3_dir:
            write_dmb(args.also_save_da3_dir / f"{view.vid:08d}_depth.dmb", d)
            _save_geometry(args.also_save_da3_dir, view.vid, normal, edge)
    # Preserve the original scene-wide confidence percentiles exactly. Do not
    # retain full-size depth, normals or raw upsampled confidence for all views.
    samples = _merge(confs, view.size).ravel()[::16].copy()
    return Deferred(stats, confs, samples, np.packbits(valid), quality, edge if combined else None)


def _finish_conf(view, saved, limits, args):
    lo, hi = limits
    conf = _merge(saved.confidence, view.size) - float(lo)
    conf /= max(1e-4, hi - lo)
    np.clip(conf, 0, 1, out=conf)
    conf *= saved.quality
    valid = np.unpackbits(saved.valid, count=conf.size).reshape(conf.shape).view(bool)
    conf[~valid] = 0
    _save_conf(args.out, view.vid, conf, valid, saved.stats)
    if args.also_save_da3_dir:
        write_dmb(args.also_save_da3_dir / f"{view.vid:08d}_conf.dmb", conf)
    return saved.stats


def _direct_normals(normal, view):
    """Convert valid camera-space predictions to unit normals facing the camera."""
    n = np.asarray(normal, dtype=np.float32)
    if n.ndim != 3 or n.shape[-1] != 3:
        raise ValueError("expected an HxWx3 MoGe normal map")
    n = np.where(np.isfinite(n).all(axis=-1, keepdims=True), n, 0.)
    if n.shape[1::-1] != view.size:
        n = cv2.resize(n, view.size, interpolation=cv2.INTER_LINEAR)
    n = _unit_normals(*cv2.split(n))
    K = view.output_K
    x = (np.arange(view.size[0], dtype=np.float32) - K[0, 2]) / K[0, 0]
    y = (np.arange(view.size[1], dtype=np.float32) - K[1, 2]) / K[1, 1]
    n[n[..., 0] * x + n[..., 1] * y[:, None] + n[..., 2] > 0] *= -1
    return n


def _post_moge(view, d, args, sparse, saved, limits):
    if args.moge_version == 2:
        d, raw_normal = d
        normal = _direct_normals(raw_normal, view)
    else:
        normal = _model_normals(d, view)
    d_full = d if d.shape[::-1] == view.size else cv2.resize(d, view.size, interpolation=cv2.INTER_LINEAR)
    edge = compute_depth_edges(d_full)
    if saved is not None:
        stats = _finish_conf(view, saved, limits, args)
        if args.also_save_da3_dir:
            stats["da3_edge_ratio"] = stats["edge_ratio"]
        edge = cv2.max(edge, saved.edges)
    else:
        raw = cv2.resize(d, view.size, interpolation=cv2.INTER_NEAREST)
        aligned, valid, q, stats = align_depth(raw, view, sparse.get(view.vid), args)
        write_dmb(args.out / f"{view.vid:08d}_depth.dmb", aligned)
        _save_conf(args.out, view.vid, valid.astype(np.float32) * q, valid, stats)
        edge = cv2.max(edge, compute_depth_edges(aligned))
    _save_geometry(args.out, view.vid, normal, edge)
    stats["edge_ratio"] = round(float(np.count_nonzero(edge) / edge.size), 4)
    return stats


def generate(views, sparse_future, args, pool, device):
    import torch

    moge_views = views if args.mode in ("moge", "da3_moge", "da3_moge_fast") else []
    weak = {}
    if args.moge_min_weak_fraction:
        weak = {v.vid: ratio for v, ratio in zip(views, pool.map(_weak_fraction, views))}
        moge_views = [v for v in views if weak[v.vid] >= args.moge_min_weak_fraction]
        print(f"[MoGe] selected {len(moge_views)}/{len(views)} views", flush=True)
    moge_ids = {v.vid for v in moge_views}
    limit = 2 * args.workers
    deferred = {}
    limits = None

    before_import = time.perf_counter()
    DepthAnything3 = da3_class(args) if args.mode != "moge" else None
    defer_moge = bool(moge_views) and args.fast_local and args.mode == "da3_moge_fast"
    MoGeModel = moge_class(args) if moge_views and not defer_moge else None
    times = {"da3_sec": 0.0, "moge_sec": 0.0, "model_import_sec": time.perf_counter() - before_import}

    def load_moge_cpu():
        start = time.perf_counter()
        print(f"[MoGe] loading {args.moge_model} on CPU", flush=True)
        cls = moge_class(args) if defer_moge else MoGeModel
        cpu_model = _load_model(cls, args.moge_model, args.fast_local)
        return cpu_model, time.perf_counter() - start

    # Read and construct the large ViT-L checkpoint on the host during DA3.
    # Only the producer thread touches CUDA, and only one model occupies VRAM.
    preloaded = None
    if moge_views and args.mode == "da3_moge_fast" and not defer_moge:
        preloaded = pool.submit(load_moge_cpu)
    if DepthAnything3 is not None:
        start = time.perf_counter()
        print(f"[DA3] loading {args.da3_model} on {device}", flush=True)
        model = _load_model(DepthAnything3, args.da3_model, args.fast_local, da3=True)
        model = model.to(device=device).eval()
        # Sparse alignment replaces DA3's optional pose alignment. Bypass autocast
        # on Pascal SM61, whose FP16 ALUs are much slower than FP32.
        model._align_to_input_extrinsics_intrinsics = lambda ex, K, pred, *a, **kw: pred
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 7:
            model._run_model_forward = model.model.__call__
        times["da3_load_sec"] = times["da3_sec"] = time.perf_counter() - start
        # Finish constructing DA3 before the worker imports MoGe and its CPU
        # dependencies. This overlaps both import and weight loading with DA3.
        if defer_moge:
            preloaded = pool.submit(load_moge_cpu)
        chunks = _timed(run_da3_chunks(model, views, args), times, "da3_sec")

        def post_da3(view, pairs):
            return _post_da3(view, pairs, args, sparse_future.result(), view.vid in moge_ids)

        # DA3 delivers a burst, unlike the smaller MoGe batches. Leave room
        # for one complete chunk of network-sized predictions so that the
        # next forward pass need not wait on the first few disk writes.
        with ExitStack() as hooks:
            caches = _cache_da3_blocks(hooks, model, args)
            for item in _bounded_map(pool, max(args.chunk_size, limit), post_da3, chunks):
                deferred[item.stats["view_id"]] = item
            times["da3_reused_block_views"] = 2 * sum(cache.hits for cache in caches)
        del caches, model
        torch.cuda.empty_cache()
        samples = np.concatenate([item.samples for item in deferred.values()])
        limits = np.percentile(samples, [5, 95], overwrite_input=True)
        del samples
        print(f"[DA3] done in {times['da3_sec']:.2f}s", flush=True)

    stats = []
    if moge_views:
        start = time.perf_counter()
        model, times["moge_cpu_load_sec"] = preloaded.result() if preloaded else load_moge_cpu()
        model = model.to(device=device).eval()
        times["moge_load_sec"] = times["moge_sec"] = time.perf_counter() - start
        batches = _timed(run_moge(model, moge_views, args, device, pool), times, "moge_sec")

        def post_moge(view, depth):
            return _post_moge(view, depth, args, sparse_future.result(), deferred.get(view.vid), limits)

        stats = list(_bounded_map(pool, limit, post_moge, batches))
        print(f"[MoGe] done in {times['moge_sec']:.2f}s", flush=True)
    if len(moge_views) < len(views):
        inputs = ((v, deferred[v.vid], limits, args) for v in views if v.vid not in moge_ids)
        stats.extend(_bounded_map(pool, limit, _finish_conf, inputs))
    if weak:
        # The confidence percentiles still use ALL views, including skipped
        # ones. Return results in pair.txt order, independent of batch order.
        by_id = {row["view_id"]: row for row in stats}
        stats = [by_id[v.vid] for v in views]
        for v, row in zip(views, stats):
            row.update(weak_fraction=weak[v.vid],
                       normal_source="moge" if v.vid in moge_ids else "da3_analytic")
    return stats, times


def parse_grid(value):
    try:
        nx, ny = map(int, value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected COLSxROWS, e.g. 4x3") from None
    # Each worker solves a dense system of order 2*nx*ny.
    if min(nx, ny) < 2 or nx * ny > 512:
        raise argparse.ArgumentTypeError("need at least 2 nodes per axis, at most 512 total")
    return nx, ny


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    fast_modes = ("da3_analytic", "da3_moge_fast")
    ap.add_argument("--mode", choices=("da3", "moge", "da3_moge", *fast_modes), required=True)
    ap.add_argument("--da3-repo", type=Path)
    ap.add_argument("--moge-repo", type=Path)
    ap.add_argument("--da3-model", default="depth-anything/DA3-BASE")
    ap.add_argument("--moge-model", default="Ruicheng/moge-vitl")
    ap.add_argument("--moge-version", choices=(1, 2), type=int, default=1)
    ap.add_argument("--fast-local", action="store_true",
                    help="Load local DA3 safetensors / MoGe .pt directly (PyTorch >= 2.1)")
    ap.add_argument("--align-windows", action="store_true",
                    help="Fit each DA3 window to scene anchors before robust overlap fusion")
    ap.add_argument("--also-save-da3-dir", type=Path)
    ap.add_argument("--colmap-dir", type=Path)
    ap.add_argument("--master-run", type=Path)
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--chunk-size", type=int, help="DA3 window size (local fast 4, otherwise 16)")
    ap.add_argument("--stride", type=int, help="DA3 window step (local fast 2, otherwise 12)")
    ap.add_argument("--align", choices=["scale", "affine", "local_affine"],
                    help="default local_affine for the two fast modes, otherwise affine")
    ap.add_argument("--local-grid", type=parse_grid, default=(4, 3), help="COLSxROWS, default 4x3")
    ap.add_argument("--local-smoothness", type=float, default=0.04)
    ap.add_argument("--local-prior", type=float, default=0.004)
    ap.add_argument("--max-edge", type=int, default=0, help="output long edge, 0 keeps input size")
    ap.add_argument("--resized-scene", type=Path, help="also export matching images and cams to a new directory")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--holdout-fraction", type=float, default=0,
                    help="fraction excluded in a separate validation fit, e.g. 0.2")
    ap.add_argument("--holdout-seed", type=int, default=42)
    ap.add_argument("--moge-batch-size", type=int, default=4, help="da3_moge_fast batch size (4)")
    ap.add_argument("--moge-max-edge", type=int, default=504, help="da3_moge_fast input cap (504)")
    ap.add_argument("--moge-tokens", type=int, default=512, help="da3_moge_fast ViT token budget (512)")
    ap.add_argument("--moge-min-weak-fraction", type=float, default=0.,
                    help="Preview only: use MoGe where the weak-texture fraction reaches this "
                         "threshold (0..1, 0 runs every view). Only for da3_moge_fast.")
    args = ap.parse_args(argv)
    if not 0 <= args.moge_min_weak_fraction <= 1:
        ap.error("--moge-min-weak-fraction must be in [0, 1]")
    if args.moge_min_weak_fraction and args.mode != "da3_moge_fast":
        ap.error("--moge-min-weak-fraction requires --mode da3_moge_fast")
    local_fast = args.fast_local and args.mode == "da3_moge_fast"
    if args.chunk_size is None:
        args.chunk_size = 4 if local_fast else 16
    if args.stride is None:
        args.stride = 2 if local_fast else 12
    if args.fast_local:
        if args.mode != "moge" and not all((Path(args.da3_model) / name).is_file()
                                           for name in ("config.json", "model.safetensors")):
            ap.error("--fast-local requires --da3-model with config.json and model.safetensors")
        if args.mode not in ("da3", "da3_analytic") and not Path(args.moge_model).is_file():
            ap.error("--fast-local requires a local --moge-model checkpoint")
    if args.align_windows and args.mode == "moge":
        ap.error("--align-windows requires a DA3 mode")
    if args.align is None:
        args.align = "local_affine" if args.mode in fast_modes else "affine"
    if not 1 <= args.stride <= args.chunk_size or args.process_res < 1:
        ap.error("need 1 <= stride <= chunk-size and positive process-res")
    if not 0 <= args.max_edge <= 65535 or args.max_edge == 1:
        ap.error("max-edge must be 0 or 2..65535")
    if min(args.workers, args.moge_batch_size, args.moge_tokens, args.moge_max_edge) < 1:
        ap.error("workers, moge-batch-size, moge-tokens and moge-max-edge must be positive")
    if not 0 <= args.holdout_fraction < 1 or args.holdout_seed < 0:
        ap.error("need 0 <= holdout-fraction < 1 and a nonnegative holdout-seed")
    if not (0 <= args.local_smoothness < np.inf and 0 < args.local_prior < np.inf):
        ap.error("local-smoothness must be nonnegative and local-prior must be positive")
    if args.also_save_da3_dir and args.also_save_da3_dir.resolve() == args.out.resolve():
        ap.error("also-save-da3-dir must differ from out")
    if args.resized_scene:
        dest = args.resized_scene.resolve()
        outputs = (args.out, args.also_save_da3_dir)
        if dest.exists() or any(p and p.resolve().is_relative_to(dest) for p in outputs):
            ap.error("resized-scene must be a new directory separate from the prior outputs")
    return args


def make_report(args, stats, times):
    def percentile(key, q=50):
        vals = [s[key] for s in stats if s[key] is not None]
        return round(float(np.percentile(vals, q)), 7) if vals else None

    report = {
        "scene": str(args.scene), "mode": args.mode,
        "da3_model": args.da3_model if args.mode != "moge" else None,
        "moge_model": args.moge_model if args.mode not in ("da3", "da3_analytic") else None,
        "align": args.align, "views": len(stats),
        "align_windows": args.align_windows, "moge_version": args.moge_version,
        "max_edge": args.max_edge, "workers": args.workers,
        "process_res": args.process_res, "chunk_size": args.chunk_size, "stride": args.stride,
        "holdout_fraction": args.holdout_fraction, "holdout_seed": args.holdout_seed,
        "n_sparse": sum(s["n_sparse"] for s in stats),
        "n_train": sum(s["n_train"] for s in stats),
        "n_heldout": sum(s["n_heldout"] for s in stats),
        "median_sparse_rel_err": percentile("med_rel_err"),
        "p90_sparse_rel_err": percentile("med_rel_err", 90),
        "median_train_sparse_rel_err": percentile("train_med_rel_err"),
        "median_heldout_sparse_rel_err": percentile("heldout_med_rel_err"),
        "p90_heldout_sparse_rel_err": percentile("heldout_med_rel_err", 90),
        "mean_valid_ratio": round(float(np.mean([s["valid_ratio"] for s in stats])), 4),
        "mean_edge_ratio": round(float(np.mean([s["edge_ratio"] for s in stats])), 4),
        **{k: round(v, 3) for k, v in times.items()},
        "per_view": stats,
    }
    if args.align == "local_affine":
        report.update(local_grid=args.local_grid, local_smoothness=args.local_smoothness,
                      local_prior=args.local_prior)
    if args.mode == "da3_moge_fast":
        report.update(moge_batch_size=args.moge_batch_size, moge_max_edge=args.moge_max_edge,
                      moge_tokens=args.moge_tokens)
    if args.fast_local:
        report["fast_local"] = True
    if args.moge_min_weak_fraction:
        report.update(moge_min_weak_fraction=args.moge_min_weak_fraction,
                      moge_views=sum(s["normal_source"] == "moge" for s in stats))
    return report


def _prepare_outputs(args, ids):
    directories = [args.out]
    if args.also_save_da3_dir and args.mode != "moge":
        directories.append(args.also_save_da3_dir)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        names = [f"{vid:08d}_{suffix}" for vid in ids
                 for suffix in ("depth.dmb", "normal.dmb", "conf.dmb", "edge.png")]
        for name in ["prior_report.json", *names]:
            path = directory / name
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Prior output already exists: {path}")


def main() -> None:
    args = parse_args()
    import torch

    start = time.perf_counter()
    cv2.setNumThreads(1)
    ids = read_pair_ids(args.scene / "pair.txt")
    _prepare_outputs(args, ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Submit first so that even a one-thread pool has no dependencies on
        # work queued behind a post-processing task.
        sparse_future = pool.submit(load_observations, args, ids)
        inputs = ((args.scene, vid, args.max_edge) for vid in ids)
        views = list(_bounded_map(pool, 2 * args.workers, read_view, inputs))
        setup_sec = time.perf_counter() - start
        stats, times = generate(views, sparse_future, args, pool, device)
        if device.type == "cuda":
            times["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            times["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        times["total_sec"] = time.perf_counter() - start
        times["setup_sec"] = setup_sec
        # Producer timing includes weight loading and pre-processing. Count
        # only CPU work that extends the critical path beyond those stages.
        times["unoverlapped_sec"] = times["total_sec"] - times["da3_sec"] - times["moge_sec"]
        times["exposed_post_sec"] = times["unoverlapped_sec"] - setup_sec - times["model_import_sec"]
        if args.resized_scene:
            t = time.perf_counter()
            export_resized_scene(args.scene, args.resized_scene, views, pool)
            times["resized_scene_sec"] = time.perf_counter() - t

    report = make_report(args, stats, times)
    with (args.out / "prior_report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if args.also_save_da3_dir and args.mode != "moge":
        side = [dict(s, edge_ratio=s.get("da3_edge_ratio", s["edge_ratio"])) for s in stats]
        if args.moge_min_weak_fraction:
            for row in side:
                row["normal_source"] = "da3_analytic"
        r2 = make_report(args, side, times)
        r2.update(mode="da3", moge_model=None)
        with (args.also_save_da3_dir / "prior_report.json").open("x") as f:
            json.dump(r2, f, indent=2, allow_nan=False)
    print(f"[DONE] mode={args.mode} med_sparse_rel={report['median_sparse_rel_err']} "
          f"heldout={report['median_heldout_sparse_rel_err']} total={report['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
