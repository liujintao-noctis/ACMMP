#!/usr/bin/env python3
"""Generate aligned DA3-BASE / MoGe (ViT-L) priors in ACMMP .dmb format.

Supports three modes:
  - da3:      multi-view pose-conditioned DA3-BASE depth/conf + derived normals/edges
  - moge:     monocular MoGe ViT-L depth/normal/edge aligned per view to sparse points
  - da3_moge: DA3-BASE multi-view depth/conf + MoGe sharp camera normals + union edges

Alignment never touches GT depth maps: it uses scene sparse.csv (or COLMAP sparse/0),
falling back to robust high-confidence (cost < 0.08) master MVS anchors if absent.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def write_dmb(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        h, w = arr.shape
        c = 1
    elif arr.ndim == 3:
        h, w, c = arr.shape
    else:
        raise ValueError(f"Unexpected array shape: {arr.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", 1, h, w, c))
        f.write(np.ascontiguousarray(arr).tobytes())


def read_dmb(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        ver, h, w, c = struct.unpack("<4I", f.read(16))
        if ver != 1:
            raise ValueError(f"Bad dmb version {ver} in {path}")
        data = np.fromfile(f, dtype=np.float32)
    return data.reshape((h, w)) if c == 1 else data.reshape((h, w, c))


def read_pair_ids(pair_txt: Path) -> list[int]:
    lines = [ln.strip() for ln in pair_txt.read_text().splitlines() if ln.strip()]
    n = int(lines[0])
    ids = []
    idx = 1
    for _ in range(n):
        ids.append(int(lines[idx]))
        idx += 2
    return ids


def read_cam(cam_path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    tokens = cam_path.read_text().split()
    assert tokens[0] == "extrinsic"
    T_cw = np.array([float(x) for x in tokens[1:17]], dtype=np.float64).reshape(4, 4)
    assert tokens[17] == "intrinsic"
    K = np.array([float(x) for x in tokens[18:27]], dtype=np.float64).reshape(3, 3)
    dmin_raw = float(tokens[27])
    dmax_raw = float(tokens[30])
    return K, T_cw, dmin_raw * 0.6, dmax_raw * 1.2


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


def load_colmap_sparse(
    scene_dir: Path, colmap_dir: Path | None, view_ids: list[int]
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if colmap_dir is None or not (colmap_dir / "points3D.bin").is_file():
        return {}
    # Use mapping.csv inside acmmp_scene/selection/ if present
    mapping_csv = scene_dir / "selection" / "mapping.csv"
    if not mapping_csv.is_file():
        return {}
    colmap_to_vid: dict[int, int] = {}
    with mapping_csv.open() as f:
        for r in csv.DictReader(f):
            if r.get("output_id", "") != "":
                colmap_to_vid[int(r["colmap_id"])] = int(r["output_id"])
    # Minimal COLMAP binary reader (no external dep)
    def read_next(fid, n, fmt):
        return struct.unpack("<" + fmt, fid.read(n))

    pts3d: dict[int, np.ndarray] = {}
    with (colmap_dir / "points3D.bin").open("rb") as fid:
        np_ = read_next(fid, 8, "Q")[0]
        for _ in range(np_):
            pid, x, y, z, _r, _g, _b, err = read_next(fid, 43, "QdddBBBd")
            tlen = read_next(fid, 8, "Q")[0]
            fid.seek(8 * tlen, 1)
            if err <= 2.0 and tlen >= 3:
                pts3d[pid] = np.array([x, y, z], dtype=np.float64)

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with (colmap_dir / "images.bin").open("rb") as fid:
        ni = read_next(fid, 8, "Q")[0]
        for _ in range(ni):
            img_id, qw, qx, qy, qz, tx, ty, tz, _cam_id = read_next(fid, 64, "idddddddi")
            name = b""
            while True:
                ch = fid.read(1)
                if ch == b"\x00":
                    break
                name += ch
            n2d = read_next(fid, 8, "Q")[0]
            raw = fid.read(24 * n2d)
            vid = colmap_to_vid.get(img_id)
            if vid is None or vid not in view_ids:
                continue
            R = np.array([
                [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qz * qx + 2 * qy * qw],
                [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
                [2 * qz * qx - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
            ], dtype=np.float64)
            t = np.array([tx, ty, tz], dtype=np.float64)
            us, vs, zs = [], [], []
            for k in range(n2d):
                u, v, pid = struct.unpack_from("<ddq", raw, k * 24)
                if pid in pts3d:
                    xc = R @ pts3d[pid] + t
                    if xc[2] > 0:
                        us.append(u - 0.5)
                        vs.append(v - 0.5)
                        zs.append(xc[2])
            if len(zs) >= 20:
                out[vid] = (np.array(us), np.array(vs), np.array(zs))
    return out


def load_anchor_fallback(
    master_run_dir: Path | None, vid: int, w: int, h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if master_run_dir is None:
        return None
    d_path = master_run_dir / f"2333_{vid:08d}" / "depths_geom.dmb"
    c_path = master_run_dir / f"2333_{vid:08d}" / "costs.dmb"
    if not (d_path.is_file() and c_path.is_file()):
        return None
    depth = read_dmb(d_path)
    cost = read_dmb(c_path)
    valid = (depth > 0) & (cost < 0.08)
    ys, xs = np.nonzero(valid)
    if len(xs) < 40:
        return None
    step = max(1, len(xs) // 800)
    return xs[::step].astype(np.float64), ys[::step].astype(np.float64), depth[ys[::step], xs[::step]].astype(np.float64)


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


def depth_to_normal(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Compute camera-frame unit normals pointing toward the camera (nz < 0) from depth."""
    h, w = depth.shape
    d_smooth = cv2.bilateralFilter(depth.astype(np.float32), d=5, sigmaColor=0.05 * float(np.median(depth[depth > 0]) if (depth > 0).any() else 1.0), sigmaSpace=2.0)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rx = (u - float(K[0, 2])) / float(K[0, 0])
    ry = (v - float(K[1, 2])) / float(K[1, 1])
    pts = np.stack([rx * d_smooth, ry * d_smooth, d_smooth], axis=-1)
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n = np.cross(dx, dy)
    nlen = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = (nlen[..., 0] > 1e-6) & (depth > 0)
    n_unit = np.zeros_like(n)
    n_unit[ok] = n[ok] / nlen[ok]
    # Orient toward camera: dot(n, pt) < 0
    flip = np.sum(n_unit * pts, axis=-1) > 0
    n_unit[flip] *= -1.0
    n_unit[~ok] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    return n_unit.astype(np.float32)


def compute_depth_edges(depth: np.ndarray, rel_thresh: float = 0.06) -> np.ndarray:
    h, w = depth.shape
    edge = np.zeros((h, w), dtype=np.uint8)
    valid = depth > 0
    # Relative forward/backward differences
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0 = slice(max(0, -dy), h - max(0, dy))
        x0 = slice(max(0, -dx), w - max(0, dx))
        y1 = slice(max(0, dy), h - max(0, -dy))
        x1 = slice(max(0, dx), w - max(0, -dx))
        d0 = depth[y0, x0]
        d1 = depth[y1, x1]
        both = valid[y0, x0] & valid[y1, x1]
        jump = both & (np.abs(d0 - d1) / np.maximum(np.minimum(d0, d1), 1e-4) > rel_thresh)
        edge[y0, x0] |= jump.astype(np.uint8)
        edge[y1, x1] |= jump.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    edge = cv2.dilate(edge, kernel, iterations=1)
    return (edge * 255).astype(np.uint8)


def find_image(scene_dir: Path, vid: int) -> Path:
    for ext in (".jpg", ".png"):
        p = scene_dir / "images" / f"{vid:08d}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing image for view {vid} in {scene_dir}")


def run_da3_chunks(
    model,
    img_paths: list[Path],
    Ks: list[np.ndarray],
    T_cws: list[np.ndarray],
    sizes: list[tuple[int, int]],
    process_res: int,
    chunk_size: int = 16,
    stride: int = 12,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run pose-conditioned DA3-BASE in overlapping chunks to stay well within 12 GiB VRAM."""
    n = len(img_paths)
    # Build chunk intervals covering all frames
    chunks = []
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append((start, end))
        if end == n:
            break
        start += stride

    depth_accum: list[list[np.ndarray]] = [[] for _ in range(n)]
    conf_accum: list[list[np.ndarray]] = [[] for _ in range(n)]
    for ci, (s, e) in enumerate(chunks):
        sub_paths = [str(img_paths[i]) for i in range(s, e)]
        sub_ext = np.stack([T_cws[i] for i in range(s, e)], axis=0).astype(np.float32)
        sub_K = np.stack([Ks[i] for i in range(s, e)], axis=0).astype(np.float32)
        print(f"  [DA3] chunk {ci + 1}/{len(chunks)} views [{s}:{e}] ...", flush=True)
        with torch.no_grad():
            pred = model.inference(
                image=sub_paths,
                extrinsics=sub_ext,
                intrinsics=sub_K,
                align_to_input_ext_scale=False,
                process_res=process_res,
                use_ray_pose=False,
            )
        depths = pred.depth  # (M, Hp, Wp)
        confs = pred.conf if pred.conf is not None else np.ones_like(depths)
        for local_i, global_i in enumerate(range(s, e)):
            w, h = sizes[global_i]
            d = cv2.resize(np.asarray(depths[local_i], dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            c = cv2.resize(np.asarray(confs[local_i], dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            depth_accum[global_i].append(d)
            conf_accum[global_i].append(c)
        torch.cuda.empty_cache()

    # Keep first chunk prediction per frame (or align later chunks in align stage)
    # Wait: normalize overlapping chunks using relative scale on shared frames!
    # Actually we align EACH view to its sparse metric points, so median across overlapping predictions
    # works cleanly once each chunk is pre-scaled! Here each chunk is already pose-conditioned in metric coords.
    depths_out = [np.median(np.stack(ds, axis=0), axis=0).astype(np.float32) for ds in depth_accum]
    confs_raw = [np.median(np.stack(cs, axis=0), axis=0).astype(np.float32) for cs in conf_accum]
    # Normalize DA3 confidence robustly to [0, 1]
    all_c = np.concatenate([c.ravel()[::16] for c in confs_raw])
    c_lo, c_hi = float(np.percentile(all_c, 5)), float(np.percentile(all_c, 95))
    denom = max(1e-4, c_hi - c_lo)
    confs_out = [np.clip((c - c_lo) / denom, 0.0, 1.0).astype(np.float32) for c in confs_raw]
    return depths_out, confs_out


def run_moge(
    model,
    img_paths: list[Path],
    Ks: list[np.ndarray],
    sizes: list[tuple[int, int]],
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    depths_out, normals_out, edges_out = [], [], []
    for i, path in enumerate(img_paths):
        w, h = sizes[i]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        fx = float(Ks[i][0, 0])
        fov_x = float(np.degrees(2.0 * np.arctan(0.5 * w / fx)))
        with torch.no_grad():
            out = model.infer(inp, fov_x=fov_x, resolution_level=6, use_fp16=False)
        d = out["depth"].detach().float().cpu().numpy()
        d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
        if "mask" in out and out["mask"] is not None:
            m = out["mask"].detach().cpu().numpy().astype(bool)
            d[~m] = 0.0
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        if "normal" in out and out["normal"] is not None:
            nrm = out["normal"].detach().float().cpu().numpy()
            if nrm.shape[:2] != (h, w):
                nrm = cv2.resize(nrm, (w, h), interpolation=cv2.INTER_LINEAR)
            nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
            ok = nlen[..., 0] > 1e-4
            n_unit = np.zeros_like(nrm, dtype=np.float32)
            n_unit[ok] = nrm[ok] / nlen[ok]
            n_unit[~ok] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            if np.median(n_unit[..., 2][ok]) > 0:
                n_unit *= -1.0
        else:
            n_unit = depth_to_normal(d, Ks[i])
        depths_out.append(d)
        normals_out.append(n_unit.astype(np.float32))
        edges_out.append(compute_depth_edges(d, rel_thresh=0.06))
        if (i + 1) % 24 == 0 or i + 1 == len(img_paths):
            print(f"  [MoGe] {i + 1}/{len(img_paths)}", flush=True)
    return depths_out, normals_out, edges_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", choices=["da3", "moge", "da3_moge"], required=True)
    ap.add_argument("--da3-repo", type=Path, default=None)
    ap.add_argument("--moge-repo", type=Path, default=None)
    ap.add_argument("--da3-model", default="depth-anything/DA3-BASE")
    ap.add_argument("--moge-model", default="Ruicheng/moge-vitl")
    ap.add_argument("--also-save-da3-dir", type=Path, default=None)
    ap.add_argument("--colmap-dir", type=Path, default=None)
    ap.add_argument("--master-run", type=Path, default=None)
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--align", choices=["scale", "affine"], default="affine")
    args = ap.parse_args()

    t0 = time.time()
    view_ids = read_pair_ids(args.scene / "pair.txt")
    img_paths, Ks, T_cws, dmins, dmaxs, sizes = [], [], [], [], [], []
    for vid in view_ids:
        ip = find_image(args.scene, vid)
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        K, T_cw, dmin, dmax = read_cam(args.scene / "cams" / f"{vid:08d}_cam.txt")
        img_paths.append(ip)
        Ks.append(K)
        T_cws.append(T_cw)
        dmins.append(dmin)
        dmaxs.append(dmax)
        sizes.append((w, h))

    sparse = load_sparse_csv(args.scene)
    if not sparse:
        sparse = load_colmap_sparse(args.scene, args.colmap_dir, view_ids)
    print(f"[INFO] scene={args.scene.name} views={len(view_ids)} sparse_views={len(sparse)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    da3_depths, da3_confs = None, None
    moge_depths, moge_normals, moge_edges = None, None, None
    da3_sec = 0.0
    moge_sec = 0.0

    if args.mode in ("da3", "da3_moge"):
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

        ts = time.time()
        print(f"[DA3] loading {args.da3_model} on {device} ...", flush=True)
        da3_model = DepthAnything3.from_pretrained(args.da3_model).to(device=device).eval()
        # We run our own sparse-point robust alignment, so skip unused evo Umeyama post-step.
        da3_model._align_to_input_extrinsics_intrinsics = (
            lambda extrinsics, intrinsics, prediction, *a, **kw: prediction
        )
        # Avoid slow/emulated fp16 autocast on Pascal SM61 GPUs.
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 7:
            def _fp32_run_forward(image, ex_t_norm, in_t, export_feat_layers, infer_gs, use_ray_pose, ref_view_strategy):
                with torch.no_grad():
                    return da3_model.model(
                        image, ex_t_norm, in_t, export_feat_layers, infer_gs, use_ray_pose, ref_view_strategy
                    )
            da3_model._run_model_forward = _fp32_run_forward
        da3_depths, da3_confs = run_da3_chunks(
            da3_model, img_paths, Ks, T_cws, sizes, args.process_res, args.chunk_size, args.stride
        )
        del da3_model
        torch.cuda.empty_cache()
        da3_sec = time.time() - ts
        print(f"[DA3] done in {da3_sec:.1f}s", flush=True)

    if args.mode in ("moge", "da3_moge"):
        if args.moge_repo is not None:
            sys.path.insert(0, str(args.moge_repo))
            utils3d_dir = args.moge_repo.parent / "utils3d-moge"
            if utils3d_dir.is_dir():
                sys.path.insert(0, str(utils3d_dir))
        from moge.model.v1 import MoGeModel

        ts = time.time()
        print(f"[MoGe] loading {args.moge_model} on {device} ...", flush=True)
        moge_model = MoGeModel.from_pretrained(args.moge_model).to(device=device).eval()
        moge_depths, moge_normals, moge_edges = run_moge(moge_model, img_paths, Ks, sizes, device)
        del moge_model
        torch.cuda.empty_cache()
        moge_sec = time.time() - ts
        print(f"[MoGe] done in {moge_sec:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    stats = []
    for i, vid in enumerate(view_ids):
        w, h = sizes[i]
        raw_d = da3_depths[i] if da3_depths is not None else moge_depths[i]
        # Gather sparse observations for robust alignment
        obs = sparse.get(vid)
        if obs is None:
            obs = load_anchor_fallback(args.master_run, vid, w, h)
        scale, shift, med_rel = 1.0, 0.0, float("nan")
        if obs is not None:
            us, vs, zs = obs
            ui = np.clip(np.round(us).astype(np.int32), 0, w - 1)
            vi = np.clip(np.round(vs).astype(np.int32), 0, h - 1)
            pred_vals = raw_d[vi, ui]
            if args.align == "affine":
                scale, shift, med_rel = robust_affine_align(pred_vals, zs)
            else:
                scale, shift, med_rel = robust_scale_align(pred_vals, zs)
        aligned_d = raw_d * scale + shift
        valid = np.isfinite(aligned_d) & (aligned_d >= dmins[i]) & (aligned_d <= dmaxs[i]) & (raw_d > 0)
        aligned_d = np.where(valid, aligned_d, 0.0).astype(np.float32)

        # Confidence combines model conf (if DA3) and alignment quality
        align_q = 1.0 if not np.isfinite(med_rel) else float(np.clip(1.0 - (med_rel - 0.05) / 0.25, 0.15, 1.0))
        if da3_confs is not None:
            conf = np.where(valid, np.clip(da3_confs[i] * align_q, 0.0, 1.0), 0.0).astype(np.float32)
        else:
            conf = np.where(valid, align_q, 0.0).astype(np.float32)

        if moge_normals is not None:
            normal = moge_normals[i]
        else:
            normal = depth_to_normal(aligned_d, Ks[i])

        edge_da3 = compute_depth_edges(aligned_d, rel_thresh=0.06)
        edge = np.maximum(edge_da3, moge_edges[i]) if moge_edges is not None else edge_da3

        write_dmb(args.out / f"{vid:08d}_depth.dmb", aligned_d)
        write_dmb(args.out / f"{vid:08d}_normal.dmb", normal)
        write_dmb(args.out / f"{vid:08d}_conf.dmb", conf)
        cv2.imwrite(str(args.out / f"{vid:08d}_edge.png"), edge)
        if args.also_save_da3_dir is not None and da3_depths is not None:
            args.also_save_da3_dir.mkdir(parents=True, exist_ok=True)
            write_dmb(args.also_save_da3_dir / f"{vid:08d}_depth.dmb", aligned_d)
            write_dmb(args.also_save_da3_dir / f"{vid:08d}_normal.dmb", depth_to_normal(aligned_d, Ks[i]))
            write_dmb(args.also_save_da3_dir / f"{vid:08d}_conf.dmb", conf)
            cv2.imwrite(str(args.also_save_da3_dir / f"{vid:08d}_edge.png"), edge_da3)
        stats.append({
            "view_id": vid,
            "scale": round(scale, 6),
            "shift": round(shift, 6),
            "med_rel_err": round(med_rel, 5) if np.isfinite(med_rel) else None,
            "valid_ratio": round(float(valid.mean()), 4),
            "edge_ratio": round(float((edge > 0).mean()), 4),
            "conf_mean": round(float(conf[valid].mean()) if valid.any() else 0.0, 4),
            "align_q": round(align_q, 4),
        })

    med_errs = [s["med_rel_err"] for s in stats if s["med_rel_err"] is not None]
    report = {
        "scene": str(args.scene),
        "mode": args.mode,
        "da3_model": args.da3_model if args.mode in ("da3", "da3_moge") else None,
        "moge_model": args.moge_model if args.mode in ("moge", "da3_moge") else None,
        "align": args.align,
        "views": len(view_ids),
        "da3_sec": round(da3_sec, 2),
        "moge_sec": round(moge_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "median_sparse_rel_err": round(float(np.median(med_errs)), 5) if med_errs else None,
        "p90_sparse_rel_err": round(float(np.percentile(med_errs, 90)), 5) if med_errs else None,
        "mean_valid_ratio": round(float(np.mean([s["valid_ratio"] for s in stats])), 4),
        "mean_edge_ratio": round(float(np.mean([s["edge_ratio"] for s in stats])), 4),
        "per_view": stats,
    }
    (args.out / "prior_report.json").write_text(json.dumps(report, indent=2))
    if args.also_save_da3_dir is not None and da3_depths is not None:
        r2 = dict(report, mode="da3", moge_model=None)
        (args.also_save_da3_dir / "prior_report.json").write_text(json.dumps(r2, indent=2))
    print(f"[DONE] mode={args.mode} med_sparse_rel={report['median_sparse_rel_err']} total={report['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
