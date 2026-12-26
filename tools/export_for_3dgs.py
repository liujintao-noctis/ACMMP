#!/usr/bin/env python3
r"""Export an ACMMP v3 scene and fused cloud for COLMAP-based splat trainers.

    python3 tools/export_for_3dgs.py --scene selected --maps-dir dense \
        --priors-dir priors --out train --init-gaussians
    python3 tools/export_for_3dgs.py --scene selected --ply dense/ACMMP_model.ply \
        --out train --profile outdoor --target-points 300000 --image-mode copy

Use train/ as the dataset root and the native images (downscale factor 1).
The three binary files and points3D.ply share sparse/0/. A relative link
also exposes colmap/sparse/0 for Nerfstudio's COLMAP parser.

Fused vertices have no measured SfM tracks. For trainers using sparse
depth loss, --depth-tracks 4096 adds at most 4096 depth-checked projections
per image. These are derived observations, unsuitable for bundle adjustment.
Dense supervision and init_gaussians.npz need explicit support in the trainer.
Apply any training world transform to positions, rotations, depth and scales
consistently. See export_manifest.json for view IDs, units and valid masks.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class View:
    vid: int
    image: Path
    width: int
    height: int
    K: np.ndarray  # ACMMP: integer pixel centers
    T_cw: np.ndarray

    @property
    def params(self):
        return self.K[0, 0], self.K[1, 1], self.K[0, 2] + 0.5, self.K[1, 2] + 0.5


def view_ids(scene: Path) -> list[int]:
    """Use LoadScene's active views, or the camera files for a standalone scene."""
    pairs = scene / "pair.txt"
    if pairs.is_file():
        tokens = iter(pairs.read_text().split())
        ids = []
        try:
            for _ in range(int(next(tokens))):
                ids.append(int(next(tokens)))
                count = int(next(tokens))
                if count < 0:
                    raise ValueError
                for _ in range(count):
                    int(next(tokens))  # source id
                    float(next(tokens))  # score
        except (ValueError, StopIteration) as exc:
            raise ValueError(f"Invalid pair list: {pairs}") from exc
    else:
        ids = sorted(int(p.name.split("_")[0]) for p in (scene / "cams").glob("*_cam.txt"))
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) > 0xffffffff:
        raise ValueError(f"Missing, duplicate or invalid view IDs in {scene}")
    return ids


def read_view(scene: Path, vid: int) -> View:
    name = f"{vid:08d}"
    path = scene / "cams" / (name + "_cam.txt")
    fields = path.read_text().split()
    if len(fields) < 27 or fields[0] != "extrinsic" or fields[17] != "intrinsic":
        raise ValueError(f"Missing extrinsic or intrinsic: {path}")
    T = np.array(fields[1:17], dtype=np.float64).reshape(4, 4)
    K = np.array(fields[18:27], dtype=np.float64).reshape(3, 3)
    R = T[:3, :3]
    if (not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(R.T @ R, np.eye(3), atol=2e-6, rtol=0) or np.linalg.det(R) < 0):
        raise ValueError(f"Invalid rigid T_cw: {path}")
    if (not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose([K[0, 1], K[1, 0], *K[2]], [0, 0, 0, 0, 1], atol=1e-10, rtol=0)):
        raise ValueError(f"Cannot represent intrinsics as PINHOLE: {path}")
    image = scene / "images" / (name + ".jpg")
    if not image.is_file():
        image = image.with_suffix(".png")
    pixels = cv2.imread(str(image), cv2.IMREAD_COLOR) if image.is_file() else None
    if pixels is None:
        raise ValueError(f"Missing or unreadable image for {name} in {scene / 'images'}")
    h, w = pixels.shape[:2]
    return View(vid, image, w, h, K, T)


def export_images(views: list[View], dst: Path, mode: str):
    src = views[0].image.parent
    if mode == "symlink" and set(src.iterdir()) == {v.image for v in views}:
        dst.symlink_to(src.absolute(), target_is_directory=True)
        return
    # Keep unused views and unrelated files out of trainers' sorted image lists.
    dst.mkdir()
    for v in views:
        target = dst / v.image.name
        if mode == "copy":
            shutil.copyfile(v.image, target)
        else:
            target.symlink_to(v.image.absolute())


def rotation_to_qvec(R: np.ndarray) -> np.ndarray:
    """Hamilton wxyz. The longest column of 4 q q^T is stable even at pi."""
    (a, b, c), (d, e, f), (g, h, i) = R
    gram = np.array([[1+a+e+i, h-f, c-g, d-b],
                     [h-f, 1+a-e-i, b+d, c+g],
                     [c-g, b+d, 1-a+e-i, f+h],
                     [d-b, c+g, f+h, 1-a-e+i]])
    q = gram[:, gram.diagonal().argmax()]
    return q / np.copysign(np.linalg.norm(q), q[0])


@dataclass
class Cloud:
    xyz: np.ndarray
    normals: np.ndarray
    rgb: np.ndarray

    def select(self, mask):
        if mask.all():
            return self
        return Cloud(self.xyz[mask], self.normals[mask], self.rgb[mask])


# ReconstructionWriter::OnPoints packs 27 bytes per vertex with no alignment.
PLY_VERTEX = np.dtype([("xyz", "<f4", 3), ("normals", "<f4", 3), ("rgb", "u1", 3)])
PLY_PROPERTIES = (["property float " + key for key in ("x", "y", "z", "nx", "ny", "nz")]
                  + ["property uchar " + key for key in ("red", "green", "blue")])
POINT3D = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3),
                    ("error", "<f8"), ("track_length", "<u8")])
POINT2D = np.dtype([("xy", "<f8", 2), ("id", "<i8")])


def read_ply(path: Path) -> Cloud:
    with path.open("rb") as f:
        lines = []
        for line in f:
            line = " ".join(line.decode("ascii").split())
            if line == "end_header":
                break
            if line and not line.startswith(("comment ", "obj_info ")):
                lines.append(line)
        else:
            raise ValueError(f"Missing PLY end_header: {path}")
        if (lines[:2] != ["ply", "format binary_little_endian 1.0"] or len(lines) < 3
                or lines[2].split()[:2] != ["element", "vertex"] or lines[3:] != PLY_PROPERTIES):
            raise ValueError(f"Expected binary little-endian ACMMP PLY with XYZ, normals, RGB: {path}")
        count = int(lines[2].split()[-1])
        if count < 1 or path.stat().st_size != f.tell() + PLY_VERTEX.itemsize * count:
            raise ValueError(f"Empty PLY or incorrect payload length: {path}")
        vertices = np.memmap(f, mode="r", offset=f.tell(), dtype=PLY_VERTEX, shape=(count,))
        return Cloud(*(np.array(vertices[k]) for k in ("xyz", "normals", "rgb")))


def write_model(dst: Path, views: list[View], cloud: Cloud, observations: dict):
    dst.mkdir(parents=True)
    tracks = {}
    with (dst / "cameras.bin").open("wb") as cams, (dst / "images.bin").open("wb") as images:
        cams.write(struct.pack("<Q", len(views)))
        images.write(struct.pack("<Q", len(views)))
        for i, v in enumerate(views, 1):
            cams.write(struct.pack("<iiQQ4d", i, 1, v.width, v.height, *v.params))
            q = rotation_to_qvec(v.T_cw[:3, :3])
            images.write(struct.pack("<i7di", i, *q, *v.T_cw[:3, 3], i))
            xy = observations.get(v.vid, ())
            images.write(v.image.name.encode("ascii") + b"\0" + struct.pack("<Q", len(xy)))
            if len(xy):
                xy.tofile(images)
                # Image and point IDs are one-based. A POINT2D_IDX is zero-based.
                for idx, pid in enumerate(xy["id"]):
                    tracks.setdefault(int(pid), bytearray()).extend(struct.pack("<ii", i, idx))
    n = len(cloud.xyz)
    with (dst / "points3D.bin").open("wb") as points, (dst / "points3D.ply").open("wb") as ply:
        points.write(struct.pack("<Q", n))
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
                  *PLY_PROPERTIES, "end_header", ""]
        ply.write("\n".join(header).encode("ascii"))
        for start in range(0, n, 65536):
            sl = slice(start, min(n, start + 65536))
            records = np.zeros(sl.stop - start, POINT3D)
            records["id"] = np.arange(start + 1, sl.stop + 1)
            records["xyz"], records["rgb"] = cloud.xyz[sl], cloud.rgb[sl]
            if tracks:
                for record in records:
                    track = tracks.get(int(record["id"]), b"")
                    record["track_length"] = len(track) // 8
                    points.write(record.tobytes())
                    points.write(track)
            else:
                records.tofile(points)
            vertices = np.empty(len(records), PLY_VERTEX)
            vertices["xyz"], vertices["normals"] = cloud.xyz[sl], cloud.normals[sl]
            vertices["rgb"] = cloud.rgb[sl]
            vertices.tofile(ply)


def normalize(normals: np.ndarray) -> np.ndarray:
    """Normalize in place, returning a mask of usable vectors."""
    length = np.sqrt(np.einsum("...i,...i->...", normals, normals, dtype=np.float64))
    valid = np.isfinite(length) & (length > 1e-10)
    np.divide(normals, length[..., None], out=normals, where=valid[..., None])
    normals[~valid] = 0
    return valid


def neighbors(xyz: np.ndarray, k: int):
    """Batched self-query, excluding self. FLANN's single KD tree returns squared L2."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    tree = cv2.flann_Index(xyz, dict(algorithm=4, leaf_max_size=16))
    for start in range(0, len(xyz), 65536):
        sl = slice(start, start + 65536)
        indices, d2 = tree.knnSearch(xyz[sl], k + 1)
        yield sl, indices[:, 1:], d2[:, 1:]


def clean_cloud(cloud: Cloud) -> tuple[Cloud, dict]:
    """Reject only isolated points, comparing each to its neighbors' local pitch."""
    valid = normalize(cloud.normals) & np.isfinite(cloud.xyz).all(axis=1)
    stats = {"input": len(valid), "invalid": int((~valid).sum()), "outliers": 0}
    cloud = cloud.select(valid)
    n = len(cloud.xyz)
    if n == 0:
        raise ValueError("No finite vertices with nonzero normals")
    if n >= 8:
        # A distant singleton (or pair) has a much larger third-neighbor
        # radius than the surface it is near. Keep coherent sparse surfaces
        # even when their absolute spacing is high compared to the scene.
        r2 = np.empty(n, np.float32)
        peer = np.empty(n, np.int32)
        coherent = np.empty(n, bool)
        for sl, idx, d2 in neighbors(cloud.xyz, 6):
            r2[sl], peer[sl] = d2[:, 2], idx[:, 2]
            cos = np.einsum("ij,ikj->ik", cloud.normals[sl], cloud.normals[idx])
            coherent[sl] = cos.max(axis=1) >= 0.5
        reference = np.maximum(r2[peer], np.median(r2) * 0.25)
        keep = r2 <= reference * np.where(coherent, np.float32(25), np.float32(6.25))
        stats["outliers"] = int((~keep).sum())
        cloud = cloud.select(keep)
    return cloud, stats


def morton_keys(xyz: np.ndarray) -> np.ndarray:
    """Interleave 21 bits per axis. Common prefixes are axis-aligned voxels."""
    lo = xyz.min(axis=0).astype(np.float64)
    span = (xyz.max(axis=0) - lo).max()
    if not span:
        return np.zeros(len(xyz), np.uint64)
    spread = np.zeros(128, np.uint64)
    for bit in range(7):
        spread |= ((np.arange(128, dtype=np.uint64) >> bit) & 1) << (3 * bit)
    keys = np.empty(len(xyz), np.uint64)
    for start in range(0, len(xyz), 262144):
        sl = slice(start, start + 262144)
        u = ((xyz[sl] - lo) * ((2**21 - 1) / span)).astype(np.uint32)
        keys[sl] = 0
        for shift in (0, 7, 14):
            for axis in range(3):
                keys[sl] |= spread[(u[:, axis] >> shift) & 127] << (3 * shift + axis)
    return keys


def group_means(values, order, starts):
    # Reduce one channel at a time to limit scratch space for multi-million-point clouds.
    counts = np.diff(np.append(starts, len(order)))
    return np.column_stack([np.add.reduceat(c[order], starts, dtype=np.float64) / counts
                            for c in values.T])


def split_threshold(scores, rank):
    counts = np.bincount(scores)
    return len(counts) - 1 - np.searchsorted(counts[::-1].cumsum(), rank)


def voxel_starts(levels, normals, order, target):
    """Each boundary splits a Morton cell in two, so N-1 splits give exactly N cells."""
    if target == 1:
        return np.array([0])
    if np.count_nonzero(levels) < target:
        return np.r_[0, np.flatnonzero(levels) + 1]

    # Reserve a coarse cover first. The variance of unit normals about
    # their mean is 1 - ||mean||^2. Subtract the median across cells so
    # noisy walls don't saturate the curvature bonus everywhere.
    coarse = levels > split_threshold(levels, target // 2)
    starts = np.r_[0, np.flatnonzero(coarse) + 1]
    mean = group_means(normals, order, starts)
    variance = np.maximum(0, 1 - np.einsum("ij,ij->i", mean, mean))
    deviation = np.sqrt(np.maximum(0, variance - np.median(variance)))
    # One extra split level per ~2.4 degrees RMS, capped at five. Every
    # split within a given coarse cell gets the same bonus, so ancestors
    # always split before their descendants.
    boost = np.minimum(5, 24 * deviation).astype(np.uint8)
    scores = levels + np.repeat(boost, np.diff(np.append(starts, len(order))))[:-1]
    scores[coarse] = 255
    scores[levels == 0] = 0  # coincident keys cannot split
    cutoff = split_threshold(scores, target - 1)
    chosen = scores > cutoff
    remaining = target - 1 - np.count_nonzero(chosen)
    # Randomize only equal-priority splits, avoiding a bias toward one end of the wall.
    tied = np.flatnonzero(scores == cutoff)
    chosen[np.random.default_rng(0).choice(tied, remaining, replace=False)] = True
    return np.r_[0, np.flatnonzero(chosen) + 1]


def adaptive_downsample(cloud: Cloud, target: int) -> Cloud:
    """Average clean vertices in adaptive voxels, preserving original world units."""
    if target < 1:
        raise ValueError("target-points must be positive")
    if len(cloud.xyz) <= target:
        return cloud
    keys = morton_keys(cloud.xyz)
    order = keys.argsort(kind="stable")
    sorted_keys = keys[order]
    del keys
    # Highest differing bit gives the spatial scale of every possible split.
    powers = np.uint64(1) << np.arange(63, dtype=np.uint64)
    levels = np.searchsorted(powers, sorted_keys[:-1] ^ sorted_keys[1:], side="right").astype(np.uint8)
    del sorted_keys
    starts = voxel_starts(levels, cloud.normals, order, target)
    xyz = group_means(cloud.xyz, order, starts).astype(np.float32)
    rgb = np.rint(group_means(cloud.rgb, order, starts)).astype(np.uint8)
    normals = group_means(cloud.normals, order, starts)
    valid = normalize(normals)
    # At a very small budget, opposite sides of a surface can cancel exactly.
    normals[~valid] = cloud.normals[order[starts[~valid]]]
    return Cloud(xyz, normals.astype(np.float32), rgb)


def surfel_quaternions(normals: np.ndarray) -> np.ndarray:
    """Return frames (t1,t2,n) as unit Hamilton quaternions, local to world.

    Rotate the reference frame (X,Y,Z) or (X,-Y,-Z) by the shortest arc
    from its last axis to n. Using the closer pole avoids division by 1+nz
    near -Z. The second expression includes the half turn around X.
    """
    n = np.array(normals, dtype=np.float64)
    if not normalize(n).all():
        raise ValueError("Surfel normals must be finite and nonzero")
    x, y, z = n.T
    q = np.column_stack((1 + z, -y, x, np.zeros_like(z)))
    south = z < 0
    q[south] = np.column_stack((-y[south], 1 - z[south], np.zeros(south.sum()), x[south]))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.astype(np.float32)


def tangent_radii(xyz: np.ndarray) -> np.ndarray:
    """Half the median distance to the four nearest other output points."""
    if len(xyz) < 2:
        raise ValueError("Gaussian scales need at least two distinct points")
    radius = np.empty(len(xyz), np.float32)
    for sl, _, d2 in neighbors(xyz, min(4, len(xyz) - 1)):
        radius[sl] = 0.5 * np.median(np.sqrt(d2), axis=1)
    if not (np.isfinite(radius) & (radius > 0)).all():
        # Repeated vertices can fill all four neighbor slots when no
        # reduction was necessary. Compute spacing on distinct locations.
        unique, inverse = np.unique(xyz, axis=0, return_inverse=True)
        if len(unique) == len(xyz):
            raise ValueError("Invalid kNN spacing for Gaussian scales")
        return tangent_radii(unique)[inverse.reshape(-1)]
    return radius


def write_gaussians(path: Path, cloud: Cloud, flat_ratio: float):
    radius = tangent_radii(cloud.xyz)
    thickness = radius * flat_ratio
    if not (thickness > 0).all():
        raise ValueError("Gaussian thickness underflow; increase --flat-ratio")
    np.savez(path, xyz=cloud.xyz, rgb=cloud.rgb, normals=cloud.normals,
             q_surfel=surfel_quaternions(cloud.normals),
             s_tangent=radius, s_normal=thickness)


def read_dmb(path: Path, channels: int) -> np.ndarray:
    """ACMMP WriteMap: little-endian uint32[4], then interleaved float32 HWC."""
    with path.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Truncated DMB header: {path}")
        version, h, w, c = struct.unpack("<4I", header)
        if (version != 1 or not w or not h or c != channels
                or path.stat().st_size != 16 + 4 * h * w * c):
            raise ValueError(f"Invalid DMB header or payload length: {path}")
        return np.fromfile(f, dtype="<f4").reshape((h, w) if c == 1 else (h, w, c))


def map_index(directory: Path, views: list[View]):
    """Verify an ACMMP result's cameras before processing a potentially large PLY."""
    path = directory / "views.csv"
    if not path.is_file():
        return None
    index = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if None in row or None in row.values():
                raise ValueError(f"Malformed camera row in {path}")
            vid = int(row["view_id"])
            if vid in index:
                raise ValueError(f"Duplicate view {vid} in {path}")
            index[vid] = row
    sizes = {}
    for view in views:
        row = index.get(view.vid)
        if row is None:
            raise ValueError(f"View {view.vid} missing from {path}")
        w, h = int(row["width"]), int(row["height"])
        check_size(view, w, h)
        sx, sy = w / view.width, h / view.height
        fx, fy, cx, cy = view.params
        params = [fx * sx, fy * sy, cx * sx - 0.5, cy * sy - 0.5]
        if (not np.allclose([float(row[k]) for k in ("fx", "fy", "cx", "cy")],
                            params, rtol=1e-9, atol=1e-7)
                or not np.allclose([float(row[f"T_cw_{i}"]) for i in range(16)],
                                   view.T_cw.ravel(), rtol=1e-9, atol=1e-8)):
            raise ValueError(f"Camera mismatch in {path} for {view.image.name}")
        sizes[view.vid] = (h, w)
    return sizes


def check_size(view: View, w: int, h: int):
    """LoadScene may have applied --max-size before matching."""
    scale = max(w, h) / max(view.width, view.height)
    expected = tuple(max(1, int(n * scale + 0.5)) for n in (view.width, view.height))
    if scale > 1 or (w, h) != expected:
        raise ValueError(f"Map size {w}x{h} incompatible with {view.image.name}")


def native_grid(array: np.ndarray, view: View) -> np.ndarray:
    """Nearest source center at (dst + 0.5) * src_size / dst_size - 0.5."""
    h, w = array.shape[:2]
    if (h, w) == (view.height, view.width):
        return array
    y = ((2 * np.arange(view.height) + 1) * h) // (2 * view.height)
    x = ((2 * np.arange(view.width) + 1) * w) // (2 * view.width)
    return array[y[:, None], x]


def export_maps(view: View, maps: Path, priors: Path | None, dst: Path, frame: str, index):
    stem = view.image.stem
    src = maps / ("2333_" + stem)
    z = read_dmb(src / "depths_geom.dmb", 1)
    if index is None:
        check_size(view, z.shape[1], z.shape[0])
    elif z.shape != index[view.vid]:
        raise ValueError(f"Depth shape differs from views.csv in {src}")
    normals = read_dmb(src / "normals.dmb", 3)
    cost = read_dmb(src / "costs.dmb", 1)
    if normals.shape[:2] != z.shape or cost.shape != z.shape:
        raise ValueError(f"Mismatched DMB shapes in {src}")

    valid_z = np.isfinite(z) & (z > 0)
    z[~valid_z] = 0
    normals[~valid_z] = 0
    # ResultSink delivers WORLD normals. The separate *_normal.dmb priors
    # from generate_priors.py are camera-frame and must not be used here.
    if frame == "camera":
        normals[~np.isfinite(normals).all(axis=2)] = 0
        normals = normals @ view.T_cw[:3, :3].T.astype(np.float32)
    valid = valid_z & normalize(normals) & np.isfinite(cost)
    conf = np.exp(-np.clip(cost, 0, 2) / 0.35)
    conf[~valid] = 0
    conf = native_grid(conf, view)
    edge_path = priors / (stem + "_edge.png") if priors else None
    has_edge = edge_path is not None and edge_path.is_file()
    masked = 0
    if has_edge:
        edge = cv2.imread(str(edge_path), cv2.IMREAD_GRAYSCALE)
        if edge is None or edge.shape not in (z.shape, conf.shape):
            raise ValueError(f"Invalid edge mask or shape: {edge_path}")
        mask = native_grid(edge, view) > 0
        masked = int(np.count_nonzero(mask & (conf > 0)))
        conf[mask] = 0

    stats = {"map_size_wh": list(z.shape[::-1]), "edge_mask": has_edge,
             "edge_suppressed": masked, "valid_pixels": int(np.count_nonzero(conf))}
    depth = native_grid(z, view)
    np.save(dst / "depths" / (stem + ".npy"), depth, allow_pickle=False)
    np.save(dst / "normals" / (stem + ".npy"), native_grid(normals, view), allow_pickle=False)
    np.save(dst / "conf" / (stem + ".npy"), conf, allow_pickle=False)
    return stats, depth, conf


def depth_observations(view: View, xyz, depth, conf, limit: int) -> np.ndarray:
    """Project final vertices, accepting only visible, confident, depth-supported pixels."""
    cam = np.einsum("ij,nj->ni", view.T_cw[:3, :3], xyz) + view.T_cw[:3, 3]
    ids = np.flatnonzero(cam[:, 2] > 0)
    uv = cam[ids, :2] / cam[ids, 2:3] * view.params[:2] + view.params[2:]
    inside = ((uv >= 0) & (uv < (view.width, view.height))).all(axis=1)
    ids, uv = ids[inside], uv[inside]
    # COLMAP coordinates include the half-pixel offset, so floor indexes
    # the nearest native pixel. Check camera Z, never Euclidean ray length.
    x, y = uv.astype(np.int64).T
    z = depth[y, x]
    error = np.abs(cam[ids, 2] - z)
    valid = (conf[y, x] >= np.exp(np.float32(-1))) & (error <= 0.01 * z)
    if not valid.any():
        raise ValueError(f"No depth-supported projections for {view.image.name} with --depth-tracks")
    pixel = y * view.width + x
    candidates = np.flatnonzero(valid)
    ranked = candidates[np.lexsort((error[valid], pixel[valid]))]
    # Keep the best Z match per pixel, then cover the image in scan order.
    chosen = ranked[np.r_[True, np.diff(pixel[ranked]) != 0]]
    if len(chosen) > limit:
        chosen = chosen[((2 * np.arange(limit) + 1) * len(chosen)) // (2 * limit)]
    obs = np.empty(len(chosen), POINT2D)
    obs["xy"], obs["id"] = uv[chosen], ids[chosen] + 1
    return obs


def write_supervision(args, views, xyz, dst, manifest, index):
    for kind in ("depths", "normals", "conf"):
        (dst / kind).mkdir(parents=True)
    observations = {}
    for v, entry in zip(views, manifest["views"]):
        stats, depth, conf = export_maps(v, args.maps_dir, args.priors_dir, dst, args.normal_frame, index)
        entry.update(stats)
        if args.depth_tracks:
            observations[v.vid] = depth_observations(v, xyz, depth, conf, args.depth_tracks)
            entry["projected_points"] = len(observations[v.vid])
        del depth, conf
    manifest["supervision"] = {
        "maps_dir": str(args.maps_dir.resolve()),
        "priors_dir": str(args.priors_dir.resolve()) if args.priors_dir else None,
        "views_csv_checked": index is not None,
        "files": "supervision/{depths,normals,conf}/<image stem>.npy; float32 HW, HWC, HW",
        "grid": "native image size; center-aligned nearest neighbor, no boundary blending",
        "depth": "camera Z, original scene units, invalid = 0",
        "source_normal_frame": "world", "normal_frame": args.normal_frame,
        "applied_rotation": "R_cw" if args.normal_frame == "camera" else "identity",
        "normal_transform": "n_camera = R_cw @ n_world; unit XYZ, invalid = 0",
        "confidence": "exp(-clip(cost,0,2)/0.35); zero for invalid Z, normal, cost or nonzero edge"
    }
    if args.depth_tracks:
        manifest["tracks"] = (f"Derived projections, up to {args.depth_tracks} per view; "
                              "confidence >= exp(-1), Z error <= 1%; no measured SfM tracks")
    return observations


def export(args) -> dict:
    """Publish a complete dataset atomically, never mixing it with a previous run."""
    out = args.out
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    if out.resolve().is_relative_to((args.scene / "images").resolve()):
        raise ValueError("Output inside input images would create a recursive dataset")
    if args.priors_dir and not args.maps_dir:
        raise ValueError("--priors-dir requires --maps-dir for confidence masking")
    if args.depth_tracks < 0 or (args.depth_tracks and not args.maps_dir):
        raise ValueError("--depth-tracks requires a nonnegative limit and --maps-dir")
    if args.target_points < 1:
        raise ValueError("--target-points must be positive")
    ratio = args.flat_ratio
    if ratio is None:
        ratio = 0.05 if args.profile == "indoor" else 0.10
    if not 0 < ratio < 1:
        raise ValueError("--flat-ratio must lie strictly between 0 and 1")

    ply = args.ply or (args.maps_dir or args.scene) / "ACMMP_model.ply"
    views = [read_view(args.scene, vid) for vid in view_ids(args.scene)]
    index = map_index(args.maps_dir, views) if args.maps_dir else None
    ply_index = index if ply.parent == args.maps_dir else None
    if ply.name == "ACMMP_model.ply" and ply.parent != args.maps_dir:
        ply_index = map_index(ply.parent, views)
    if args.maps_dir:
        for v in views:
            for name in ("depths_geom.dmb", "normals.dmb", "costs.dmb"):
                path = args.maps_dir / ("2333_" + v.image.stem) / name
                if not path.is_file():
                    raise FileNotFoundError(f"Missing map: {path}")
    if args.priors_dir and not any((args.priors_dir / (v.image.stem + "_edge.png")).is_file()
                                   for v in views):
        raise ValueError(f"No matching *_edge.png masks in {args.priors_dir}")
    manifest = {
        "format_version": 1, "scene": str(args.scene.resolve()), "ply": str(ply.resolve()),
        "ply_views_csv_checked": ply_index is not None,
        "image_mode": args.image_mode, "profile": args.profile, "target_points": args.target_points,
        "pose": "T_cw: X_camera = R_cw @ X_world + t_cw, Hamilton qvec wxyz",
        "camera_axes": "OpenCV: x right, y down, z forward",
        "pixel_centers": "ACMMP (0,0) -> COLMAP (0.5,0.5); add 0.5 to cx,cy",
        "cloud_frame": "world XYZ and unit normals; original scene units; RGB uint8",
        "sampling": "adaptive Morton voxels; mean XYZ and RGB, normalized mean normals",
        "tracks": "empty: fused vertices have no measured 2D correspondences",
        "views": [{"view_id": v.vid, "image_id": i, "camera_id": i, "image": v.image.name,
                   "size_wh": [v.width, v.height]} for i, v in enumerate(views, 1)]
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acmmp-", dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        export_images(views, stage / "images", args.image_mode)
        cloud, counts = clean_cloud(read_ply(ply))
        cloud = adaptive_downsample(cloud, args.target_points)
        manifest["points"] = dict(counts, exported=len(cloud.xyz))
        observations = {}
        if args.maps_dir:
            observations = write_supervision(args, views, cloud.xyz, stage / "supervision", manifest, index)
        write_model(stage / "sparse" / "0", views, cloud, observations)
        (stage / "points3D.ply").symlink_to("sparse/0/points3D.ply")
        (stage / "colmap").mkdir()
        (stage / "colmap" / "sparse").symlink_to("../sparse", target_is_directory=True)
        if args.init_gaussians:
            write_gaussians(stage / "init_gaussians.npz", cloud, ratio)
            manifest["init_gaussians"] = {
                "file": "init_gaussians.npz", "order": "PLY row i = point3D_id i+1",
                "q_surfel": "wxyz, local (t1,t2,n) to world", "flat_ratio": ratio,
                "scale": "linear scene units: (s_tangent, s_tangent, s_normal); tangent = half median 4-NN"
            }
        (stage / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(out)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True, help="ACMMP input with cams/ and images/")
    parser.add_argument("--out", "--output", type=Path, required=True, help="new dataset directory")
    parser.add_argument("--ply", type=Path, help="default: ACMMP_model.ply in --maps-dir or --scene")
    parser.add_argument("--maps-dir", type=Path, help="export depth, world normals and cost from 2333_*")
    parser.add_argument("--priors-dir", type=Path, help="mask confidence with matching *_edge.png")
    parser.add_argument("--depth-tracks", type=int, default=0, metavar="N",
                        help="up to N depth-supported projections per view (requires maps, default off)")
    parser.add_argument("--normal-frame", choices=("camera", "world"), default="camera",
                        help="supervision normals only (default: OpenCV camera)")
    parser.add_argument("--image-mode", choices=("symlink", "copy"), default="symlink",
                        help="link original images (default) or copy their bytes")
    parser.add_argument("--profile", choices=("indoor", "outdoor"), default="indoor",
                        help="surfel thickness preset (default: indoor)")
    parser.add_argument("--target-points", type=int, default=500000, help="point budget (default: 500000)")
    parser.add_argument("--init-gaussians", action="store_true", help="write init_gaussians.npz")
    parser.add_argument("--flat-ratio", type=float, help="normal/tangent radius (indoor 0.05, outdoor 0.10)")
    args = parser.parse_args(argv)
    try:
        result = export(args)
    except (ValueError, OSError, KeyError, cv2.error) as exc:
        parser.error(str(exc))
    counts = result["points"]
    print(f"Exported {len(result['views'])} views, {counts['exported']}/{counts['input']} points "
          f"to {args.out} ({counts['invalid']} invalid, {counts['outliers']} outliers)")


if __name__ == "__main__":
    main()
