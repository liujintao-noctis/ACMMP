#!/usr/bin/env python3
"""Validate a SceneSeedContract v1 cameras.json bundle without ACMMP or a GPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

POSITION = ("x", "y", "z")
NORMAL = ("nx", "ny", "nz")
FIELDS = ([(name, "float", "<f4") for name in POSITION + NORMAL] +
          [(name, "uchar", "u1") for name in ("red", "green", "blue")] +
          [("scale_t", "float", "<f4"), ("flat_flag", "uchar", "u1"),
           ("support_views", "ushort", "<u2"), ("confidence", "float", "<f4")])
VERTEX = np.dtype([(name, dtype) for name, _, dtype in FIELDS])
TRACKS = {"point_id": "<i8", "xyz": "<f8", "rgb": "u1", "error": "<f4",
          "offsets": "<i8", "image_id": "<i4", "keypoint": "<i4", "xy_colmap": "<f8"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(path):
    require(path.is_file() and not path.is_symlink(), f"expected a regular file: {path.name}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def camera_digest(folder):
    files = sorted(folder.iterdir())
    require([f.name for f in files] == ["cameras.json", "support.npz", "tracks.npz"],
            "unexpected camera payload")
    contents = "".join(f"{sha256(regular(f))}  {f.name}\n" for f in files)
    return hashlib.sha256(contents.encode("ascii")).hexdigest()


def split_digest(manifest):
    fields = ("scene_name", "train_image_ids", "val_image_ids", "mvs_keyframe_ids")
    text = json.dumps({k: manifest[k] for k in fields}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON constant: {value}")

    return json.loads(regular(path).read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_constant=invalid)


def check_manifest(m):
    expected = {"schema_version": "1.0", "producer": "acmmp_v5", "profile": "gs-seed",
                "coordinate_convention": "opencv_cam_T_cw",
                "pixel_center_convention": "colmap_half_pixel"}
    for key, value in expected.items():
        require(m[key] == value, f"invalid {key}")
    require(isinstance(m["scene_name"], str) and m["scene_name"].strip(), "empty scene name")
    require(re.fullmatch("[0-9a-f]{7,40}", m["producer_commit"]), "invalid producer commit")
    require(m["leakage_verified"] is True, "unverified split")
    edge = m["mvs_max_size"]
    require(type(edge) is int and 2 <= edge <= 65535, "invalid MVS long edge")
    scale = m["scene_scale_m"]
    require(type(scale) in (int, float) and math.isfinite(scale) and scale > 0, "invalid scale")
    vector(m["local_origin_offset_xyz"], (3,), "origin")

    train, val, keys = (m[k] for k in ("train_image_ids", "val_image_ids", "mvs_keyframe_ids"))
    for ids in (train, val, keys):
        require(isinstance(ids, list) and all(
            isinstance(i, str) and re.fullmatch(r"0|[1-9][0-9]*", i) and int(i) <= 2147483647
            for i in ids) and len(set(ids)) == len(ids), "invalid or duplicate image IDs")
    require(set(train).isdisjoint(val), "validation image in training set")
    require(len(keys) >= 2 and set(keys).issubset(train), "invalid keyframe subset")
    require(m["split_sha256"] == split_digest(m), "split digest mismatch")
    if "source_split_sha256" in m:
        require(re.fullmatch("[0-9a-f]{64}", m["source_split_sha256"]), "invalid source digest")
    return train, val, keys


def vector(values, shape, label):
    raw = np.asarray(values)
    require(raw.shape == shape and raw.dtype.kind in "fiu" and np.isfinite(raw).all(),
            f"invalid {label}")
    return raw.astype(np.float64)


def check_camera(row):
    require(row["role"] == "train", "non-training camera")
    require(type(row["id"]) is int and all(type(row[k]) is int and row[k] > 0
                                           for k in ("width", "height")), "invalid camera size or ID")
    transform = vector(row["T_cw"], (4, 4), "T_cw")
    rotation = transform[:3, :3]
    require(np.array_equal(transform[3], [0, 0, 0, 1]) and
            np.max(abs(rotation.T @ rotation - np.eye(3))) < 1e-6 and
            abs(np.linalg.det(rotation) - 1) < 1e-6, "non-rigid T_cw")
    k = vector(row["K_colmap"], (3, 3), "K_colmap")
    require(np.array_equal(k[2], [0, 0, 1]) and k[0, 1] == k[1, 0] == 0 and
            min(k[0, 0], k[1, 1]) > 0, "invalid pinhole intrinsics")
    integer = vector(row["K_integer"], (3, 3), "K_integer")
    integer[:2, 2] += .5
    require(np.max(abs(k - integer)) < 1e-8, "principal point half-pixel mismatch")


def check_reference(reference, m, train, val):
    if reference is None:
        return None
    path = regular(Path(reference))
    require(sha256(path) == m["source_split_sha256"], "source split digest mismatch")
    ref = read_json(path)
    require(ref["scene"] == m["scene_name"] and
            list(map(str, ref["train"])) == train and list(map(str, ref["test"])) == val,
            "source split mismatch")
    if "images" in ref:
        images = ref["images"]
        require(set(images) == set(train + val), "incomplete source image table")
        hashes = {row["sha256"] for row in images.values()}
        require(len(hashes) == len(images) and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
                "invalid or duplicated source RGB digest")
        return images
    return None


def check_images(camera_dir, image_dir, train, reference):
    data = read_json(camera_dir / "cameras.json")
    require(data["model"] == "PINHOLE" and data["units"] == "m" and
            data["tracks"] == "tracks.npz", "unsupported camera convention")
    rows = data["cameras"]
    require([str(row["id"]) for row in rows] == train, "camera IDs or order mismatch")
    names = {p.name for p in image_dir.iterdir()}
    require(len(names) == len(rows) and names == {row["image"] for row in rows},
            "image set differs from train cameras")
    hashes = set()
    for row in rows:
        check_camera(row)
        path = image_dir / row["image"]
        require(path.is_symlink() and path.is_file(), "expected a live training image symlink")
        digest = sha256(path)
        require(row["sha256"] == digest and digest not in hashes, "wrong or duplicate RGB image")
        hashes.add(digest)
        with Image.open(path) as image:
            require(image.mode == "RGB" and image.size == (row["width"], row["height"]),
                    "RGB mode or dimensions mismatch")
            image.verify()
        if reference is not None:
            ref = reference[str(row["id"])]
            require(all(ref[k] == row[k] for k in ("role", "image", "width", "height", "sha256"))
                    and np.max(abs(vector(ref["K"], (3, 3), "K") - row["K_integer"])) < 1e-8
                    and np.max(abs(vector(ref["T_cw"], (4, 4), "pose") - row["T_cw"])) < 1e-7,
                    "camera differs from split reference")
    return {row["id"]: row for row in rows}


def arrays(path, types):
    with zipfile.ZipFile(regular(path)) as archive:
        require(sorted(archive.namelist()) == sorted(k + ".npy" for k in types),
                f"invalid array list in {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k] for k in types}
    for key, dtype in types.items():
        require(result[key].dtype == np.dtype(dtype), f"invalid dtype for {key}")
    return result


def project(xyz, row):
    t = np.asarray(row["T_cw"])
    camera = xyz @ t[:3, :3].T + t[:3, 3]
    uvw = camera @ np.asarray(row["K_colmap"]).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return uvw[:, :2] / uvw[:, 2:], camera[:, 2]


def check_tracks(folder, rows):
    data = arrays(folder / "tracks.npz", TRACKS)
    xyz, point, offsets = data["xyz"], data["point_id"], data["offsets"]
    ids, keypoint, xy = data["image_id"], data["keypoint"], data["xy_colmap"]
    n, count = len(point), len(ids)
    require(n > 0 and point.shape == (n,) and len(np.unique(point)) == n and (point >= 0).all(),
            "invalid sparse point IDs")
    require(offsets.shape == (n + 1,) and offsets[0] == 0 and offsets[-1] == count and
            ((offsets >= 0) & (offsets <= count)).all() and (np.diff(offsets) >= 2).all(),
            "invalid track offsets")
    require(ids.shape == keypoint.shape == (count,) and xy.shape == (count, 2) and
            xyz.shape == data["rgb"].shape == (n, 3) and data["error"].shape == (n,),
            "invalid track shapes")
    require(all(np.isfinite(a).all() for a in data.values()) and (keypoint >= 0).all()
            and (data["error"] >= 0).all(), "invalid track values")
    require(set(np.unique(ids)).issubset(rows), "non-training camera in sparse track")
    require((np.maximum.reduceat(ids, offsets[:-1]) != np.minimum.reduceat(ids, offsets[:-1])).all(),
            "track observed by only one camera")
    owner = np.repeat(np.arange(n), np.diff(offsets))
    errors = np.empty(count)
    votes = np.zeros(n, np.int64)
    for image_id, row in rows.items():
        idx = np.flatnonzero(ids == image_id)
        require(len(np.unique(keypoint[idx])) == len(idx), "reused image keypoint")
        uv, z = project(xyz[owner[idx]], row)
        require((z > 0).all() and np.isfinite(uv).all(), "sparse point behind camera")
        votes[np.unique(owner[idx])] += 1
        errors[idx] = np.linalg.norm(uv - xy[idx], axis=1)
    median = float(np.median(errors))
    require(median < 3., "sparse reprojection error exceeds tolerance")
    return xyz, votes, dict(sparse_points=n, observations=count, test_observations=0,
                            median_error_px=median)


def read_points(path):
    with regular(path).open("rb") as stream:
        header = []
        while True:
            line = stream.readline(512)
            require(0 < len(line) < 512 and stream.tell() < 32768, "bad PLY header length")
            tokens = line.decode("ascii").split()
            if tokens == ["end_header"]:
                break
            if tokens and tokens[0] not in ("comment", "obj_info"):
                header.append(tokens)
        require(header[:2] == [["ply"], ["format", "binary_little_endian", "1.0"]],
                "invalid PLY format")
        require(len(header) == len(FIELDS) + 3 and len(header[2]) == 3 and
                header[2][:2] == ["element", "vertex"] and header[2][2].isdecimal(),
                "invalid PLY element")
        count = int(header[2][2])
        require(header[3:] == [["property", kind, name] for name, kind, _ in FIELDS],
                "wrong PLY field type, name or order")
        require(path.stat().st_size == stream.tell() + count * VERTEX.itemsize, "PLY size mismatch")
        return np.fromfile(stream, dtype=VERTEX, count=count)


def columns(points, names):
    return np.column_stack([points[key] for key in names]).astype(np.float64)


def check_cloud(path, m, lower, upper, count):
    require(sha256(regular(path)) == m["sha256"][path.name], f"{path.name} digest mismatch")
    points = read_points(path)
    require(len(points) == count, "PLY count mismatch")
    require(all(np.isfinite(points[k]).all() for k in VERTEX.names), "non-finite point")
    error = abs(np.linalg.norm(columns(points, NORMAL), axis=1) - 1.)
    require((error < 1e-4).all(), "non-unit normal")
    require((points["scale_t"] > 0).all(), "non-positive scale")
    require((points["flat_flag"] <= 1).all(), "non-binary flat flag")
    support = points["support_views"]
    require(((support >= lower) & (support <= upper)).all(), "support outside allowed range")
    score = points["confidence"]
    require(((score >= 0) & (score <= 1)).all(), "invalid confidence")
    return points, dict(n=count, normal_error_max=float(error.max(initial=0)),
                        min_support=int(support.min()) if count else None)


def check_support(folder, keys, points, rows, sample):
    masks = arrays(folder / "support.npz", {"image_ids": "<i4", "packed": "u1"})
    packed, n = masks["packed"], len(points)
    require(masks["image_ids"].tolist() == list(map(int, keys)) and
            packed.shape == (len(keys), (n + 7) // 8), "invalid support table")
    if n % 8:
        require(not (packed[:, -1] & ((1 << (8 - n % 8)) - 1)).any(), "nonzero padding bits")
    idx = np.random.default_rng(42).choice(n, min(n, max(sample, 32)), replace=False)
    xyz = columns(points[idx], POSITION)
    totals = np.zeros(n, np.int64)
    min_z, max_error = math.inf, 0.
    for mask, key in zip(packed, keys):
        bits = np.unpackbits(mask, count=n)
        totals += bits
        x = xyz[bits[idx].astype(bool)]
        if not len(x):
            continue
        row = rows[int(key)]
        uv, z = project(x, row)
        require((z > 0).all() and (uv >= 0).all() and
                (uv < [row["width"], row["height"]]).all(), "support behind or outside camera")
        q = np.asarray(row["T_cw"]) @ np.column_stack((x, np.ones(len(x)))).T
        integer = np.asarray(row["K_integer"]) @ q[:3]
        error = np.max(abs((integer[:2] / integer[2]).T + .5 - uv))
        require(error < 1e-7, "half-pixel projection mismatch")
        min_z, max_error = min(min_z, float(z.min())), max(max_error, float(error))
    require(np.array_equal(totals, points["support_views"]), "support bit counts disagree")
    return dict(sampled=len(idx), min_depth=min_z, max_half_pixel_error=max_error)


def validate(bundle, reference=None, sample=512):
    root = Path(bundle)
    camera_dir, images = root / "cameras", root / "images"
    require(all(d.is_dir() and not d.is_symlink() for d in (camera_dir, images)),
            "expected two real directories")
    path = root / "manifest.json"
    m = read_json(path)
    train, val, keys = check_manifest(m)
    ref = check_reference(reference, m, train, val)
    require(camera_digest(camera_dir) == m["sha256"]["cameras"], "camera digest mismatch")
    rows = check_images(camera_dir, images, train, ref)
    sparse, votes, tracks = check_tracks(camera_dir, rows)
    stats = m["seed_stats"]
    for key in ("raw_fused_points", "final_seed_points", "flat_points", "detail_points",
                "sfm_fallback_points"):
        require(type(stats[key]) is int and stats[key] >= 0, f"invalid {key}")
    count = stats["final_seed_points"]
    require(10000 <= count <= 400000 and count <= stats["raw_fused_points"], "seed count out of range")
    lower = 3 if len(train) > 32 else 2
    points, info = check_cloud(root / "seed_points.ply", m, lower, len(keys), count)
    flat = int(points["flat_flag"].sum())
    require(flat == stats["flat_points"] and count - flat == stats["detail_points"],
            "flat/detail count mismatch")
    projection = check_support(camera_dir, keys, points, rows, sample)
    extra = root / "sfm_fallback.ply"
    fallback = None
    if stats["sfm_fallback_points"] or extra.exists() or extra.is_symlink() or extra.name in m["sha256"]:
        b, fallback = check_cloud(extra, m, lower, len(train), stats["sfm_fallback_points"])
        if len(b):
            xyz = columns(b, POSITION)
            gap = cKDTree(columns(points, POSITION)).query(xyz)[0]
            require((gap > .012).all(), "fallback within 12 mm of a seed")
            distance, index = cKDTree(sparse.astype(np.float32)).query(xyz)
            require((distance == 0).all() and (votes[index] >= b["support_views"]).all(),
                    "fallback missing sparse track support")
            fallback["min_gap_m"] = float(gap.min())
    return dict(ok=True, scene=m["scene_name"], manifest_sha256=sha256(path),
                train=len(train), val=len(val), keyframes=len(keys), seed=info, fallback=fallback,
                **tracks, **projection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--reference", type=Path, help="original split JSON including train and test")
    parser.add_argument("--sample", type=int, default=512, help="sample at least 32 seeds")
    parser.add_argument("--out", type=Path, help="also write a new JSON receipt")
    args = parser.parse_args()
    try:
        result = validate(args.bundle, args.reference, args.sample)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as out:
                print(text, file=out)
        print(text)
    except Exception as error:
        print(json.dumps(dict(ok=False, reason=str(error), error=type(error).__name__)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
