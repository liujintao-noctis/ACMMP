"""Exercise the installed wire format with a tiny CPU-only rectified scene."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from validate_seed_bundle import read_points, validate


def scene(root):
    ids = [2, 5, 9]
    source, maps = root / "input", root / "maps"
    sparse = source / "sparse/0"
    for folder in (source / "cams", source / "images", sparse, maps):
        folder.mkdir(parents=True)
    split = dict(scene="calibrated box", train=ids, test=[11])
    (source / "split.json").write_text(json.dumps(split))
    (sparse / "cameras.txt").write_text("3 PINHOLE 160 160 100 100 80 80\n")
    images, pair = [], [str(len(ids))]
    header = "view_id,width,height,fx,fy,cx,cy," + ",".join(f"T_cw_{i}" for i in range(16))
    views = [header]
    for index, vid in enumerate(ids):
        name = f"{vid:08d}"
        image = name + ".png"
        dx = (index - 1) * .12
        t = np.eye(4)
        t[0, 3] = dx
        k = [100, 0, 79.5, 0, 100, 79.5, 0, 0, 1]
        Image.new("RGB", (160, 160), (90 + index, 4, 255)).save(source / "images" / image)
        with (source / "cams" / (name + "_cam.txt")).open("w") as cam:
            print("extrinsic", *t.flat, "intrinsic", *k, 1, .1, 50, 5, file=cam)
        pair += [str(vid), "2 " + " ".join(f"{v} 1" for v in ids if vid != v)]
        images += [f"{index+1} 1 0 0 0 {dx} 0 0 3 {image}",
                   f"{80+100*dx/3} 80 1 {80+100*dx/4} 80 2"]
        views.append(",".join(map(str, [vid, 160, 160, 100, 100, 79.5, 79.5, *t.flat])))
        folder = maps / ("2333_" + name)
        folder.mkdir()
        for path, values in [("depths_geom.dmb", [3]), ("normals.dmb", [0, 0, -1])]:
            with (folder / path).open("wb") as out:
                out.write(struct.pack("<4I", 1, 160, 160, len(values)))
                np.tile(np.array(values, "<f4"), (160, 160, 1)).tofile(out)
    (sparse / "images.txt").write_text("\n".join(images) + "\n")
    (sparse / "points3D.txt").write_text("1 0 0 3 100 4 255 0 1 0 2 0 3 0\n"
                                         "2 0 0 4 100 4 255 0 1 1 2 1 3 1\n")
    (source / "pair.txt").write_text("\n".join(pair))
    (maps / "input_pairs.txt").write_text("\n".join(pair))
    (maps / "views.csv").write_text("\n".join(views) + "\n")
    count = 129**2
    with (maps / "ACMMP_model.ply").open("wb") as stream:
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n".encode())
        for field in "x y z nx ny nz".split():
            stream.write(f"property float {field}\n".encode())
        for field in "red green blue".split():
            stream.write(f"property uchar {field}\n".encode())
        stream.write(b"end_header\n")
        for i in range(-64, 65):
            for j in range(-64, 65):
                stream.write(struct.pack("<6f3B", i*.026, j*.026, 3., 0., 0., -1., 0, 0, 0))
    return source, maps


def reject(cmd, reason):
    failed = subprocess.run(cmd, capture_output=True, text=True)
    if not failed.returncode or reason not in failed.stderr:
        raise AssertionError((cmd, reason, failed.returncode, failed.stderr))


def check(root, select, post, reconstruct):
    source, maps = scene(root)
    subset, output = root / "subset", root / "bundle"
    selection = [select, "--profile", "gs-seed", "--input", source, "--output", subset]
    subprocess.run(selection, check=True)
    if len((subset / "sparse.csv").read_text().splitlines()) != 7:
        raise AssertionError("missing prior anchors")
    if not all(f.is_symlink() for f in (subset / "images").iterdir()):
        raise AssertionError("selection copied RGB files")
    replay = [post, "--mode", "gs-seed", "--scene", source, "--in", maps, "--out", output]
    subprocess.run(replay, check=True)
    receipt = validate(output, source / "split.json")
    if receipt["fallback"]["n"] != 1 or receipt["seed"]["min_support"] != 3:
        raise AssertionError(receipt)
    points = read_points(output / "seed_points.ply")
    if (points["red"] != 91).any() or list(output.rglob("*.dmb")):
        raise AssertionError("wrong median color or unexpected DMB output")
    reject(replay, "already exists")
    reject(selection + ["--gs-seed-keyframes", "2"], ">= 3")
    reject(selection + ["--gs-seed-keyframes", "4"], "keyframe count")
    reject([reconstruct, "--input", source, "--output", output, "--profile", "dense",
            "--gs-seed-keyframes", "3"], "--gs-seed-keyframes")
    reject([reconstruct, "--input", source, "--output", output, "--profile", "gs-seed",
            "--save-cost", "1"], "cost maps")
    reject([reconstruct, "--input", source, "--output", output, "--profile", "tuning.json",
            "--profile-file", "other.json"], "duplicate runtime profile")
    bad = root / "bad"
    (maps / "input_pairs.txt").write_text("3\n2 1 11 1\n5 1 2 1\n9 1 2 1\n")
    reject([*replay[:-1], bad], "source ID")
    path = source / "sparse/0/points3D.txt"
    path.write_text(path.read_text().replace("3 1\n", "4 1\n"))
    reject([*selection[:-1], bad], "track observation")
    (source / "split.json").write_text('{"scene":"box","train":[2,5,9],"test":[2]}')
    reject([*selection[:-1], bad], "overlapping")
    if bad.exists():
        raise AssertionError("published a bundle after invalid input")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), *sys.argv[1:])
