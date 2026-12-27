"""Compare complete v4-fast reconstruction outputs, optionally including generated priors.

This is a strict byte comparison. Timings and machine-specific diagnostics are
excluded. Run it on two separate output directories before removing the maps.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from acmmp_io import read_pair_ids


def digest(path, shape=None):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        if shape:
            h, w, channels = shape
            header = src.read(16)
            if (header != struct.pack("<4I", 1, h, w, channels)
                    or path.stat().st_size != 16 + h * w * channels * 4):
                raise ValueError(f"Invalid DMB shape or length in {path}")
            sha.update(header)
        for block in iter(lambda: src.read(1 << 20), b""):
            sha.update(block)
        if not src.tell():
            raise ValueError(f"Empty output in {path}")
    return sha.hexdigest()


def manifest(output, priors=None):
    ids = read_pair_ids(output / "input_pairs.txt")
    with (output / "views.csv").open(newline="") as file:
        views = list(csv.DictReader(file))
    if [int(v["view_id"]) for v in views] != ids:
        raise ValueError(f"Missing or reordered views in {output}")
    files = {name: digest(output / name)
             for name in ("input_pairs.txt", "views.csv", "ACMMP_model.ply")}
    for view, vid in zip(views, ids):
        h, w = int(view["height"]), int(view["width"])
        if min(w, h) < 1:
            raise ValueError(f"Invalid dimensions for view {vid}")
        for name, channels in (("depths_geom", 1), ("normals", 3), ("costs", 1)):
            key = f"2333_{vid:08d}/{name}.dmb"
            files[key] = digest(output / key, (h, w, channels))
        if priors is not None:
            for name, channels in (("depth", 1), ("normal", 3), ("conf", 1)):
                key = f"{vid:08d}_{name}.dmb"
                files["priors/" + key] = digest(priors / key, (h, w, channels))
            key = f"{vid:08d}_edge.png"
            files["priors/" + key] = digest(priors / key)
    unexpected = [p for p in output.glob("2333_*/*.dmb")
                  if p.relative_to(output).as_posix() not in files]
    if priors is not None:
        unexpected.extend(p for pattern in ("*.dmb", "*_edge.png") for p in priors.glob(pattern)
                          if "priors/" + p.name not in files)
    if unexpected:
        raise ValueError(f"Unexpected output {unexpected[0]}")
    return files


def compare(reference, candidate):
    keys = sorted(reference.keys() | candidate.keys())
    return [name for name in keys if reference.get(name) != candidate.get(name)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-priors", type=Path)
    parser.add_argument("--candidate-priors", type=Path)
    args = parser.parse_args(argv)
    if bool(args.reference_priors) != bool(args.candidate_priors):
        parser.error("provide both prior directories or neither")
    if args.reference.samefile(args.candidate):
        parser.error("reference and candidate must be separate runs")
    ref = manifest(args.reference, args.reference_priors)
    result = manifest(args.candidate, args.candidate_priors)
    differences = compare(ref, result)
    print(json.dumps(dict(reference=ref, candidate=result, differences=differences), indent=2))
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main())
