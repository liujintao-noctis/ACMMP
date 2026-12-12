"""Pass calibrated COLMAP observations to the same C++ selector used by the SDK."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def select_views(ordered, cameras, points, views, config, directory, timestamps=None,
                 executable=None):
    if executable is None:
        installed = Path(__file__).resolve().parents[3] / "bin" / "acmmp_select_views"
        executable = installed if installed.is_file() else shutil.which("acmmp_select_views")
    if not executable:
        raise FileNotFoundError("specify --selector /path/to/acmmp_select_views")
    times = {}
    if timestamps:
        with Path(timestamps).open() as f:
            for row in csv.DictReader(f):
                if row["name"] in times:
                    raise ValueError("duplicate image timestamp: " + row["name"])
                times[row["name"]] = int(row["timestamp_us"])
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(mode="w+t", dir=directory.parent) as data:
        print(len(points), len(ordered), file=data)
        for pid, p in points.items():
            print(pid, *p.xyz, file=data)
        for i, (im, (path, k, t, lo, hi)) in enumerate(zip(ordered, views, strict=True)):
            cam = cameras[im.camera_id]
            visible = im.point3D_ids >= 0
            name = json.dumps(os.fspath(path.resolve()), ensure_ascii=False)
            print(i, name, times.get(im.name, "-"), cam.width, cam.height, *k.flat, *t.flat,
                  lo, hi, visible.sum(), file=data)
            for pid, xy in zip(im.point3D_ids[visible], im.xys[visible], strict=True):
                print(pid, *(xy - .5), file=data)
        data.seek(0)
        subprocess.run([executable, config, directory], stdin=data, check=True)
    with (directory / "frames.csv").open() as f:
        selected = [int(r["view_id"]) for r in csv.DictReader(f) if r["selected"] == "1"]
    index = {old: new for new, old in enumerate(selected)}
    edges, scores = ([[] for _ in selected] for _ in range(2))
    with (directory / "sources.csv").open() as f:
        for r in csv.DictReader(f):
            i = index[int(r["view_id"])]
            edges[i].append(index[int(r["source_id"])])
            scores[i].append(float(r["base_score"]))
    with (directory / "mapping.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["view_id", "colmap_id", "name", "output_id"])
        for i, im in enumerate(ordered):
            out.writerow([i, im.id, im.name, index.get(i, "")])
    return selected, edges, scores
