"""Convert a rectified COLMAP reconstruction into a new scene."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from colmap_reader import read_model
from scene import write_scene


def write_seed_tracks(dest, cameras, ordered, points):
    """Keep both sides of a train-only model for the native association audit."""
    folder = dest / 'sparse' / '0'
    folder.mkdir(parents=True)
    names = json.loads((dest / 'scene.json').read_text())
    with (folder / 'cameras.txt').open('x') as out:
        for c in cameras.values():
            print(c.id, c.model, c.width, c.height, *c.params, file=out)
    with (folder / 'images.txt').open('x') as out:
        for image, row in zip(ordered, names, strict=True):
            print(image.id, *image.qvec, *image.tvec, image.camera_id, row['name'], file=out)
            pairs = zip(image.xys, image.point3D_ids, strict=True)
            print(' '.join(f'{x} {y} {int(pid)}' for (x, y), pid in pairs), file=out)
    with (folder / 'points3D.txt').open('x') as out:
        for point in points.values():
            tracks = zip(point.image_ids, point.point2D_idxs, strict=True)
            print(point.id, *point.xyz, *point.rgb, point.error,
                  *(value for pair in tracks for value in pair), file=out)


def convert(images, files, dest, ext='.bin', selection=None, split=None, limit=0, count=6, edge=0, max_d=192, interval_scale=1.,
            config=None, timestamps=None, selector=None, profile='dense'):
    if profile not in ('dense', 'gs-seed'):
        raise ValueError('unknown conversion profile')
    if profile == 'gs-seed' and any((selection, split, limit, edge, config, timestamps, selector)):
        raise ValueError('gs-seed requires a complete train-only model at native resolution')
    if config and (selection or limit):
        raise ValueError("use frame_selection in the config instead of --limit or --selection")
    if not config and (timestamps or selector):
        raise ValueError("--timestamps and --selector require --config")
    cameras, poses, points = read_model(*files, ext)
    ordered = sorted(poses.values(), key=lambda p: p.name)
    if split:
        train = set(json.loads(split.read_text())['training'])
        ordered = [p for p in ordered if p.name in train]
    if selection:
        with selection.open() as f:
            rows = list(csv.DictReader(f))
        by_name = {p.name: p for p in ordered}
        ordered = [by_name[r['name']] for r in rows]
        neighbors = [list(map(int, r['sources_by_ref_id'].split())) for r in rows]
    elif limit:
        if limit > len(ordered):
            raise ValueError('not enough images')
        ordered = [ordered[i] for i in np.linspace(0, len(ordered)-1, limit).round().astype(int)]
    views, tracks = [], []
    for p in ordered:
        cam = cameras[p.camera_id]
        if cam.model not in ('SIMPLE_PINHOLE', 'PINHOLE'):
            raise ValueError('undistort COLMAP images first')
        fx, fy, cx, cy = (list(cam.params) if cam.model == 'PINHOLE'
                          else [cam.params[0], *cam.params])
        k = np.array([[fx, 0., cx-.5], [0., fy, cy-.5], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3] = np.column_stack((p.qvec2rotmat(), p.tvec))
        ids = set(p.point3D_ids) - {-1}
        tracks.append(ids)
        if config and not ids:
            views.append((images / p.name, k, pose, 0., 0.))
            continue
        if not ids:
            raise ValueError(f'{p.name}: no depth samples')
        z = np.array([points[j].xyz for j in ids]) @ pose[2, :3] + pose[2, 3]
        z = np.sort(z[np.isfinite(z) & (z > 0)])
        if not len(z):
            if not config:
                raise ValueError(f'{p.name}: no positive finite depths')
            views.append((images / p.name, k, pose, 0., 0.))
            continue
        lo, hi = z[int(len(z)*.01)]*.75*.6, z[int(len(z)*.99)]*1.25*1.2
        views.append((images / p.name, k, pose, lo, hi))
    if profile == 'gs-seed':
        # Pair generation is owned by the C++ seed selector. The reference list
        # still identifies the complete set of training views in image order.
        write_scene(dest, views, [[] for _ in views], max_d=max_d,
                    interval_scale=interval_scale, link_images=True)
        write_seed_tracks(Path(dest), cameras, ordered, points)
        return
    if config:
        import tempfile
        from sparse_selection import select_views
        dest = Path(dest)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stats = Path(tmp) / 'selection'
            try:
                selected, neighbors, scores_out = select_views(
                    ordered, cameras, points, views, config, stats, timestamps, selector)
            except Exception:
                failure = dest.with_name(dest.name + '.failed')
                if stats.is_dir() and not failure.exists():
                    stats.rename(failure)
                raise
            views = [views[i] for i in selected]
            write_scene(dest, views, neighbors, edge, max_d, interval_scale, scores_out)
            stats.rename(dest / 'selection')
        return
    if not selection:
        centers = np.linalg.inv(np.stack([v[2] for v in views]))[:, :3, 3]
        scores = np.zeros((len(views), len(views)), dtype=int)
        for i, track in enumerate(tracks):
            for j in range(i):
                shared = track & tracks[j]
                if not shared:
                    continue
                x = np.array([points[q].xyz for q in shared])
                a, b = centers[i]-x, centers[j]-x
                cos = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
                if np.sort(cos)[::-1][int(len(x)*.75)] <= np.cos(np.deg2rad(1)):
                    scores[i, j] = scores[j, i] = len(x)
        neighbors = [[j for j in np.argsort(-s, kind='stable')[:count] if s[j]] for s in scores]
    if min(map(len, neighbors)) < 2:
        raise ValueError('insufficient co-visibility for fusion')
    write_scene(dest, views, neighbors, edge, max_d, interval_scale)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--profile', choices=('dense', 'gs-seed'), default='dense',
                   help='gs-seed links native RGB and retains all train-only sparse tracks')
    p.add_argument('--config', type=Path, help='SDK frame_selection and view_matching YAML')
    p.add_argument('--timestamps', type=Path, help='optional CSV with name,timestamp_us')
    p.add_argument('--selector', type=Path, help='acmmp_select_views executable')
    p.add_argument('--selection', type=Path)
    p.add_argument('--split', type=Path)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--edge', type=int, default=0)
    p.add_argument('--sources', type=int, help='legacy source count (default 6)')
    args = p.parse_args()
    if args.profile == 'gs-seed' and args.sources is not None:
        p.error('gs-seed computes source lists at reconstruction time')
    if args.sources is not None and (args.config or args.selection):
        p.error("set max_source_views in the config or supply the selection directly")
    if args.sources is not None and not 2 <= args.sources <= 32:
        p.error("--sources must be between 2 and 32")
    files = [args.root/'sparse/0'/name for name in ('cameras.bin', 'images.bin', 'points3D.bin')]
    convert(args.root/'images', files, args.output, selection=args.selection, split=args.split,
            limit=args.limit, count=args.sources or 6, edge=args.edge, config=args.config,
            timestamps=args.timestamps, selector=args.selector,
            profile=args.profile)
