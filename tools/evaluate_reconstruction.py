"""Evaluate ACMMP maps and PLY. Optional two-way sampled distances to a baseline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def dmb(path, channels):
    with path.open('rb') as f:
        tag, h, w, c = np.fromfile(f, '<i4', 4)
        if tag != 1 or c != channels:
            raise ValueError(path)
        return np.fromfile(f, '<f4').reshape(h, w, c)


def ply(root):
    path = root/'ACMMP_model.ply'
    n = None
    with path.open('rb') as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(path)
            if line.startswith(b'element vertex'):
                n = int(line.split()[-1])
            if line == b'end_header\n':
                break
        offset = f.tell()
    fmt = [('xyz', '<f4', 3), ('normal', '<f4', 3), ('rgb', 'u1', 3)]
    if n is None or n < 0 or path.stat().st_size != offset + n*27:
        raise ValueError(path)
    if not n:
        return np.empty(0, dtype=fmt)
    return np.memmap(path, dtype=fmt, mode='r', offset=offset, shape=(n,))


def nearest(a, b):
    if not len(a) or not len(b):
        return [None, None]
    from scipy.spatial import cKDTree
    # Deterministic 100k queries against the full target set.
    sample = np.linspace(0, len(a)-1, min(len(a), 100000), dtype=int)
    d, _ = cKDTree(b['xyz']).query(a['xyz'][sample], workers=4)
    return np.percentile(d, [50, 95]).tolist()


def read_views(root):
    with (root/'views.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len({int(r['view_id']) for r in rows}) != len(rows):
        raise ValueError(f'{root}: empty or duplicate view IDs')
    return rows


def check_correspondence(views, baseline):
    previous = {int(v['view_id']): v for v in baseline}
    if previous.keys() != {int(v['view_id']) for v in views}:
        raise ValueError('different view IDs in baseline')
    fields = ['width', 'height', 'fx', 'fy', 'cx', 'cy'] + [f'T_cw_{i}' for i in range(16)]
    for v in views:
        other = previous[int(v['view_id'])]
        if not np.allclose([float(v[k]) for k in fields], [float(other[k]) for k in fields],
                           rtol=1e-8, atol=1e-8):
            raise ValueError(f"baseline camera mismatch at view {v['view_id']}")


def summarize(x):
    if not len(x):
        return dict(median=None, p95=None, samples=0)
    return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), samples=len(x))


def evaluate(args):
    root, base = args.result, args.baseline
    output = args.output
    if output.resolve() in {p.resolve() for p in (root, base) if p}:
        raise ValueError('evaluation output would overwrite input views.csv')
    views = read_views(root)
    if base:
        check_correspondence(views, read_views(base))
    output.mkdir(parents=True, exist_ok=True)
    cloud = ply(root)
    report = {'result': str(root), 'points': len(cloud)}
    for part in ['xyz', 'normal']:
        if not np.all(np.isfinite(cloud[part])):
            raise ValueError('nonfinite '+part)
    lengths = np.linalg.norm(cloud['normal'][::32], axis=1)
    report['unit_normal_error'] = summarize(np.abs(lengths-1))
    if base:
        ref = ply(base)
        report['baseline'] = str(base)
        report['baseline_points'] = len(ref)
        report['test_to_ref'] = nearest(cloud, ref)
        report['ref_to_test'] = nearest(ref, cloud)
    rows, diffs, plane = [], [], []
    support, valid, total, baseline_valid = 0, 0, 0, 0
    for i, v in enumerate(views):
        file = Path('2333_%08d' % int(v['view_id']))/'depths_geom.dmb'
        depth = dmb(root/file, 1)[:, :, 0]
        if not np.isfinite(depth).all() or depth.shape != (int(v['height']), int(v['width'])):
            raise ValueError(file)
        normals = dmb(root/file.parent/'normals.dmb', 3)
        if not np.isfinite(normals).all() or normals.shape[:2] != depth.shape:
            raise ValueError('invalid normals')
        mask = depth > 0
        row = dict(view=v['view_id'], valid=int(mask.sum()), total=depth.size)
        valid += row['valid']
        total += depth.size
        if base:
            prior = dmb(base/file, 1)[:, :, 0]
            if prior.shape != depth.shape or not np.isfinite(prior).all():
                raise ValueError(f'invalid baseline depth: {base/file}')
            common = mask & (prior > 0)
            baseline_valid += int(((prior > 0) & np.isfinite(prior)).sum())
            diff = np.abs(depth[common]-prior[common])/prior[common]
            row.update(summarize(diff))
            diffs.append(diff)
        if args.board:
            # Determine board membership from the input ray, never from predicted depth.
            t = np.array([float(v[f'T_cw_{k}']) for k in range(16)]).reshape(4, 4)
            eye = -t[:3, :3].T @ t[:3, 3]
            y, x = np.indices(depth.shape)
            u = (x-float(v['cx']))/float(v['fx'])
            w = (y-float(v['cy']))/float(v['fy'])
            direction = np.stack([u, w, np.ones_like(u)], axis=2) @ t[:3, :3]
            with np.errstate(divide='ignore', invalid='ignore'):
                real = -eye[2]/direction[:, :, 2]
                xy = eye[:2]+real[:, :, None]*direction[:, :, :2]
            inside = (real > 0) & (np.abs(xy[:, :, 0]) < .95) & (np.abs(xy[:, :, 1]) < .7)
            z = eye[2] + depth*direction[:, :, 2]
            error = (np.abs(z[inside & mask])*1000).astype('f')
            plane.append(error)
            support += int(inside.sum())
            board = summarize(error)
            row.update(board_samples=len(error), board_count=int(inside.sum()),
                       board_median_mm=board['median'], board_p95_mm=board['p95'],
                       within10mm=float((error <= 10).sum()/inside.sum()) if inside.any() else None)
        if i in (0, len(views)//2, len(views)-1):
            import cv2
            lo, hi = np.percentile(depth[mask], [2, 98]) if mask.any() else (0., 1.)
            scaled = np.clip((depth-lo)*255/max(hi-lo, 1e-6), 0, 255).astype('uint8')
            rgb = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
            rgb[~mask] = 0
            if not cv2.imwrite(str(output/f'depth_{i:03d}.png'), rgb):
                raise IOError('cannot save depth preview')
        rows.append(row)
    report.update(views=len(rows), valid=valid, total=total, coverage=valid/total)
    if diffs:
        report['baseline_coverage'] = baseline_valid / total
        report['relative_depth_change'] = summarize(np.concatenate(diffs))
    if plane:
        z = np.concatenate(plane)
        report['board_distance_mm'] = summarize(z)
        report['board_coverage'] = len(z)/support if support else None
        report['board_within10mm_fraction'] = float((z <= 10).sum()/support) if support else None
        report['board_outliers_gt20mm'] = float(np.mean(z > 20)) if len(z) else None
        pt = cloud['xyz']
        xy = (np.abs(pt[:, 0]) < .95) & (np.abs(pt[:, 1]) < .7)
        report['fused_center_abs_z_mm'] = summarize(np.abs(pt[xy, 2])*1000)
        report['outside_center_points'] = int((~xy).sum())
    with (output/'views.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output/'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--board', action='store_true')
    evaluate(p.parse_args())
