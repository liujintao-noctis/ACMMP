"""Select views from a rectified metric trajectory."""
import argparse
from pathlib import Path

import numpy as np

from scene import write_scene


def prepare(folder, output, count, sources):
    with np.load(folder / 'geometry.npz') as data:
        train = data['train']
        if not 2 <= sources < count <= len(train) or sources > 32:
            raise ValueError('check input and source counts')
        ids = train[np.linspace(0, len(train)-1, count).round().astype(int)]
        if set(ids).intersection(data['held']):
            raise ValueError('split overlap')
        poses, k, names = data['poses'][ids], data['K'], data['names'][ids]
    centers = np.linalg.inv(poses)[:, :3, 3]
    u, v = np.meshgrid((np.arange(16)+.5)*64-.5, (np.arange(12)+.5)*60-.5)
    ray = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=-1) @ np.linalg.inv(k).T
    samples = (ray[None, :, :]*np.array([.4, .8, 1.6, 3.2])[:, None, None]).reshape(-1, 3)
    views, neighbors = [], []
    for i, t in enumerate(poses):
        xyz = samples @ t[:3, :3] + centers[i]
        rays = xyz[None, :, :] - centers[:, None, :]
        p = rays @ poses[:, :3, :3].transpose(0, 2, 1) @ k.T
        uv = p[:, :, :2] / p[:, :, 2:]
        valid = (p[:, :, 2] > 0) & np.all((uv >= 0) & (uv <= [1023, 719]), axis=2)
        unit = rays / np.linalg.norm(rays, axis=2)[:, :, None]
        angles = np.degrees(np.arccos((unit*unit[i]).sum(axis=2).clip(-1, 1)))
        score = (valid & (angles >= 1) & (angles <= 30)).sum(axis=1)
        nb = np.argsort(-score, kind='stable')[:sources]
        if not score[nb[-1]]:
            raise ValueError(f'view {i} lacks neighbors')
        neighbors.append(nb)
        views.append((folder/'images'/names[i], k, t, .2, 4.))
    write_scene(output, views, neighbors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--count', type=int, default=48)
    p.add_argument('--sources', type=int, default=6)
    args = p.parse_args()
    prepare(args.folder, args.output, args.count, args.sources)


if __name__ == '__main__':
    main()
