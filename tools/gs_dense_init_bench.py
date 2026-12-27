#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
r"""Dense initialisation and geometry supervision for Gaussian splatting.

    python3 tools/gs_dense_init_bench.py --mode self-benchmark
    python3 tools/gs_dense_init_bench.py --mode train --data SCENE --profile indoor \
        --backend gsplat --primitive 2dgs --depth-mode median --output NEW_DIR

Only NumPy is required for the offline reference. torch_ref uses PyTorch autograd
when installed, or the same forward equations with a small NumPy reverse pass
on CPU. Set --ref-engine torch to require PyTorch. The CUDA adapter targets the
public gsplat 1.5.3 API (Apache-2.0), with no external training code or custom
extensions. The experiment trains view-independent RGB (SH degree zero).

The four arms are sparse corners, a noisy dense cloud, normal-aligned dense
seeds, and those same seeds with geometry losses. Holdouts use no fitted exposure.
Metrics pool all valid reference pixels, including silhouettes and misses. The
synthetic floater rate counts centres farther than 5 cm from every scene surface.
The companion opacity-weighted rate measures total learned opacity, not visibility.
The timer includes geometry preparation, optimisation and topology changes,
excluding cloud creation and holdout evaluation. JSON contains the selected
engine, schedules and hashes. With --output, train also writes model.npz holding
world means, wxyz quats, log scales, colour/opacity logits and train exposures.

SCENE has undistorted images/, sparse/0/{cameras,images}.{bin,txt}, points3D.ply
(at root or under sparse/0) and supervision/{depths,normals,conf}/relative/path.
Maps may be NAME.npy or STEM.npy, .dmb, .png or .exr. Camera +z depth in metres
(uint16 PNG in mm), camera-space float XYZ normals by default, confidence in
[0,1]. Zero/invalid depth or confidence means no supervision. Optional sky/
under supervision uses a nonzero mask. Use --normal-space world for world maps.
Image codecs use OpenCV 4.5.2+. --world-scale scales COLMAP translations and PLY xyz,
--depth-scale independently scales depth maps. Only train views need maps.
For honest real holdouts, fuse PLY and supervision from the training split only.
Real geometry metrics compare to supplied maps, which may be MVS proxies.

We use Hamilton wxyz, column basis vectors, world-to-camera [R|t],
pixel centres (i+.5,j+.5), metres and unit world normals facing the camera.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from .acmmp_io import colmap_image_records, read_dmb
else:
    from acmmp_io import colmap_image_records, read_dmb

ARMS = ("sparse", "noisy", "v3", "v3_geo")
NEAR = 0.01
EPS2D = 0.16
torch = None  # Loaded lazily. The offline self-test does not need torch or OpenCV.


@dataclass(frozen=True)
class Profile:
    voxel: float
    depth: float
    normal: float
    plane: float
    edge: float
    max_scale: float
    position_lr: float
    background: tuple


PROFILES = {
    "indoor": Profile(.018, .65, .22, .26, .035, .55, .0025, (.22, .22, .22)),
    "outdoor": Profile(.045, .32, .12, .04, .055, 1.20, .004, (.54, .73, .94)),
}


@dataclass
class View:
    name: str
    K: np.ndarray
    w2c: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    conf: np.ndarray
    sky: np.ndarray
    wall: np.ndarray | None = None


@dataclass
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray
    normal: np.ndarray
    scale: np.ndarray


@dataclass
class Render:
    rgb: object
    depth: object
    normal: object
    alpha: object


# Minimal reverse mode for the offline CPU path. Each edge implements the
# vector-Jacobian product of one array operation (including broadcast reduction).
# The PyTorch path never wraps tensors here, so it can use native CUDA autograd.
class _Var:
    __array_priority__ = 1000

    def __init__(self, value, *parents):
        self.value = np.asarray(value)
        self.parents = parents
        self.grad = None

    @property
    def shape(self):
        return self.value.shape

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node not in seen:
                seen.add(node)
                for parent, _ in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        seen.clear()
        self.grad = np.ones_like(self.value)
        for node in reversed(order):
            for parent, pullback in node.parents:
                g = pullback(node.grad)
                if g.ndim > len(parent.shape):
                    g = g.sum(axis=tuple(range(g.ndim - len(parent.shape))))
                dims = tuple(i for i, (a, b) in enumerate(zip(g.shape, parent.shape))
                             if b == 1 and a != 1)
                if dims:
                    g = g.sum(axis=dims, keepdims=True)
                parent.grad = g if parent.grad is None else parent.grad + g
            if node.parents:
                node.grad = None
        order.clear()

    def __getitem__(self, key):
        def back(g):
            out = np.zeros_like(self.value)
            if isinstance(key, np.ndarray) or (isinstance(key, tuple)
                                               and any(isinstance(i, np.ndarray) for i in key)):
                np.add.at(out, key, g)
            else:
                out[key] = g
            return out
        return _Var(self.value[key], (self, back))

    def __add__(self, other):
        edges = [(self, lambda g: g)]
        if isinstance(other, _Var):
            edges.append((other, lambda g: g))
        return _Var(self.value + raw(other), *edges)

    __radd__ = __add__

    def __neg__(self):
        return _Var(-self.value, (self, lambda g: -g))

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        edges = [(self, lambda g: g * raw(other))]
        if isinstance(other, _Var):
            edges.append((other, lambda g: g * self.value))
        return _Var(self.value * raw(other), *edges)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (1 / other)

    def __rtruediv__(self, other):
        inv = 1 / self.value
        return other * _Var(inv, (self, lambda g: -g * inv * inv))

    def __matmul__(self, other):
        edges = [(self, lambda g: g @ raw(other).swapaxes(-1, -2))]
        if isinstance(other, _Var):
            edges.append((other, lambda g: self.value.swapaxes(-1, -2) @ g))
        return _Var(self.value @ raw(other), *edges)

    def __rmatmul__(self, other):
        return _Var(other @ self.value, (self, lambda g: other.swapaxes(-1, -2) @ g))

    def reshape(self, *shape):
        return _Var(self.value.reshape(*shape), (self, lambda g: g.reshape(self.shape)))

    def swapaxes(self, a, b):
        return _Var(self.value.swapaxes(a, b), (self, lambda g: g.swapaxes(a, b)))

    def sum(self, axis=None):
        def back(g):
            if axis is not None:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, self.shape)
        return _Var(self.value.sum(axis), (self, back))


def is_torch(x):
    return torch is not None and isinstance(x, torch.Tensor)


def raw(x):
    if isinstance(x, _Var):
        return x.value
    return x.detach() if is_torch(x) else x


def host(x):
    x = raw(x)
    return x.cpu().numpy() if is_torch(x) else x


def like(array, x):
    if is_torch(x):
        return torch.as_tensor(array, device=x.device, dtype=x.dtype)
    return np.asarray(array, dtype=raw(x).dtype)


def stack(xs, axis=-1):
    if is_torch(xs[0]):
        return torch.stack(tuple(xs), dim=axis)
    out = np.stack([raw(x) for x in xs], axis=axis)
    edges = [(x, lambda g, i=i: np.take(g, i, axis=axis))
             for i, x in enumerate(xs) if isinstance(x, _Var)]
    return _Var(out, *edges) if edges else out


def exp(x):
    if is_torch(x):
        return x.exp()
    y = np.exp(raw(x))
    return _Var(y, (x, lambda g: g * y)) if isinstance(x, _Var) else y


def sqrt(x):
    if is_torch(x):
        return x.sqrt()
    y = np.sqrt(raw(x))
    return _Var(y, (x, lambda g: .5 * g / y)) if isinstance(x, _Var) else y


def sigmoid(x):
    return 1 / (1 + exp(-x))


def logit(x):
    x = np.clip(x, .005, .995)
    return np.log(x / (1 - x))


def unit(x):
    return x / sqrt((x * x).sum(-1)[..., None] + 1e-12)


def transpose(x):
    return x.swapaxes(-1, -2)


def quaternion_matrix(q):
    """Rotation taking local axes to world axes. Works on (...,4) wxyz."""
    q = unit(q)
    w, x, y, z = (q[..., i] for i in range(4))
    return stack([stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)]),
                  stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)]),
                  stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)])], -2)


def covariance(q, scales):
    axes = quaternion_matrix(q) * scales[..., None, :]
    return axes @ transpose(axes)


def align_z(normals):
    """Shortest arc from +z. Handle the antipode without a zero quaternion."""
    n = unit(normals.astype(np.float64))
    q = np.column_stack((1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))))
    q[n[:, 2] < -1 + 1e-10] = (0, 1, 0, 0)
    return unit(q)


def pixel_rays(K, h, w):
    v, u = np.mgrid[:h, :w]
    return np.stack(((u+.5-K[0, 2])/K[0, 0], (v+.5-K[1, 2])/K[1, 1],
                     np.ones_like(u)), -1).astype(K.dtype)


def transmittance(alpha):
    """T_i = product_{k<i} (1-alpha_k), front to back along the last axis."""
    if is_torch(alpha):
        return torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]),
                                        1 - alpha[..., :-1]], -1), -1)
    a = raw(alpha)
    t = np.ones_like(a)
    np.cumprod(1 - a[..., :-1], axis=-1, out=t[..., 1:])
    if not isinstance(alpha, _Var):
        return t

    def back(g):
        # An alpha changes every *subsequent* transmittance.
        tail = np.cumsum((t * g)[..., :0:-1], axis=-1)
        out = np.zeros_like(a)
        out[..., :-1] = -tail[..., ::-1] / (1 - a[..., :-1])
        return out
    return _Var(t, (alpha, back))


def facing_normals(rot, scales, means, view, primitive):
    if primitive == "2dgs":
        normals = rot[..., 2]
    else:
        # Shortest covariance axis. The direction is ambiguous on isotropic seeds.
        s = raw(scales)
        j = s.argmin(-1)
        mask = like([0, 1, 2], means) == j[:, None]
        normals = (rot * mask[:, None, :]).sum(-1)
    camera = -view.w2c[:3, :3].T @ view.w2c[:3, 3]
    side = (raw(normals) * (like(camera, means) - raw(means))).sum(-1)
    return normals * (1. - 2. * like(side[:, None] < 0, means))


def project_gaussians(centres, cov_cam, K):
    """First-order perspective covariance J C J^T plus a pixel low pass."""
    x, y, z = (centres[:, i] for i in range(3))
    a, b = K[0, 0]/z, K[1, 1]/z
    u, v = a*x + K[0, 2], b*y + K[1, 2]
    J = stack([stack([a, 0*x, -a*x/z]), stack([0*y, b, -b*y/z])], 1)
    cov = J @ cov_cam @ transpose(J) + like(np.eye(2)*EPS2D, centres)
    return u, v, cov


def _tile_indices(u, v, radius, h, w, size):
    """Compact a conservative screen-space bound, preserving depth order."""
    x, y = np.meshgrid(np.arange(0, w, size), np.arange(0, h, size))
    x, y = x.reshape(-1, 1), y.reshape(-1, 1)
    cx, cy = like(x + size/2, u), like(y + size/2, u)
    hits = ((abs(cx - raw(u)) <= radius[:, 0] + size/2) &
            (abs(cy - raw(v)) <= radius[:, 1] + size/2))
    counts = hits.sum(-1)
    width = max(1, int(counts.max()))
    shape = (len(x), width)
    if is_torch(hits):
        rows, ids = torch.where(hits)
        offsets = torch.arange(len(ids), device=u.device) - (counts.cumsum(0) - counts)[rows]
        indices = torch.zeros(shape, device=u.device, dtype=torch.long)
        mask = torch.arange(width, device=u.device)[None] < counts[:, None]
    else:
        rows, ids = np.where(hits)
        offsets = np.arange(len(ids)) - (counts.cumsum() - counts)[rows]
        indices = np.zeros(shape, dtype=np.int64)
        mask = np.arange(width)[None] < counts[:, None]
    indices[rows, offsets] = ids
    j, i = np.mgrid[:size, :size]
    return indices, mask[:, None, :], x + i.ravel() + .5, y + j.ravel() + .5


def _permute(x, order, inverse):
    if is_torch(x):
        return x.gather(-1, order)
    value = np.take_along_axis(raw(x), order, axis=-1)
    if isinstance(x, _Var):
        return _Var(value, (x, lambda g: np.take_along_axis(g, inverse, axis=-1)))
    return value


def _blend(alpha, depth, colors, normals, background, depth_mode):
    order = None
    if depth.shape[1] > 1:
        # Two tilted discs may change order within one tile. Composite in
        # ray-hit order, then restore the shared order of the feature matrix.
        z = raw(depth)
        if is_torch(z):
            order = torch.argsort(z, stable=True)
            sequence = torch.arange(z.shape[-1], device=z.device).expand_as(order)
            inverse = torch.empty_like(order).scatter_(-1, order, sequence)
        else:
            order = np.argsort(z, kind="stable")
            inverse = np.empty_like(order)
            np.put_along_axis(inverse, order, np.arange(z.shape[-1]), axis=-1)
        alpha = _permute(alpha, order, inverse)
        depth = _permute(depth, order, inverse)
    weights = alpha * transmittance(alpha)
    mass = weights.sum(-1)
    if depth_mode == "median":
        # The discrete choice has no derivative. The selected z is differentiable.
        select = (raw(weights).cumsum(-1) < .5*raw(mass)[..., None]).sum(-1)
        axis = like(np.arange(weights.shape[-1]), weights)
        z = (depth * (axis == select[..., None])).sum(-1) * (raw(mass) > 0)
    else:
        z = (weights * depth).sum(-1) / (mass + 1e-10)
    if order is not None:
        weights = _permute(weights, inverse, order)
    rgb = weights @ colors + (1 - mass[..., None])*background
    normal = unit(weights @ normals)
    return Render(rgb, z, normal, mass)


def render_ref(means, quats, scales, opacity, colors, view, background,
               primitive="3dgs", depth_mode="expected"):
    """Tiled differentiable splats. Only visibility, bounds and sorting are discrete."""
    h, w = view.depth.shape
    K, W = like(view.K, means), like(view.w2c, means)
    cam = means @ W[:3, :3].T + W[:3, 3]
    z = raw(cam)[:, 2]
    order = torch.argsort(z, stable=True) if is_torch(z) else np.argsort(z, kind="stable")
    order = order[z[order] > NEAR]
    bg = like(background, means)
    if len(order) == 0:
        zero = like(np.zeros((h, w)), means) + 0*means.sum()
        return Render(zero[..., None] + bg, zero, zero[..., None] * bg, zero)
    cam, scales = cam[order], scales[order]
    rot = quaternion_matrix(quats[order])
    normal = facing_normals(rot, scales, means[order], view, primitive)
    basis = W[:3, :3] @ rot
    z = cam[:, 2]
    if primitive == "3dgs":
        axes = basis * scales[:, None, :]
        u, v, cov = project_gaussians(cam, axes @ transpose(axes), K)
        a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
        det = a*c - b*b
        radius = 4.5 * sqrt(stack([raw(a), raw(c)]))
    else:
        u, v = K[0, 0]*cam[:, 0]/z + K[0, 2], K[1, 1]*cam[:, 1]/z + K[1, 2]
        # A sphere containing the 4.5-sigma disc bounds even a grazing plane.
        s = raw(scales)
        r = 4.5 * (torch.maximum if is_torch(s) else np.maximum)(s[:, 0], s[:, 1])
        margin = raw(z) - r
        margin = margin.clip(min=NEAR)
        radius = stack([(abs(raw(u)-K[0, 2])+K[0, 0]) * r/margin,
                        (abs(raw(v)-K[1, 2])+K[1, 1]) * r/margin])
    tile = 4
    idx, keep, px, py = _tile_indices(u, v, radius, h, w, tile)
    px, py = like(px, means), like(py, means)
    if primitive == "3dgs":
        dx = px[..., None] - u[idx][:, None, :]
        dy = py[..., None] - v[idx][:, None, :]
        conic = stack([c/det, -2*b/det, a/det])[idx]
        r2 = ((dx * conic[:, None, :, 0] + dy * conic[:, None, :, 1])*dx
              + dy * dy * conic[:, None, :, 2])
        depth = z[idx][:, None, :]
    else:
        # Exact ray/plane intersection, then evaluate the two tangent coordinates.
        rays = stack([(px-K[0, 2])/K[0, 0], (py-K[1, 2])/K[1, 1], 0*px + 1])
        offsets = (basis * cam[:, :, None]).sum(1)[idx]
        denom = rays @ transpose(basis[:, :, 2][idx])
        parallel = abs(raw(denom)) < 1e-5
        depth = offsets[:, None, :, 2] / (denom + like(parallel, denom))
        keep = keep & (~parallel) & (raw(depth) > NEAR)
        uv = []
        for k in (0, 1):
            dot = rays @ transpose(basis[:, :, k][idx])
            uv.append((depth*dot - offsets[:, None, :, k]) / scales[idx][:, None, :, k])
        r2 = uv[0]*uv[0] + uv[1]*uv[1]
    alpha = exp(-.5*r2) * opacity[order][idx][:, None, :] * keep
    result = _blend(alpha, depth, colors[order][idx], normal[idx], bg, depth_mode)

    def untile(array):
        tail = array.shape[2:]
        nh, nw = math.ceil(h/tile), math.ceil(w/tile)
        grid = array.reshape(nh, nw, tile, tile, *tail).swapaxes(1, 2)
        return grid.reshape(nh*tile, nw*tile, *tail)[:h, :w]
    return Render(*(untile(x) for x in (result.rgb, result.depth, result.normal, result.alpha)))


def _median_3dgs(gsplat, meta, alpha):
    """Select the half-foreground-mass contributor from gsplat 3D intersections.

    The native expected-depth path needs no extra pass. Restrict the median
    pass to horizontal bands of whole tiles to bound peak intersection memory.
    Differentiate the selected camera z, not the discrete quantile index.
    """
    h, w = alpha.shape
    with torch.no_grad():
        tile = meta["tile_size"]
        offsets, flat = meta["isect_offsets"], meta["flatten_ids"]
        rows = max(1, 32768 // (tile*w))
        starts = offsets[0, ::rows, 0].tolist() + [len(flat)]
        selected = torch.zeros((h, w), dtype=torch.long, device=alpha.device)
        for i, (lo, hi) in enumerate(zip(starts, starts[1:])):
            if hi == lo:
                continue
            y0 = i*rows*tile
            band = alpha[y0:y0+rows*tile]
            centres = meta["means2d"] - alpha.new_tensor([0., y0])
            ids, pixels, _ = gsplat.rasterize_to_indices_in_range(
                0, 2**30, torch.ones_like(band)[None], centres, meta["conics"],
                meta["opacities"], w, len(band), tile, offsets[:, i*rows:(i+1)*rows] - lo,
                flat[lo:hi])
            if not len(ids):
                continue
            # Stable grouping keeps each pixel's front-to-back intersections.
            order = pixels.argsort(stable=True)
            ids, pixels = ids[order].long(), pixels[order].long()
            d = torch.stack((pixels % w, pixels // w), -1) + .5 - centres[0, ids]
            a, b, c = meta["conics"][0, ids].unbind(-1)
            x, y = d.unbind(-1)
            sigma = .5*(a*x*x + c*y*y) + b*x*y
            opacity = (meta["opacities"][0, ids]*torch.exp(-sigma)).clamp(max=.999)
            # In log space the per-ray transmittance is a segmented sum.
            cumulative = torch.log1p(-opacity).cumsum(0, dtype=torch.float64)
            first = torch.ones_like(pixels, dtype=torch.bool)
            first[1:] = pixels[1:] != pixels[:-1]
            base = torch.zeros(band.numel(), dtype=cumulative.dtype, device=alpha.device)
            base[pixels[1:][first[1:]]] = cumulative[:-1][first[1:]]
            reached = cumulative - base[pixels] <= torch.log1p(-.5*band.flatten()[pixels])
            hit = reached & (first | ~torch.roll(reached, 1))
            selected[y0:y0+len(band)].view(-1)[pixels[hit]] = ids[hit] + 1
    return torch.cat([alpha.new_zeros(1), meta["depths"][0]])[selected]


def render_gsplat(means, quats, scales, opacity, colors, view, background,
                  primitive="3dgs", depth_mode="expected"):
    import gsplat
    h, w = view.depth.shape
    args = dict(means=means, quats=unit(quats), scales=scales, opacities=opacity,
                viewmats=like(view.w2c, means)[None], Ks=like(view.K, means)[None],
                width=w, height=h, near_plane=NEAR, eps2d=EPS2D, packed=False,
                render_mode="RGB+ED")
    if primitive == "2dgs":
        # v1.5.3 returns world normals. depth_mode controls the normal-from-depth
        # helper, not the last channel of RGB+ED. Use the explicit median output.
        # Unpacked RGB+ED concatenates [C, N, 1] depths. Supply the single
        # camera dimension explicitly (gsplat 1.5.3 does not broadcast RGB).
        out, alpha, normal, _, _, median, _ = gsplat.rasterization_2dgs(
            colors=colors[None], depth_mode=depth_mode, **args)
        z = median[0, ..., 0] if depth_mode == "median" else out[0, ..., -1]
        normal = normal[0]
    else:
        normals = facing_normals(quaternion_matrix(quats), scales, means, view, primitive)
        out, alpha, meta = gsplat.rasterization(colors=torch.cat([colors, normals], -1), **args)
        normal = out[0, ..., 3:6]
        z = (_median_3dgs(gsplat, meta, alpha[0, ..., 0]) if depth_mode == "median"
             else out[0, ..., -1])
    alpha = alpha[0, ..., 0]
    rgb = out[0, ..., :3] + (1-alpha[..., None])*like(background, means)
    return Render(rgb, z, unit(normal), alpha)


# Independent analytic ray tracer for the two scenes. No trained splats are
# involved in generating targets. World +y is down, as in the central camera.
def _boxes(profile):
    if profile == "indoor":
        return [
            ((-.97, -.69, 2.78), (-.84, .72, 2.90), (.86, .18, .09)),
            ((.84, -.69, 2.78), (.97, .72, 2.90), (.09, .38, .83)),
            ((-.97, -.78, 2.71), (.97, -.64, 2.83), (.12, .65, .35)),
            ((-.97, .64, 2.71), (.97, .78, 2.83), (.94, .57, .07)),
            ((-.41, -.27, 2.60), (-.29, .76, 2.72), (.55, .18, .74)),
            ((-.41, -.34, 2.60), (.43, -.22, 2.72), (.55, .18, .74)),
        ]
    return [
        ((-2.08, -1.23, 5.), (1.95, 1.55, 6.55), (.77, .55, .34)),
        ((-2.19, -1.36, 4.86), (2.06, -1.21, 6.68), (.39, .20, .15)),
        ((-.32, .10, 4.89), (.33, 1.20, 5.02), (.22, .12, .08)),
        ((1.38, -1.78, 5.36), (1.67, -1.35, 5.65), (.63, .36, .21)),
    ]


def _plane(profile):
    # n . p = offset. The ground ends at z=10, beyond it is distant sky.
    if profile == "indoor":
        return np.array([.065, -.032, -1.]), -3.25
    return np.array([.055, -1., -.055]), -1.28


def surface_distance(xyz, profile):
    """Distance to the nearest analytic surface in metres, including occluded faces."""
    n, offset = _plane(profile)
    signed = (xyz @ n - offset) / np.linalg.norm(n)
    distance = abs(signed)
    if profile == "outdoor":
        # Clamp the orthogonal projection to the ground's far edge.
        pz = xyz[:, 2] - signed*unit(n)[2]
        excess = np.maximum(pz-10., 0.) / np.linalg.norm(unit(n)[:2])
        distance = np.hypot(distance, excess)
    for lo, hi, _ in _boxes(profile):
        delta = np.maximum(np.array(lo) - xyz, xyz - np.array(hi))
        d = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(1), 0)
        distance = np.minimum(distance, abs(d))
    return distance


def _trace(profile, origin, rays):
    h, w = rays.shape[:2]
    n, offset = _plane(profile)
    with np.errstate(divide="ignore", invalid="ignore"):
        plane_z = (offset - origin @ n) / (rays @ n)
    good = np.isfinite(plane_z) & (plane_z > NEAR)
    if profile == "outdoor":
        good &= origin[2] + plane_z * rays[..., 2] <= 10
    z = np.where(good, plane_z, 0.)
    normal = np.where(good[..., None], unit(n), 0.)
    p = origin + z[..., None]*rays
    x, y, t = p.transpose(2, 0, 1)
    rgb = np.zeros((h, w, 3)) + PROFILES[profile].background
    if profile == "indoor":
        rgb[:] = (.87, .86, .83) + (.009*np.sin(2*x) + .006*y)[..., None]
    else:
        rgb += (.045*rays[..., 1])[..., None]
        ground = .035*np.sin(7*x + t) + .025*np.cos(8*t)
        ground -= .085*((np.mod(x + .1*t, 1) < .075) | (np.mod(t, 1) < .08))
        rgb[good] = (.46, .47, .40) + ground[good, None]
    wall = good & (profile == "indoor")
    for j, (lo, hi, color) in enumerate(_boxes(profile)):
        # Slab intersection. Along the unnormalised ray, t is camera z.
        safe = np.where(abs(rays) < 1e-12, 1e-12, rays)
        a, b = (np.array(lo)-origin)/safe, (np.array(hi)-origin)/safe
        entry, leave = np.minimum(a, b), np.maximum(a, b)
        hit_z = entry.max(-1)
        mask = (hit_z > NEAR) & (hit_z < leave.min(-1)) & ((z == 0) | (hit_z < z))
        axis = entry.argmax(-1)[mask]
        normals = -np.eye(3)[axis]*np.sign(safe[mask])
        hit_rgb = np.broadcast_to(color, normals.shape).copy()
        if profile == "outdoor" and j == 0:
            pos = origin + hit_z[mask, None]*rays[mask]
            x, y = pos[:, 0], pos[:, 1]
            brick = (np.mod(x + .23*(np.floor(y/.18) % 2), .46) < .025)
            hit_rgb += np.where(brick | (np.mod(y, .18) < .018), .095, -.025)[:, None]
            u, v = abs(np.mod(x+.41, .82)-.41), abs(np.mod(y+.12, 1.03)-.515)
            windows = (u < .245) & (v < .31)
            hit_rgb[windows] = (.12, .28, .41)
            hit_rgb[windows & ((u < .03) | (v < .025))] = (.80, .84, .80)
        hit_rgb *= (1 - .27*abs(normals[:, 0]) - .16*abs(normals[:, 1]))[:, None]
        z[mask], normal[mask], rgb[mask], wall[mask] = hit_z[mask], normals, hit_rgb, False
    return rgb.clip(0, 1), z, normal, wall


def synthetic_views(profile, width=48, seed=42):
    """Six training cameras, two interpolated holdouts. Corrupt training maps only."""
    h = 3*width//4
    focal = width * (.94 if profile == "indoor" else .87)
    K = np.array([[focal, 0, width/2], [0, focal, h/2], [0, 0, 1.]], np.float64)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for i, t in enumerate(np.linspace(-1., 1., 8)):
        centre = np.array([(.49 if profile == "indoor" else 1.0)*t,
                           .105*np.cos(i*1.9), .08*np.sin(i)])
        aim = np.array([.065*t, 0, 3.25 if profile == "indoor" else 5.])
        forward = unit(aim - centre)
        right = unit(np.cross([0., 1., 0.], forward))
        R = np.stack([right, np.cross(forward, right), forward])
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = R, -R @ centre
        rays = pixel_rays(K, h, width) @ R
        rgb, depth, normal, wall = _trace(profile, centre, rays)
        sky = depth == 0
        conf = (~sky).astype(float)
        held = i in (1, 6)
        if not held:
            # Confidence is deliberately imperfect and the maps are not GT.
            conf *= rng.uniform(.65, 1., sky.shape)
            conf[rng.random(sky.shape) < .07] *= .08
            sigma = (.0025 + .00085*depth) / np.maximum(conf, .04)
            depth += rng.normal(size=sky.shape)*sigma*(~sky)
            normal = unit(normal + rng.normal(size=normal.shape)*(.013/conf.clip(.08))[..., None])
            normal[sky] = 0
            rgb = np.clip(rgb*(1+.018*np.sin(i)) + .003*np.cos(i), 0., 1.)
        view = View(f"{profile}_{i}", *(a.astype(np.float32) for a in
                    (K, w2c, rgb, depth, normal, conf)), sky, wall if profile == "indoor" else None)
        (test if held else train).append(view)
    return train, test


def _groups(keys):
    _, first, inverse, counts = np.unique(keys, axis=0, return_inverse=True,
                                           return_index=True, return_counts=True)
    return first, inverse.reshape(-1), counts


def adaptive_cloud(xyz, rgb, normals, voxel, limit, seed):
    """Split cells with high normal dispersion, then average aligned samples.

    A normal component is canonically oriented before aggregation, so opposite
    SfM viewing directions on the same plane do not cancel.
    """
    if len(xyz) == 0:
        raise ValueError("empty seed cloud")
    xyz, rgb, normals = (np.asarray(a, dtype=np.float64) for a in (xyz, rgb, normals))
    # Detail cells below use double the coordinate. Never let a float-to-int
    # overflow collapse unrelated points into the same voxel.
    if not np.isfinite(voxel) or voxel <= 0 or not np.isfinite(xyz).all():
        raise ValueError("invalid voxel size or point coordinates")
    if np.max(np.abs(xyz)) >= (2**62) * voxel:
        raise ValueError("cloud extent too large for voxel size")
    cells = np.floor(xyz / voxel).astype(np.int64)
    first, inv, counts = _groups(cells)

    def reduce(a, index, size):
        return np.stack([np.bincount(index, weights=c, minlength=len(size))/size
                         for c in a.T], -1)

    # For zero/missing normals (e.g. vanilla COLMAP PLY), fit local planes.
    missing = np.linalg.norm(normals, axis=1) < 1e-5
    if missing.any():
        centre = reduce(xyz, inv, counts)
        d = xyz - centre[inv]
        cov = reduce((d[:, :, None]*d[:, None, :]).reshape(-1, 9), inv, counts)
        vals, axes = np.linalg.eigh(cov.reshape(-1, 3, 3))
        fitted = axes[:, :, 0]
        weak = (vals[:, 1] <= 1e-10) & (np.bincount(inv, weights=missing) > 0)
        if weak.any():
            fitted[weak] = _neighbour_normals(centre, weak)
        normals = np.where(missing[:, None], fitted[inv], normals)
    normals = unit(normals)
    sign = (normals * normals[first][inv]).sum(1) < 0
    normals = normals * np.where(sign[:, None], -1., 1.)
    coherence = np.linalg.norm(reduce(normals, inv, counts), axis=1)
    detail = coherence[inv] < .96
    keys = np.floor(xyz / voxel * (1 + detail[:, None])).astype(np.int64)
    first, inv, counts = _groups(np.column_stack((keys, detail)))
    scale = voxel * np.where(detail[first], .52, 1.)
    out = [reduce(a, inv, counts) for a in (xyz, rgb, normals)]
    out[2] = unit(out[2])
    if len(first) > limit:
        ids = np.random.default_rng(seed).choice(len(first), limit, replace=False)
        scale = scale[ids]*np.sqrt(len(first)/limit)
        out = [a[ids] for a in out]
    return Cloud(*out, scale)


def _neighbour_normals(centres, weak):
    """Approximate local PCA for sparse cells in an XYZ-only normal field.

    Use a bounded window of a Morton ordering, then select the nearest centres
    within that window. This also works when no immediate voxel is occupied.
    """
    count = len(centres)
    if count < 3:
        raise ValueError("supply PLY normals or at least three distinct occupied cells")
    xyz = centres - centres.min(0)
    grid = (xyz * ((2**20-1)/xyz.max())).astype(np.int64)
    code = np.zeros(count, np.int64)
    for bit in range(20):
        for k in range(3):
            code |= ((grid[:, k] >> bit) & 1) << (3*bit+k)
    order = np.argsort(code, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(count)
    queries = np.flatnonzero(weak)
    result = np.empty((len(queries), 3))
    window, neighbours = min(count, 48), min(count, 10)
    for start in range(0, len(queries), 4096):
        ids = queries[start:start+4096]
        lo = np.clip(rank[ids]-window//2, 0, count-window)
        candidates = order[lo[:, None]+np.arange(window)]
        delta = centres[candidates] - centres[ids, None]
        distances = np.einsum("ijk,ijk->ij", delta, delta)
        chosen = np.argpartition(distances, neighbours-1, axis=1)[:, :neighbours]
        points = delta[np.arange(len(ids))[:, None], chosen]
        points -= points.mean(1, keepdims=True)
        result[start:start+len(ids)] = np.linalg.eigh(transpose(points) @ points)[1][:, :, 0]
    return result


def synthetic_clouds(train, profile, seed, limit=5000):
    """Backproject *only training* maps. Match clean/noisy seed counts exactly."""
    rng = np.random.default_rng(seed + 13)
    all_samples, corners = [], []
    for view in train:
        rays = pixel_rays(view.K, *view.depth.shape)
        R = view.w2c[:3, :3]
        p = (view.depth[..., None]*rays - view.w2c[:3, 3]) @ R
        valid = (view.conf > .4) & (view.depth > 0)
        samples = np.concatenate((p, view.rgb, view.normal), -1)
        all_samples.append(samples[valid])
        # Prefer observed 2D corners, not object labels or test geometry.
        gy, gx = np.gradient(view.rgb, axis=(0, 1))
        score = np.linalg.norm(gx, axis=-1)*np.linalg.norm(gy, axis=-1)
        ids = np.flatnonzero(valid & (score > .009))
        ids = ids[np.argsort(-score.ravel()[ids])[:45]]
        corners.append(samples.reshape(-1, 9)[ids])
    pixel = (3.25 if profile == "indoor" else 5.) / train[0].K[0, 0]
    voxel = 2.15 * pixel
    samples = np.vstack(all_samples)
    clean = adaptive_cloud(*np.split(samples, 3, axis=1), voxel, limit, seed)
    # Inject point errors after fusion, independent of noisy train supervision.
    clean.xyz[:] += rng.normal(size=clean.xyz.shape) * (.006 + .030*clean.scale[:, None])
    clean.normal[:] = unit(clean.normal + rng.normal(size=clean.normal.shape)*.037)
    clean.scale[:] *= .82
    count = len(clean.xyz)
    noisy_xyz = clean.xyz + rng.normal(size=(count, 3))*(.13*voxel)
    outliers = rng.choice(count, round(.18*count), replace=False)
    noisy_xyz[outliers, 2] += rng.choice([-1., 1.], len(outliers))*rng.uniform(.25, .85, len(outliers))
    noisy = Cloud(noisy_xyz, clean.rgb.copy(), np.zeros_like(noisy_xyz), np.full(count, 1.28*voxel))
    selected = np.vstack(corners)
    if not len(selected):
        raise ValueError("no image corners; increase --width")
    selected = selected[_groups(np.floor(selected[:, :3]/voxel))[0]]
    selected = selected[rng.permutation(len(selected))[:min(limit, 70)]]
    sparse = Cloud(selected[:, :3], selected[:, 3:6], np.zeros_like(selected[:, :3]),
                   np.full(len(selected), .93*voxel))
    return {"sparse": sparse, "noisy": noisy, "v3": clean, "v3_geo": clean}


def geometry_weights(view, profile, rays=None):
    """Mask silhouettes on both sides, but retain continuous sloping surfaces."""
    d, c = view.depth, view.conf
    valid = np.isfinite(d) & (d > NEAR) & np.isfinite(c) & (c > 0) & ~view.sky
    clean = np.where(valid, d, 0.)
    good_n = np.isfinite(view.normal).all(-1) & (np.linalg.norm(view.normal, axis=-1) > .5)
    normals = np.where(good_n[..., None], view.normal, 0.)
    if rays is None:
        rays = pixel_rays(view.K, *d.shape) @ view.w2c[:3, :3]
    xyz = rays*clean[..., None]
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        threshold = profile.edge*np.minimum(clean[a], clean[b])
        jump = abs(clean[a]-clean[b]) > threshold
        # A grazing ground plane can have a large dz per pixel but almost
        # zero displacement normal to the plane, on *both* sides of the pair.
        check = jump & valid[a] & valid[b] & good_n[a] & good_n[b]
        delta = xyz[a][check] - xyz[b][check]
        na, nb = normals[a][check], normals[b][check]
        residual = np.maximum(abs((delta*na).sum(-1)), abs((delta*nb).sum(-1)))
        flat = ((na*nb).sum(-1) > .95) & (residual < .25*threshold[check])
        jump[check] = ~flat
        edge[a] |= jump
        edge[b] |= jump
    depth_w = np.where(valid & ~edge, c.clip(0, 1), 0.)
    return depth_w, np.where(good_n, depth_w, 0.)


def anneal(step, steps):
    """Cosine decay to a small residual weight, no late discontinuity."""
    ratio = step / max(steps-1, 1)
    return .06 + .94*.5*(1 + math.cos(math.pi*ratio))


def robust(x, delta=.005):
    return sqrt(x*x + delta*delta) - delta


@dataclass
class Geometry:
    depth: object
    normals: object
    rays: object
    depth_weight: tuple
    normal_weight: tuple
    pair_weights: list
    support: tuple


def prepare_geometry(view, profile, tensor):
    """Static quantities can stay on the training device for cached views."""
    rays = pixel_rays(view.K, *view.depth.shape) @ view.w2c[:3, :3]
    dw, nw = geometry_weights(view, profile, rays)
    target = np.where(dw > 0, view.depth, 0.)
    normals = unit(np.where(nw[..., None] > 0, view.normal, 0.))

    def weight(w):
        return like(w, tensor), max(w.sum().item(), 1e-8)

    pairs = []
    for axis in (0, 1):
        w = nw.swapaxes(axis, 0)
        pairs.append(weight(np.minimum(w[1:], w[:-1])))
    return Geometry(like(target, tensor), like(normals, tensor), like(rays, tensor),
                    weight(dw), weight(nw), pairs, (np.count_nonzero(dw), np.count_nonzero(nw)))


def geometry_loss(pred, target, profile, step, steps):
    def weighted(err, pair):
        weights, total = pair
        return (err*weights).sum()/total

    depth = weighted(robust(pred.depth - target.depth), target.depth_weight)
    cosine = (pred.normal*target.normals).sum(-1)
    normal = weighted(1 - cosine, target.normal_weight)
    # Local point-to-plane differences on confident interiors. Do not smooth
    # across silhouettes or connect opposite image borders.
    points = pred.depth[..., None]*target.rays
    plane = 0.
    for axis, pair in enumerate(target.pair_weights):
        p = points.swapaxes(axis, 0)
        n = target.normals.swapaxes(axis, 0)[:-1]
        error = ((p[1:]-p[:-1]) * n).sum(-1)
        plane = plane + weighted(robust(error), pair)
    return anneal(step, steps)*(profile.depth*depth + profile.normal*normal + .5*profile.plane*plane)


@dataclass
class Options:
    backend: str = "torch_ref"
    engine: str = "numpy"
    device: str = "cpu"
    primitive: str = "3dgs"
    depth_mode: str = "expected"
    steps: int = 120
    seed: int = 42
    max_points: int = 300000
    log_every: int = 0


def initialise(cloud, arm, n_views, profile, options):
    thin = arm in ("v3", "v3_geo")
    n = len(cloud.xyz)
    q = np.tile([1., 0., 0., 0.], (n, 1))
    if thin:
        q = align_z(cloud.normal)
    scale = np.minimum(cloud.scale[:, None], profile.max_scale) * np.ones((n, 3))
    if thin:
        scale[:, 2] *= .105
    arrays = dict(means=cloud.xyz, quats=q, log_scales=np.log(scale),
                  logits=logit(cloud.rgb), opacity=np.full(n, logit(.64)),
                  exposure=np.zeros((n_views, 2)))
    params = {name: np.ascontiguousarray(a, dtype=np.float32).copy() for name, a in arrays.items()}
    if options.engine == "torch":
        params = {k: torch.as_tensor(v, device=options.device) for k, v in params.items()}
    return params


def render(params, view, profile, options):
    fn = render_ref if options.backend == "torch_ref" else render_gsplat
    return fn(params["means"], params["quats"], exp(params["log_scales"]),
              sigmoid(params["opacity"]), sigmoid(params["logits"]), view,
              profile.background, options.primitive, options.depth_mode)


def objective(params, pred, rgb_target, index, profile, step, steps, geometry):
    # Only fitted on the training cameras. View zero fixes the photometric gauge.
    gain, bias = params["exposure"][index, 0], params["exposure"][index, 1]
    rgb = exp(gain) * pred.rgb + bias
    photo = robust(rgb - rgb_target, .002).sum()/math.prod(rgb.shape)
    loss = photo + .04*(gain*gain + bias*bias)
    if geometry is not None:
        loss = loss + geometry_loss(pred, geometry, profile, step, steps)
    return loss


def _bound(x, low, high):
    if is_torch(x):
        return torch.clamp(x, min=low, max=high)
    return np.clip(x, low, high)


class Adam:
    """Same Adam update and topology policy for all engines.

    Keep the moments of unaffected points, reset only the two split children.
    Small log-scale trust regions and bounded exposure prevent runaway solutions.
    """
    def __init__(self, params, profile):
        self.params = params
        self.profile = profile
        self.first = {name: x*0 for name, x in params.items()}
        self.second = {name: x*0 for name, x in params.items()}
        self.anchor = params["log_scales"] + 0.
        self.score = params["opacity"]*0
        radius = float(np.median(np.exp(host(self.anchor)[:, 0])))
        self.lr = dict(means=min(profile.position_lr, .035*radius), quats=.009,
                       log_scales=.019, logits=.046, opacity=.045, exposure=.003)

    def update(self, grad, step, steps):
        g = grad["means"]
        self.score = self.score + (g*g).sum(-1)
        t = step+1
        decay = .12 + .88*.5*(1 + math.cos(math.pi*step / max(1, steps-1)))
        for name, value in self.params.items():
            g = grad[name]
            m = self.first[name] = .9*self.first[name] + .1*g
            v = self.second[name] = .999*self.second[name] + .001*g*g
            direction = (m/(1-.9**t))/(sqrt(v/(1-.999**t)) + 1e-8)
            self.params[name] = value - self.lr[name]*decay*direction
        p = self.params
        p["quats"] = unit(p["quats"])
        logs = self.anchor + _bound(p["log_scales"] - self.anchor, -1.1, .95)
        p["log_scales"] = _bound(logs, math.log(1e-5), math.log(self.profile.max_scale))
        p["opacity"] = _bound(p["opacity"], -8., 5.)
        p["logits"] = _bound(p["logits"], -8., 8.)
        p["exposure"][:, 0] = _bound(p["exposure"][:, 0], -.12, .12)
        p["exposure"][:, 1] = _bound(p["exposure"][:, 1], -.055, .055)
        p["exposure"][0] = 0.

    def refine(self, limit, primitive):
        p = self.params
        opacity, score = host(sigmoid(p["opacity"])), host(self.score)
        keep = opacity >= .185
        keep[opacity.argmax()] = True
        pruned = len(keep) - int(keep.sum())
        count = min(max(1, len(keep)//8), max(0, limit - int(keep.sum())))
        candidates = np.flatnonzero(keep & (score > 1e-16) & (opacity > .38))
        split = candidates[np.argsort(-score[candidates], kind="stable")[:count]]
        n = len(split)
        keep[split] = False
        ids = np.concatenate([np.flatnonzero(keep), split, split])
        if is_torch(p["means"]):
            ids = torch.as_tensor(ids, device=p["means"].device)
        for arrays in (p, self.first, self.second):
            for name, value in arrays.items():
                if name != "exposure":
                    arrays[name] = value[ids]
                    if n and arrays is not p:
                        arrays[name][-2*n:] = 0.
        self.anchor = self.anchor[ids]
        if n:
            # Symmetric children along the longest active axis. Match the
            # parent's on-centre transmittance before the spatial separation.
            s = exp(p["log_scales"][-n:])
            k = s[:, :2 if primitive == "2dgs" else 3].argmax(-1)
            along = like(like([0, 1, 2], s) == k[:, None], s)
            R = quaternion_matrix(p["quats"][-n:])
            offset = .42*(R * (s*along)[:, None, :]).sum(-1)
            p["means"][-2*n:-n] -= offset
            p["means"][-n:] += offset
            child_logit = like(logit(1 - np.sqrt(1-opacity[split])), s)
            for section in (slice(-2*n, -n), slice(-n, None)):
                p["log_scales"][section] -= math.log(1.55)*along
                self.anchor[section] = p["log_scales"][section]
                p["opacity"][section] = child_logit
        self.score = p["opacity"]*0
        return n, pruned


def digest(params):
    h = hashlib.sha256()
    for k in sorted(params):
        a = np.ascontiguousarray(host(params[k]))
        h.update(f"{k}:{a.shape}:{a.dtype}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def view_schedule(n, steps, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps/n))])[:steps]


def train_model(train, cloud, profile, arm, opt):
    params = initialise(cloud, arm, len(train), profile, opt)
    state = Adam(params, profile)
    schedule = view_schedule(len(train), opt.steps, opt.seed)
    interval = min(200, max(1, opt.steps//4))
    log = dict(initial_count=len(cloud.xyz), initial_sha256=digest(params), lr=state.lr,
               schedule_sha256=digest({"order": schedule}), split=0, pruned=0)

    @lru_cache(maxsize=getattr(train, "capacity", len(train)))
    def targets(index):
        view = train[index]
        tensor = params["means"]
        geometry = prepare_geometry(view, profile, tensor) if arm == "v3_geo" else None
        return view, like(view.rgb, tensor), geometry

    log.update(depth_samples=0, normal_samples=0)
    if opt.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for step, index in enumerate(schedule):
        view, rgb, geometry = targets(int(index))
        if geometry is not None:
            log["depth_samples"] += geometry.support[0]
            log["normal_samples"] += geometry.support[1]
            complete = step+1 == min(len(train), opt.steps)
            if complete and not min(log["depth_samples"], log["normal_samples"]):
                raise ValueError("no valid depth or normal supervision in sampled training views")
        variables = {k: (x.detach().requires_grad_() if is_torch(x) else _Var(x))
                     for k, x in params.items()}
        pred = render(variables, view, profile, opt)
        loss = objective(variables, pred, rgb, int(index), profile, step, opt.steps, geometry)
        loss.backward()
        losses.append(raw(loss))
        grads = {k: x.grad if x.grad is not None else raw(x)*0 for k, x in variables.items()}
        state.update(grads, step, opt.steps)
        if (step+1) % interval == 0 and step+1 <= .76*opt.steps and step+1 >= .1*opt.steps:
            split, pruned = state.refine(opt.max_points, opt.primitive)
            log["split"] += split
            log["pruned"] += pruned
        if opt.log_every and ((step+1) % opt.log_every == 0 or step+1 == opt.steps):
            print(f"{arm} {step+1}/{opt.steps} n={len(params['means'])} loss={float(raw(loss)):.6f}",
                  file=sys.stderr, flush=True)
        if (step+1) % 32 == 0 and not np.isfinite(float(raw(loss))):
            raise FloatingPointError(f"{arm}: non-finite loss at {step+1}")
        del variables, pred, loss
    if opt.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    losses = host(stack(losses))
    if not np.isfinite(losses).all() or any(not np.isfinite(host(v)).all() for v in params.values()):
        raise FloatingPointError(f"{arm}: non-finite training state")
    window = min(len(train), max(1, len(losses)//2))
    log.update(train_seconds=elapsed, steps=opt.steps, count=len(params["means"]),
               loss_window_steps=window, first_window_loss=float(losses[:window].mean()),
               last_window_loss=float(losses[-window:].mean()),
               final_sha256=digest(params))
    return params, log


def ssim(a, b):
    """Per-channel local SSIM, 11x11 Gaussian (sigma=1.5), reflected boundary."""
    weights = np.exp(-.5*(np.arange(-5, 6)/1.5)**2)
    weights /= weights.sum()

    def smooth(img):
        for axis in (0, 1):
            pad = [(0, 0)]*3
            pad[axis] = (5, 5)
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(img, pad, mode="reflect"), 11, axis=axis)
            img = np.einsum("...i,i->...", windows, weights)
        return img

    a, b = a.astype(np.float64), b.astype(np.float64)
    x, y = smooth(a), smooth(b)
    contrast = (2*(smooth(a*b)-x*y)+.03**2)/(smooth(a*a)+smooth(b*b)-x*x-y*y+.03**2)
    return float((((2*x*y+.01**2)/(x*x+y*y+.01**2))*contrast).mean())


def metrics(predictions, profile=None):
    """Pooled RGB/depth errors and normal median, mean of per-image SSIMs.

    Only reference validity controls the denominator. Misses are z=0 and
    normal=0 (90 degrees). Coverage is reported separately, never used to crop.
    """
    sq = l1 = zsq = wall_sum = 0.
    channels = valid_count = accurate = wall_count = covered = 0
    angles, similarities = [], []
    edge_count = 0
    edge_sq = 0.
    for view, pred in predictions:
        rgb, depth, normal, alpha = (host(a) for a in
                                     (pred.rgb, pred.depth, pred.normal, pred.alpha))
        if not all(np.isfinite(a).all() for a in (rgb, depth, normal, alpha)):
            raise FloatingPointError(f"invalid render on {view.name}")
        rgb = rgb.clip(0., 1.)
        e = rgb.astype(np.float64) - view.rgb
        sq += float((e*e).sum())
        l1 += float(abs(e).sum())
        channels += e.size
        similarities.append(ssim(rgb, view.rgb))
        valid = np.isfinite(view.depth) & (view.depth > NEAR) & ~view.sky & (view.conf > 0)
        valid_count += int(valid.sum())
        covered += int((valid & (alpha >= .5)).sum())
        error = abs(np.where(alpha > 1e-8, depth, 0).astype(np.float64) - view.depth)
        zsq += float((error[valid]**2).sum())
        if profile is not None:
            # Diagnostic only. Never crop the main evaluation to the training mask.
            edge = valid & (geometry_weights(view, profile)[0] == 0)
            edge_count += int(edge.sum())
            edge_sq += float((error[edge]**2).sum())
        accurate += int((error[valid] < .02).sum())
        if view.wall is not None:
            wall = valid & view.wall
            wall_count += int(wall.sum())
            wall_sum += float(error[wall].sum())
        ok = valid & (np.linalg.norm(view.normal, axis=-1) > .5)
        if ok.any():
            a = unit(np.where(alpha[ok, None] > 1e-8, normal[ok], 0.).astype(np.float64))
            b = unit(view.normal[ok].astype(np.float64))
            angles.append(np.degrees(np.arccos((a*b).sum(-1).clip(-1, 1))).astype(np.float32))
    if not channels:
        raise ValueError("no test cameras")
    inside = valid_count - edge_count
    return dict(edge_pixels=edge_count if profile is not None else None,
                edge_sse_pct=100*edge_sq/zsq if profile is not None and zsq else None,
                edge_rmse_cm=100*math.sqrt(edge_sq/edge_count) if edge_count else None,
                interior_rmse_cm=(100*math.sqrt(max(0., zsq-edge_sq)/inside)
                                  if profile is not None and inside else None),
                psnr_db=-10*math.log10(max(sq/channels, 1e-15)),
                ssim=float(np.mean(similarities)), l1=l1/channels,
                depth_rmse_cm=100*math.sqrt(zsq/valid_count) if valid_count else None,
                lt2cm_pct=100*accurate/valid_count if valid_count else None,
                wall_mae_cm=100*wall_sum/wall_count if wall_count else None,
                normal_median_deg=float(np.median(np.concatenate(angles))) if angles else None,
                valid_pixels=valid_count, wall_pixels=wall_count,
                coverage_pct=100*covered/valid_count if valid_count else None)


def run_case(train, test, cloud, profile_name, arm, opt, synthetic):
    profile = PROFILES[profile_name]
    params, result = train_model(train, cloud, profile, arm, opt)
    result.update(profile=profile_name, arm=arm, floater_pct=None, floater_opacity_pct=None)
    predictions = ((v, render(params, v, profile, opt)) for v in test)
    result.update(metrics(predictions, profile))
    if synthetic:
        distance = surface_distance(host(params["means"]), profile_name)
        floating = distance > .05
        result["floater_pct"] = float(100*np.mean(floating))
        opacity = host(sigmoid(params["opacity"]))
        result["floater_opacity_pct"] = float(100*opacity[floating].sum()/opacity.sum())
        result["injected_outliers"] = round(.18*len(cloud.xyz)) if arm == "noisy" else 0
    return result, params


def benchmark(opt, width=48, profiles=("indoor", "outdoor"), verbose=False):
    results = []
    splits = {}
    for profile in profiles:
        train, test = synthetic_views(profile, width, opt.seed)
        splits[profile] = dict(train=[v.name for v in train], test=[v.name for v in test])
        clouds = synthetic_clouds(train, profile, opt.seed, opt.max_points)
        for arm in ARMS:
            row, _ = run_case(train, test, clouds[arm], profile, arm, opt, True)
            results.append(row)
            if verbose:
                print(f"[{len(results)}/{4*len(profiles)}] {profile}/{arm} "
                      f"{row['psnr_db']:.3f} dB, {row['depth_rmse_cm']:.3f} cm, "
                      f"{row['train_seconds']:.2f} s", file=sys.stderr, flush=True)
    return dict(options=asdict(opt), resolution=[width, 3*width//4], splits=splits,
                profiles={k: asdict(PROFILES[k]) for k in profiles}, results=results)


# File I/O. Read only undistorted intrinsics, poses and (optionally) sparse
# seeds. Skip the observation tracks rather than instantiating an SfM model.
@dataclass
class Camera:
    name: str
    size: tuple
    K: np.ndarray
    w2c: np.ndarray


def _unpack(f, fmt):
    layout = struct.Struct("<" + fmt)
    data = f.read(layout.size)
    if len(data) != layout.size:
        raise ValueError(f"truncated COLMAP file: {f.name}")
    return layout.unpack(data)


def _skip_track(f, count, item_size, end):
    # Seeking past EOF succeeds even for the last record of a truncated model.
    if f.tell() + count * item_size > end:
        raise ValueError(f"truncated COLMAP track: {f.name}")
    f.seek(count * item_size, 1)


def _text_records(f):
    return (line.strip() for line in f if line.strip() and not line.lstrip().startswith("#"))


def _intrinsics(model, params):
    if model in (0, "SIMPLE_PINHOLE"):
        fx, cx, cy = params
        fy = fx
    elif model in (1, "PINHOLE"):
        fx, fy, cx, cy = params
    else:
        raise ValueError(f"undistort images before training, unsupported camera {model}")
    if min(fx, fy) <= 0 or not np.isfinite(params).all():
        raise ValueError("invalid intrinsics")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)


def read_colmap(folder, world_scale=1.):
    """Read both official COLMAP pose formats. Preserve subdirectories and spaces."""
    cameras, frames = {}, []

    def add(name, cid, pose):
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"expected a relative image path: {name}")
        if cid not in cameras:
            raise ValueError(f"missing camera {cid} for {name}")
        size, K = cameras[cid]
        if min(size) <= 0:
            raise ValueError(f"invalid camera dimensions for {name}")
        q = np.array(pose[:4], dtype=np.float64)
        if np.linalg.norm(q) < 1e-8 or not np.isfinite(pose).all():
            raise ValueError(f"invalid pose for {name}")
        W = np.eye(4, dtype=np.float32)
        W[:3, :3] = quaternion_matrix(q)
        W[:3, 3] = np.asarray(pose[4:])*world_scale
        frames.append(Camera(name, size, K, W))

    if (folder/"cameras.bin").exists():
        with (folder/"cameras.bin").open("rb") as f:
            for _ in range(_unpack(f, "Q")[0]):
                cid, model, w, h = _unpack(f, "IiQQ")
                if model not in (0, 1):
                    raise ValueError(f"undistort images before training, camera model {model}")
                cameras[cid] = ((w, h), _intrinsics(model, _unpack(f, "3d" if model == 0 else "4d")))
        with (folder/"images.bin").open("rb") as f:
            end = (folder/"images.bin").stat().st_size
            for _ in range(_unpack(f, "Q")[0]):
                _, *pose, cid = _unpack(f, "I7dI")
                name = bytearray()
                while True:
                    c = f.read(1)
                    if not c:
                        raise ValueError("truncated image name")
                    if c == b"\0":
                        break
                    name.extend(c)
                add(name.decode("utf-8"), cid, pose)
                _skip_track(f, _unpack(f, "Q")[0], 24, end)
    else:
        with (folder/"cameras.txt").open() as f:
            for line in _text_records(f):
                cid, model, w, h, *params = line.split()
                cameras[int(cid)] = ((int(w), int(h)), _intrinsics(model, list(map(float, params))))
        for header, _ in colmap_image_records(folder/"images.txt"):
            _, *pose, cid, name = header
            add(name, int(cid), list(map(float, pose)))
    if not frames or len({v.name for v in frames}) != len(frames):
        raise ValueError("empty model or duplicate image names")
    return sorted(frames, key=lambda v: v.name)


def read_sparse(folder):
    samples = []
    if (folder/"points3D.bin").is_file():
        with (folder/"points3D.bin").open("rb") as f:
            end = (folder/"points3D.bin").stat().st_size
            for _ in range(_unpack(f, "Q")[0]):
                _, *values, _, length = _unpack(f, "Q3d3BdQ")
                samples.append(values)
                _skip_track(f, length, 8, end)
    else:
        with (folder/"points3D.txt").open() as f:
            for line in _text_records(f):
                samples.append(list(map(float, line.split(maxsplit=7)[1:7])))
    if not samples:
        raise ValueError("empty COLMAP sparse cloud")
    data = np.asarray(samples)
    if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
        raise ValueError("invalid COLMAP sparse coordinates or colors")
    return data[:, :3], data[:, 3:]/255.


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
              "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
              "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_ply(path, budget, seed):
    """Bound memory before adaptive sampling, even for multi-million-point PLYs."""
    fields, count, element, fmt = [], 0, None, None
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"invalid PLY header: {path}")
        for line in f:
            parts = line.decode("ascii").split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                element = parts[1]
                if element == "vertex":
                    count = int(parts[2])
                elif not count:
                    raise ValueError("expected vertex as the first PLY element")
            elif parts[0] == "property" and element == "vertex":
                if parts[1] not in _PLY_TYPES:
                    raise ValueError(f"unsupported PLY property {parts[1]}")
                fields.append((parts[2], _PLY_TYPES[parts[1]]))
            elif parts[0] == "end_header":
                break
        else:
            raise ValueError("unterminated PLY header")
        if count <= 0 or fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError("empty cloud or unsupported PLY format")
        dtype = np.dtype(fields).newbyteorder(">" if fmt == "binary_big_endian" else "<")
        pick = None
        if count > budget:
            pick = np.sort(np.random.default_rng(seed).choice(count, budget, replace=False))
        if fmt == "ascii":
            def records():
                k = 0
                for i in range(count):
                    line = f.readline()
                    if not line:
                        raise ValueError("truncated PLY data")
                    if pick is None or (k < len(pick) and i == pick[k]):
                        k += 1
                        yield line
            data = np.atleast_1d(np.loadtxt(records(), dtype=dtype))
        else:
            data = np.memmap(path, mode="r", offset=f.tell(), dtype=dtype, shape=(count,))
            if pick is not None:
                data = data[pick]
    names = set(dtype.names)

    def columns(keys):
        return np.column_stack([data[k] for k in keys]).astype(np.float32)

    xyz = columns("xyz")
    keys = ("red", "green", "blue") if "red" in names else ("r", "g", "b")
    if not set(keys) <= names:
        raise ValueError("expected RGB values in seed PLY")
    rgb = columns(keys)
    if dtype[keys[0]].kind in "iu" or np.nanmax(rgb) > 1:
        rgb /= 255.
    keys = ("nx", "ny", "nz")
    normal = columns(keys) if set(keys) <= names else np.zeros_like(xyz)
    valid = np.isfinite(xyz).all(1) & np.isfinite(rgb).all(1)
    if not valid.any():
        raise ValueError("no finite seed points")
    return xyz[valid], rgb[valid].clip(0., 1.), np.nan_to_num(normal[valid], posinf=0., neginf=0.)


def _map_path(root, kind, name):
    base = root/"supervision"/kind/name
    for stem in (base, base.with_suffix("")):
        for ext in (".npy", ".dmb", ".png", ".exr"):
            p = Path(str(stem) + ext)
            if p.is_file():
                return p
    return None


def _read_map(path, kind, size):
    import cv2
    if path.suffix == ".npy":
        a = np.load(path, allow_pickle=False)
    elif path.suffix == ".dmb":
        a = read_dmb(path, 3 if kind == "normals" else 1)
    else:
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"cannot decode {path}")
        if a.ndim == 3:
            a = a[..., :3][..., ::-1]
    if kind == "normals" and a.ndim == 3 and a.shape[-1] != 3 and a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if (kind == "normals" and (a.ndim != 3 or a.shape[-1] != 3)) or (
            kind != "normals" and a.ndim != 2):
        raise ValueError(f"wrong {kind} dimensions {a.shape}: {path}")
    if abs(a.shape[1] - a.shape[0]*size[0]/size[1]) > 2 + size[0]/size[1]:
        raise ValueError(f"{path}: map aspect ratio disagrees with image")
    dtype = a.dtype
    a = a.astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        if kind == "depths" and dtype == np.uint16:
            a *= .001
        elif kind == "normals":
            a = 2*a/np.iinfo(dtype).max - 1
        elif kind == "conf":
            a /= np.iinfo(dtype).max
    return cv2.resize(a, size, interpolation=cv2.INTER_NEAREST_EXACT)


def load_view(root, camera, max_side, normal_space, depth_scale, require_maps):
    import cv2
    image = cv2.imread(str(root/"images"/camera.name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"cannot read image {camera.name}")
    iw, ih = image.shape[1], image.shape[0]
    cw, ch = camera.size
    if abs(iw-ih*cw/ch) > 2 + cw/ch:
        raise ValueError(f"{camera.name}: COLMAP/image aspect ratio mismatch")
    factor = min(1., max_side/max(iw, ih)) if max_side else 1.
    w, h = max(1, round(iw*factor)), max(1, round(ih*factor))
    K = camera.K.copy()
    K[0] *= w/cw
    K[1] *= h/ch
    rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)/255.
    maps = {}
    for kind in ("depths", "normals", "conf", "sky"):
        path = _map_path(root, kind, camera.name)
        if path is not None:
            maps[kind] = _read_map(path, kind, (w, h))
        elif require_maps and kind != "sky":
            raise FileNotFoundError(f"missing supervision/{kind} for {camera.name}")
    depth = maps.get("depths", np.zeros((h, w), np.float32))*depth_scale
    normal = maps.get("normals", np.zeros_like(rgb))
    conf = maps.get("conf", np.ones_like(depth))
    sky = maps.get("sky", np.zeros_like(depth)) > 0
    depth[~np.isfinite(depth) | (depth <= NEAR) | sky] = 0.
    conf[~np.isfinite(conf) | (depth == 0)] = 0.
    normal[~np.isfinite(normal).all(-1)] = 0.
    R = camera.w2c[:3, :3]
    if normal_space == "camera":
        normal = normal @ R
    normal = unit(normal)
    normal[(normal*(pixel_rays(K, h, w) @ R)).sum(-1) > 0] *= -1
    return View(camera.name, K, camera.w2c, rgb, depth, normal, conf.clip(0., 1.), sky)


class ViewSet:
    """Decode views lazily. The trainer limits its prepared view cache to capacity."""
    def __init__(self, cameras, args, training):
        self.cameras = cameras
        self.args = args
        self.required = training and args.arm == "v3_geo"
        self.capacity = args.cache_views

    def __len__(self):
        return len(self.cameras)

    def __getitem__(self, index):
        args = self.args
        return load_view(args.data, self.cameras[index], args.max_side, args.normal_space,
                         args.depth_scale, self.required)


def real_training(args, opt):
    root = args.data
    folder = args.colmap or root/"sparse"/"0"
    cameras = read_colmap(folder, args.world_scale)
    if len(cameras) < 2:
        raise ValueError("training requires at least two views for a holdout")
    train = ViewSet([v for i, v in enumerate(cameras) if i % args.holdout_every], args, True)
    test = ViewSet(cameras[::args.holdout_every], args, False)
    if train.required:
        for camera in train.cameras:
            for kind in ("depths", "normals", "conf"):
                if _map_path(root, kind, camera.name) is None:
                    raise FileNotFoundError(f"missing supervision/{kind} for {camera.name}")
    voxel = args.voxel_size or PROFILES[args.profile].voxel
    limit = max(1, int(.70*opt.max_points))  # reserve room for refinement
    ply = None
    if args.arm == "sparse":
        xyz, rgb = read_sparse(folder)
        if len(xyz) > limit:
            pick = np.random.default_rng(opt.seed).choice(len(xyz), limit, replace=False)
            xyz, rgb = xyz[pick], rgb[pick]
        cloud = Cloud(xyz*args.world_scale, rgb, np.zeros_like(xyz), np.full(len(xyz), voxel))
    else:
        ply = args.ply or root/"points3D.ply"
        if not args.ply and not ply.exists():
            ply = folder/"points3D.ply"
        xyz, colors, normals = read_ply(ply, 6*limit, opt.seed)
        xyz *= args.world_scale
        if args.arm == "noisy":
            # For real data this is the raw dense input. Never inject synthetic noise.
            ids = np.random.default_rng(opt.seed).permutation(len(xyz))[:limit]
            cloud = Cloud(xyz[ids], colors[ids], normals[ids], np.full(len(ids), 1.28*voxel))
        else:
            cloud = adaptive_cloud(xyz, colors, normals, voxel, limit, opt.seed)
    result, params = run_case(train, test, cloud, args.profile, args.arm, opt, False)
    report = dict(options=asdict(opt), data=str(root), colmap=str(folder), ply=str(ply) if ply else None,
                  geometry_reference="supplied maps (if present), not independent truth",
                  world_scale=args.world_scale, depth_scale=args.depth_scale,
                  normal_space=args.normal_space, voxel_size=voxel, max_side=args.max_side,
                  splits=dict(train=[c.name for c in train.cameras], test=[c.name for c in test.cameras]),
                  results=[result])
    return report, params


def resolve_engine(backend, engine, device):
    global torch
    if backend == "gsplat":
        if device == "cpu" or engine == "numpy":
            raise ValueError("gsplat requires PyTorch and CUDA")
        device, engine = "cuda", "torch"
    if engine != "numpy":
        try:
            import torch as package
            torch = package
        except ModuleNotFoundError as error:
            if error.name != "torch" or engine == "torch" or device == "cuda":
                raise
            engine = "numpy"
        else:
            engine = "torch"
    if device == "auto":
        device = "cuda" if engine == "torch" and torch.cuda.is_available() else "cpu"
    if device == "cuda" and (engine != "torch" or not torch.cuda.is_available()):
        raise ValueError("CUDA requested but not available")
    if backend == "gsplat":
        import gsplat
        if not all(hasattr(gsplat, fn) for fn in ("rasterization", "rasterization_2dgs",
                                                   "rasterize_to_indices_in_range")):
            raise RuntimeError("gsplat 1.5.3 with the native rasterization_2dgs API is required")
    return engine, device


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("self-benchmark", "train"), default="self-benchmark")
    p.add_argument("--backend", choices=("torch_ref", "gsplat"), default="torch_ref")
    p.add_argument("--ref-engine", choices=("auto", "torch", "numpy"), default="auto")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--primitive", choices=("3dgs", "2dgs"), default="3dgs")
    p.add_argument("--depth-mode", choices=("expected", "median"), default="expected")
    p.add_argument("--profile", choices=PROFILES, help="default both in benchmark, indoor in train")
    p.add_argument("--steps", type=int, help="default 120 for synthetic, 7000 for real training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=48, help="synthetic width (4:3, minimum 16)")
    p.add_argument("--max-points", type=int, help="hard cap including splits")
    p.add_argument("--log-every", type=int, help="training log interval (0 disables)")
    p.add_argument("--output", type=Path, help="new directory, required in train mode")
    data = p.add_argument_group("real training")
    data.add_argument("--data", type=Path, help="scene root")
    data.add_argument("--colmap", type=Path, help="override sparse/0 (e.g. dslr_calibration_undistorted)")
    data.add_argument("--ply", type=Path, help="override points3D.ply")
    data.add_argument("--normal-space", choices=("camera", "world"), default="camera")
    data.add_argument("--depth-scale", type=float, default=1.)
    data.add_argument("--world-scale", type=float, default=1.)
    data.add_argument("--arm", choices=ARMS, default="v3_geo",
                      help="default v3_geo requires supervision. Real noisy uses the supplied raw PLY.")
    data.add_argument("--max-side", type=int, help="0 for full resolution, otherwise shrink long edge")
    data.add_argument("--cache-views", type=int, default=8, help="max prepared train views on device")
    data.add_argument("--holdout-every", type=int, default=8, help="hold out sorted indices 0, k, 2k, ...")
    data.add_argument("--voxel-size", type=float, help="coarse cell size (metres)")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    real = args.mode == "train"
    if real and (args.data is None or args.output is None):
        p.error("--mode train requires --data and --output")
    if not real and any((args.data, args.colmap, args.ply)):
        p.error("real inputs require --mode train")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error(f"output directory already exists: {args.output}")
    if args.seed < 0:
        p.error("seed must be nonnegative")
    if args.width < 16 or args.holdout_every < 2 or args.cache_views < 0:
        p.error("need --width >= 16, --holdout-every >= 2 and --cache-views >= 0")
    if args.steps is None:
        args.steps = 7000 if real else 120
    if args.max_side is None:
        args.max_side = 1280 if args.backend == "gsplat" else 96
    if args.max_points is None:
        args.max_points = 2048 if real and args.backend == "torch_ref" else 300000
    if args.log_every is None:
        args.log_every = 100 if real else 0
    positive = [args.depth_scale, args.world_scale, args.steps, args.max_points]
    if args.voxel_size is not None:
        positive.append(args.voxel_size)
    if args.max_side < 0 or args.log_every < 0 or not all(math.isfinite(v) and v > 0 for v in positive):
        p.error("expected positive finite scales, step and point counts, nonnegative size/log interval")
    try:
        engine, device = resolve_engine(args.backend, args.ref_engine, args.device)
    except (ValueError, RuntimeError, ImportError) as error:
        p.error(f"{args.backend} unavailable: {error}")
    opt = Options(args.backend, engine, device, args.primitive, args.depth_mode,
                  args.steps, args.seed, args.max_points, args.log_every)
    versions = dict(python=sys.version.split()[0], numpy=np.__version__)
    if engine == "torch":
        torch.manual_seed(args.seed)
        versions["torch"] = torch.__version__
        if device == "cpu":
            torch.set_num_threads(1)
        else:
            versions["cuda"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name()
    if args.backend == "gsplat":
        import gsplat
        versions["gsplat"] = gsplat.__version__
    print(f"{opt.backend} / {engine} / {device}, {opt.primitive}, {opt.depth_mode}, "
          f"{opt.steps} steps, seed {opt.seed}", file=sys.stderr, flush=True)
    if real:
        args.profile = args.profile or "indoor"
        report, params = real_training(args, opt)
    else:
        profiles = [args.profile] if args.profile else tuple(PROFILES)
        report = benchmark(opt, args.width, profiles, verbose=True)
    report["versions"] = versions
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    contents = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        if real:
            np.savez(args.output/"model.npz", **{name: host(x) for name, x in params.items()})
        (args.output/"metrics.json").write_text(contents+"\n", encoding="utf-8")
    print(contents)


if __name__ == "__main__":
    main()
