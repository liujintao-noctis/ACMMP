"""Write a new, standalone ACMMP scene. K uses integer pixel centers."""
import json
import os
from pathlib import Path

import cv2
import numpy as np


def write_scene(output, views, neighbors, long_edge=0, max_d=192, interval_scale=1., scores=None,
                *, link_images=False):
    if link_images and long_edge:
        raise ValueError("image links require native resolution")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'cams').mkdir()
    (folder / 'images').mkdir()
    manifest = []
    with (folder / 'pair.txt').open('w') as pairs:
        print(len(views), file=pairs)
        for i, ((path, k, pose, lo, hi), sources) in enumerate(zip(views, neighbors, strict=True)):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(str(path))
            h, w = image.shape[:2]
            k = k.copy()
            if 0 < long_edge < max(h, w):
                scale = long_edge / max(h, w)
                nw, nh = round(w * scale), round(h * scale)
                image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
                k[:2, 2] += .5
                k[:2] *= np.array([nw / w, nh / h])[:, None]
                k[:2, 2] -= .5
            name = path.name
            if link_images:
                suffix = path.suffix.lower()
                if suffix not in ('.jpg', '.jpeg', '.png'):
                    raise ValueError('seed images must be JPEG or PNG')
                name = f"{i:08}" + ('.png' if suffix == '.png' else '.jpg')
                target = folder / 'images' / name
                target.symlink_to(os.path.relpath(path.resolve(strict=True), target.parent.resolve()))
            elif not cv2.imwrite(str(folder / 'images' / f'{i:08}.jpg'), image):
                raise IOError(path)
            with (folder / 'cams' / f'{i:08}_cam.txt').open('w') as f:
                print('extrinsic', file=f)
                np.savetxt(f, pose)
                print('intrinsic', file=f)
                np.savetxt(f, k)
                # Traditional reader extends these two limits by 0.6 and 1.2.
                a, b = lo / .6, hi / 1.2
                count = max_d or max(2, round((1/a-1/b)/(1/a-1/(a+a/k[0, 0]))))
                print(a, (b-a)/(count-1)/interval_scale, count, b, file=f)
            print(i, file=pairs)
            values = scores[i] if scores is not None else [1] * len(sources)
            print(len(sources), *(f'{j} {value:.14g}' for j, value in
                                  zip(sources, values, strict=True)), file=pairs)
            manifest.append(dict(id=i, name=name, T_cw=pose.tolist(), K=k.tolist(),
                                 depth=[lo, hi], sources=list(map(int, sources))))
            if scores is not None:
                manifest[-1]['source_scores'] = values
    (folder / 'scene.json').write_text(json.dumps(manifest, indent=2))
