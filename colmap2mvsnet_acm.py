#!/usr/bin/env python3
"""Compatibility CLI. Write only to a new directory to protect existing input."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'tools'))
from convert_colmap import convert

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('image_dir', 'cameras_file', 'images_file', 'points3d_file', 'save_folder'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--model_ext', choices=['.txt', '.bin'], default='.txt')
    parser.add_argument('--max_d', type=int, default=192)
    parser.add_argument('--interval_scale', type=float, default=1)
    args = parser.parse_args()
    convert(args.image_dir, (args.cameras_file, args.images_file, args.points3d_file),
            args.save_folder, args.model_ext, count=20, max_d=args.max_d,
            interval_scale=args.interval_scale)
