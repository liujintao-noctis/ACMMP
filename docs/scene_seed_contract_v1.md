# SceneSeedContract v1

The `gs-seed` reconstruction profile publishes a train-only geometry bundle. This
document specifies version `1.0` of the `cameras.json` encoding. A consumer needs
no depth maps, model weights or reconstruction SDK. The original RGB files must
remain accessible. A native bundle contains these files.

```text
bundle/
  manifest.json
  cameras/
    cameras.json
    tracks.npz
    support.npz
  images/
    00000001.jpg -> original training image
    ...
  seed_points.ply
  sfm_fallback.ply
```

Use a fresh output directory. The producer publishes the manifest last. Validate
the bundle before reading it. The validator rejects symlinks for the manifest,
PLYs and camera payloads. Each image must be a live, individually linked RGB
file with the recorded size and SHA-256. To move a bundle, restore the relative
links to byte-identical originals. Do not link an entire image directory.

## Manifest

JSON uses UTF-8. Every row in this table is required unless marked optional.

| Key | Type and constraints |
| --- | --- |
| schema_version, producer, profile | Strings `1.0`, `acmmp_v5`, `gs-seed` |
| producer_commit | Lowercase hexadecimal Git revision, 7–40 characters. Native builds use 40. |
| scene_name | Nonempty string. Use a portable, non-sensitive label. |
| coordinate_convention | `opencv_cam_T_cw` |
| pixel_center_convention | `colmap_half_pixel` |
| local_origin_offset_xyz | Three finite numbers. Add to local XYZ to get the input world coordinate. Native export uses zero offset. |
| scene_scale_m | Finite positive scene extent in metres. The native estimate is 1.1 times the greatest camera distance to their mean centre. |
| train_image_ids, val_image_ids | Ordered arrays of unique canonical unsigned decimal strings, each at most 2147483647. No overlap. Validation may be empty. |
| mvs_keyframe_ids | Ordered, duplicate-free subset of training IDs. This is the row order of the support bitmap. |
| mvs_max_size | Integer long-edge limit in pixels, 2–65535. |
| leakage_verified | Boolean true. All cameras, observations, sources and color votes must be training-only. |
| split_sha256 | SHA-256 of the ordered split as defined below. |
| source_split_sha256 | Required when an external split was supplied. SHA-256 of its original bytes. |
| seed_stats | Nonnegative integer counts for raw_fused_points, final_seed_points, flat_points, detail_points and sfm_fallback_points. |
| sha256 | Lowercase SHA-256 strings for `cameras`, `seed_points.ply` and any `sfm_fallback.ply`. |
| voxel_m | Optional object reporting positive flat, detail and sfm cell widths in metres. |

The split digest covers exactly `scene_name`, `train_image_ids`, `val_image_ids`
and `mvs_keyframe_ids`. Serialize this object with Python
`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`
and hash its UTF-8 bytes with no trailing newline. Hash each PLY directly.
For `cameras`, sort the three filenames lexicographically, concatenate
`<lowercase file SHA-256>  <filename>\n` with two ASCII spaces per entry and
hash those bytes. The manifest does not hash itself.

## Native input

The reconstruction and prior-selection commands read the same training directory
and optional split. The reference rows of `pair.txt` identify all training
images in order. Every listed source must belong to this set. The seed selector
recomputes sources on the chosen subset. The image files and integer-centred
camera text files follow the ordinary ACMMP layout.

A matching train-only COLMAP text model lives under `sparse/0` or the directory
specified by `--gs-seed-sfm`. Pinhole dimensions, poses, principal points,
feature IDs and both directions of every sparse association are checked.
The optional `scene.json` maps each input ID to its COLMAP image name.
For a binary model use the adapter in the [quick start](../README.md).

The optional `split.json` or `--gs-seed-split` file has a string `scene` and
integer arrays `train` and `test`. Without it the model must contain only
training images and validation IDs are empty. For an externally verifiable
split add an `images` object keyed by the decimal image IDs. Include a unique
`sha256` of the source image for every ID. For train IDs include the native
`width`, `height`, `role="train"`, scene image basename `image`, `K` in integer
pixel coordinates and `T_cw`. Validation images need only their digests.

## Calibration and evidence

All distances and translations must already be metric. World points are local
to the bundle. Cameras use right, down and forward axes. The homogeneous
row-major transform maps a column vector by `X_cam = T_cw * [X_local,1]`.
The last row is [0,0,0,1]. The rotation must be orthonormal with determinant +1
within 1e-6. A visible point has positive camera Z.

`cameras.json` contains `model="PINHOLE"`, `units="m"`, `tracks="tracks.npz"`
and a `cameras` array in train ID order. Each entry has integer `id`, `width`,
`height`, string `image` (a basename), `sha256`, `role="train"`, a 4×4 `T_cw`
and two 3×3 pinhole matrices `K_integer` and `K_colmap`. Both have positive
focal lengths, zero skew and bottom row [0,0,1]. COLMAP's first pixel centre
is (0.5,0.5). Add 0.5 to both integer principal coordinates before resizing.
Scale the first two rows by the actual width and height ratios, then subtract
0.5 from the principal coordinates to return to integer centres.

The NPZ files hold little-endian NumPy arrays without Python objects. In
`tracks.npz`, P sparse points own M observations by half-open CSR ranges.

| Array | Dtype | Shape |
| --- | --- | --- |
| point_id | int64 | P |
| xyz | float64 | P × 3 |
| rgb | uint8 | P × 3 |
| error | float32 | P |
| offsets | int64 | P + 1 |
| image_id, keypoint | int32 | M each |
| xy_colmap | float64 | M × 2 |

Point IDs are unique. IDs, errors and feature indices are nonnegative. Offsets
start at zero and end at M. Every track contains at least two distinct training
cameras. An image/keypoint pair belongs to at most one point. Every associated
projection has positive Z and the median observation error is below 3 pixels.
Unmatched image features are omitted. Sparse RGB is metadata. Colors of the
exported vertices come from training RGB observations.

`support.npz` contains int32 `image_ids` of length V and uint8 `packed` of shape
[V, ceil(N/8)]. Each row records one keyframe's votes for the N seed vertices in
file order. Bit 7 of byte 0 is vertex 0. Unused trailing bits are zero. Column
sums must equal `support_views` for every seed. The validator independently
reprojects a deterministic random sample of at least 32 vertices into all their
declared cameras and checks positive depth, bounds and the half-pixel shift.

## Binary PLY

Both PLYs have one `element vertex` and no faces, padding or trailing bytes.
Format is `binary_little_endian 1.0`. The 38-byte record has these properties
in order. The names for the R, G, B channels are spelled out on disk.

| Offset | Name | PLY type | Meaning |
| ---: | --- | --- | --- |
| 0 | x, y, z | float × 3 | Local world coordinates in metres |
| 12 | nx, ny, nz | float × 3 | Unit world normal, absolute length error strictly below 1e-4 |
| 24 | red, green, blue | uchar × 3 | Per-channel median RGB from distinct supporting training views, ties to even |
| 27 | scale_t | float | Strictly positive tangent radius in metres |
| 31 | flat_flag | uchar | 1 for planar surfaces, 0 for detail |
| 32 | support_views | ushort | Distinct support count including the reference if it passes verification |
| 34 | confidence | float | Bounded score in [0,1] |

All numeric fields must be finite. Require 10,000–400,000 seeds, typically
180,000–280,000. The raw count is at least the final count, which equals flat
plus detail. Require at least two views for up to 32 training cameras and at
least three for larger scenes. A seed can only count keyframes. A sparse
fallback can count any training camera. Each fallback must match a training
track at float32 precision and be strictly farther than 12 mm from every
retained MVS centroid. Count fallbacks separately. The native producer writes
an empty PLY for zero fallbacks. A reader can also accept no file and no digest
when the fallback count is zero.

The native recipe rejects inconsistent depths and normals both before and
after merging. It measures local normal dispersion on 20 neighbours. An RMS
angle below 10 degrees selects a 22 mm planar voxel, otherwise the voxel is
7 mm. Opposite surfaces are accumulated separately. Spatially stratified
sampling bounds the cloud. Project displacements to the three nearest other
points into the tangent plane, take 0.85 times their median length and clip to
[0.5, 2.5] times the applicable cell width. Sparse radii use the union of both
clouds and a 7 mm cell.

## Validation

Install NumPy, SciPy and Pillow. Run the same independent check on a production
bundle and on a relocated copy. A failed check returns nonzero, including with
Python optimization enabled.

```sh
python3 tools/validate_seed_bundle.py bundle --reference split.json --sample 4096
python3 -m unittest discover -s tests -p 'test_validate_seed_bundle.py'
```

The optional reference is the producer's original split file. Use a separately
frozen reference when comparing runs. Internal consistency cannot establish
how externally supplied poses, priors or a sparse model were estimated. Build
them on the training subset before reconstruction. Filtering tracks from a joint
training and validation solve cannot undo its influence on the geometry.
