"""Face crops: the square region of each render that gets stylized and that
baking fits against, plus renders/face_boxes.json (schema face_boxes/v1), the
file that hands those crops to an external stylizer (noobai/scripts/
stylize_3dgs.py) and back to baking (external_style.py).

The crop is decided here, by the 3DGS side only, so that the region an
external stylizer translates and the region the bake loss covers are always
the same one. compute_square/clip_square are the exact formulas
DDPMStyleTransfer.stylize has always used (it calls them too): Python's
round() rounds halves to even, so a re-implementation elsewhere (e.g. NumPy)
could land 1 px off.

Pixel conventions: x right, y down, origin top-left; ranges are half-open
[x0, y0, x1, y1] (x0 <= x < x1), matching tensor slicing [:, y0:y1, x0:x1];
image sizes are [W, H]; colours are 8-bit sRGB [R, G, B].
"""

import datetime
import json
import os
import tempfile

import numpy as np

from style_pipeline.face_region import detect_face

SCHEMA = "face_boxes/v1"
BOX_SOURCES = ("detector", "projection")
# --- projection (face_crop.source: projection) ---
# Views where both the detector and the projection give a crop are needed to
# calibrate the projected crop's size to the detector's; with fewer, the
# config's projection_k_default is used.
_MIN_CALIBRATION_VIEWS = 5
_MIN_SIDE_PX = 64


def compute_square(bbox, scale):
    """bbox = (x1, y1, x2, y2) -> square (cx0, cy0, side): a square of side
    scale * the bbox's longer side, centered on the bbox. May extend past the
    image."""
    x1, y1, x2, y2 = bbox
    side = int(round(max(x2 - x1, y2 - y1) * scale))
    cx0 = int(round((x1 + x2) / 2 - side / 2))
    cy0 = int(round((y1 + y2) / 2 - side / 2))
    return cx0, cy0, side


def clip_square(square, w, h):
    """Overlap of square (cx0, cy0, side) with a w x h image, half-open
    (ix0, iy0, ix1, iy1)."""
    cx0, cy0, side = square
    return max(cx0, 0), max(cy0, 0), min(cx0 + side, w), min(cy0 + side, h)


def detector_boxes(rendered, scale, conf_threshold):
    """rendered: {image_name: (3, H, W) float tensor in [0, 1]} -> (views,
    skipped) entries for face_boxes.json, from the res10 face detector run on
    each render (as DDPMStyleTransfer.stylize does)."""
    views, skipped = {}, {}
    for name, image in rendered.items():
        _, h, w = image.shape
        image_bgr = (image.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)[:, :, ::-1].copy()
        found = detect_face(image_bgr, conf_threshold=conf_threshold)
        if found is None:
            skipped[name] = "no_face_detected"
            continue
        bbox, conf = found
        square = compute_square(bbox, scale)
        views[name] = {
            "file": f"{name}.png", "image_size": [w, h], "face_bbox": list(bbox),
            "det_conf": round(conf, 4), "square": list(square), "clip": list(clip_square(square, w, h)),
        }
    return views, skipped


def projection_boxes(cameras, center, radius, detector_views, k_default):
    """Crops from the 3D face sphere (center, radius; see
    face_region.compute_face_region) projected into each camera, so views the
    detector misses (profiles, looking down) still get one. The projected
    side 2 * r_px is scaled by k, the median ratio of the detector's side to
    it over views that have both (k_default with fewer than
    _MIN_CALIBRATION_VIEWS such views), so both kinds of crop come out about
    the same size. Returns (views, skipped, k)."""
    center = np.asarray(center, dtype=np.float64)
    projected = {}
    for cam in cameras:
        w, h = cam.image_width, cam.image_height
        world_to_cam = cam.world_view_transform.detach().cpu().numpy().T  # stored transposed
        z = (world_to_cam[:3, :3] @ center + world_to_cam[:3, 3])[2]
        if z <= 0:
            projected[cam.image_name] = None
            continue
        clip_space = np.append(center, 1.0) @ cam.full_proj_transform.detach().cpu().numpy()
        ndc = clip_space[:2] / clip_space[3]
        # The rasterizer's ndc2Pix.
        u, v = ((ndc[0] + 1.0) * w - 1.0) / 2.0, ((ndc[1] + 1.0) * h - 1.0) / 2.0
        fx = w / (2.0 * np.tan(cam.FoVx / 2.0))
        projected[cam.image_name] = (u, v, fx * radius / z, w, h)

    ratios = [detector_views[n]["square"][2] / (2.0 * p[2])
              for n, p in projected.items() if p is not None and n in detector_views]
    k = float(np.median(ratios)) if len(ratios) >= _MIN_CALIBRATION_VIEWS else float(k_default)

    views, skipped = {}, {}
    for name, p in projected.items():
        if p is None:
            skipped[name] = "behind_camera"
            continue
        u, v, r_px, w, h = p
        side = int(round(2.0 * r_px * k))
        if side < _MIN_SIDE_PX:
            skipped[name] = "too_small"
            continue
        square = (int(round(u - side / 2)), int(round(v - side / 2)), side)
        views[name] = {
            "file": f"{name}.png", "image_size": [w, h], "face_bbox": None, "det_conf": None,
            "square": list(square), "clip": list(clip_square(square, w, h)),
        }
    return views, skipped, k


def build_face_boxes(views, skipped, box_source, crop_scale, face_conf_threshold, projection_k, bg_rgb,
                     command, commit):
    return {
        "schema": SCHEMA,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "producer": {"repo": "3dgs-for-styletransfer", "commit": commit, "command": command},
        "box_source": box_source,
        "crop_scale": crop_scale,
        "face_conf_threshold": face_conf_threshold,
        "projection_k": projection_k,
        "bg_color": list(bg_rgb),
        "render_dir": "renders",
        "alpha_dir": "renders_alpha",
        "views": dict(sorted(views.items())),
        "skipped": dict(sorted(skipped.items())),
    }


def write_face_boxes(path, data):
    """Writes atomically (temp file + rename), so an interrupted run never
    leaves a truncated face_boxes.json behind."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".face_boxes.", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def validate_face_boxes(data, render_names=None):
    """Raises ValueError unless data is a consistent face_boxes/v1 document:
    the schema matches, each view's clip is its square clipped to its
    image_size, and (if render_names is given) views + skipped cover exactly
    those renders."""
    if data.get("schema") != SCHEMA:
        raise ValueError(f"face_boxes: schema is {data.get('schema')!r}, expected {SCHEMA!r}")
    if data.get("box_source") not in BOX_SOURCES:
        raise ValueError(f"face_boxes: box_source {data.get('box_source')!r} is not one of {BOX_SOURCES}")
    views, skipped = data["views"], data["skipped"]
    overlap = set(views) & set(skipped)
    if overlap:
        raise ValueError(f"face_boxes: views listed as both stylized and skipped: {sorted(overlap)}")
    for name, view in views.items():
        w, h = view["image_size"]
        expected = list(clip_square(view["square"], w, h))
        if list(view["clip"]) != expected:
            raise ValueError(f"face_boxes: {name}: clip {view['clip']} != square {view['square']} "
                             f"clipped to {w}x{h} = {expected}")
        x0, y0, x1, y1 = view["clip"]
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"face_boxes: {name}: empty clip {view['clip']}")
    if render_names is not None:
        listed = set(views) | set(skipped)
        missing, extra = sorted(set(render_names) - listed), sorted(listed - set(render_names))
        if missing or extra:
            raise ValueError(f"face_boxes: views/skipped don't match the renders "
                             f"(renders not listed: {missing}; listed without a render: {extra})")


def load_face_boxes(path, render_names=None):
    with open(path) as f:
        data = json.load(f)
    validate_face_boxes(data, render_names)
    return data


def summarize(views, skipped):
    """'130/152 views (skipped: Cam1rev 22)' -- skipped counts per camera
    (the image name's prefix before '_frame_')."""
    per_camera = {}
    for name in skipped:
        cam = name.split("_frame_")[0]
        per_camera[cam] = per_camera.get(cam, 0) + 1
    total = len(views) + len(skipped)
    detail = ", ".join(f"{c} {n}" for c, n in sorted(per_camera.items())) or "none"
    return f"{len(views)}/{total} views (skipped: {detail})"
