"""
Dense motion field: hundreds of points on one cell, tracked every frame.

The four-marker tracker answers "where did these four spots go". This
answers "what did the whole cell do", by putting a grid of points over it
-- typically 150 to 600 of them -- and following every one of them through
every frame. From that field come the things four points cannot give:

  * a velocity at every point, not an average of four;
  * local strain: how much each patch of the cell stretched, shortened or
    sheared, from the way its own neighbours moved around it;
  * the cell's shortening measured from the whole field rather than from
    two ends, with a spread across the cell to say how uniform it was;
  * a picture: arrows, a strain mesh or a heat map over the frame, and a
    video of it.

How a point is followed
-----------------------
Two optical flows per frame, both pyramidal Lucas-Kanade:

  chained    previous frame -> this frame. Follows large motion, but a
             fraction of a pixel of error per frame adds up over a
             thousand frames.
  direct     the REFERENCE frame -> this frame, started from the chained
             guess. It cannot drift, because every frame is measured from
             the same picture, and it is the one kept whenever it passes
             its own check.

Each flow is checked by tracking it back again (forward-backward): a point
whose round trip misses its start by more than ``fb_tol`` pixels is not
trusted. A point that fails both is not guessed at silently -- it is
carried by the affine motion of the points that did pass and marked
ESTIMATED, so the field stays complete and the table says which is which.

Nothing here is sampled: one row per frame, one entry per point.
"""
from __future__ import annotations

import math

import numpy as np

try:                                        # the engine needs OpenCV
    import cv2
except Exception as exc:                    # pragma: no cover
    raise ImportError("dense_tracking needs opencv-python") from exc

METHOD = "dense_field_v1"
VERSION = "1.0"

# Point states, in the order "worst to best", so a threshold reads as one.
LOST, ESTIMATED, CHAINED, ANCHORED = 0, 1, 2, 3
STATE_NAMES = {LOST: "lost", ESTIMATED: "estimated",
               CHAINED: "chained", ANCHORED: "anchored"}

# ---- defaults, all overridable from the panel ----------------------------
SPACING_PX = 14.0          # between seeded points
SPACING_MIN, SPACING_MAX = 5.0, 60.0
EDGE_MARGIN_PX = 6.0       # keep seeds this far inside the outline
WINDOW_PX = 21             # Lucas-Kanade window (odd)
PYRAMID_LEVELS = 3
FB_TOLERANCE_PX = 1.0      # forward-backward round-trip tolerance
MIN_TEXTURE = 1e-4         # minimum eigenvalue for a seed worth tracking
SNAP_RADIUS_FRAC = 0.35    # of the spacing, when snapping seeds to texture
NEIGHBOURS = 6             # per point, for the local deformation gradient
MAX_POINTS = 4000          # a sanity ceiling, not a target
CLAHE_CLIP = 2.0


# ========================================================== preparation ==
_CLAHE = None


def prepare(frame_bgr, contrast=1.0, clahe=True):
    """One grey picture, prepared the same way on every frame."""
    global _CLAHE
    if frame_bgr is None:
        raise ValueError("No frame to prepare.")
    grey = (cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if frame_bgr.ndim == 3 else frame_bgr)
    grey = grey.astype(np.float32)
    if contrast and abs(float(contrast) - 1.0) > 1e-6:
        grey = np.clip((grey - 128.0) * float(contrast) + 128.0, 0, 255)
    out = grey.astype(np.uint8)
    if clahe:
        if _CLAHE is None:
            _CLAHE = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
        out = _CLAHE.apply(out)
    return out


def _polygon_mask(shape, polygon):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 255)
    return mask


def seed_grid(grey, polygon=None, box=None, spacing=SPACING_PX,
              margin=EDGE_MARGIN_PX, snap=True, min_texture=MIN_TEXTURE,
              max_points=MAX_POINTS):
    """
    A grid of points on the cell, each on something worth tracking.

    ``polygon`` is the cell outline (N, 2) in pixels; ``box`` is
    (x0, y0, x1, y1) and is used when there is no outline. The grid is laid
    out at ``spacing`` pixels, kept ``margin`` inside the outline, and each
    point is then moved to the strongest corner within a third of the
    spacing, so that a point sits on texture rather than on a flat patch
    where optical flow has nothing to hold on to.

    Returns (M, 2) float32. Fewer points than the grid is normal: flat
    places are dropped rather than tracked badly.
    """
    h, w = grey.shape[:2]
    spacing = float(np.clip(spacing, SPACING_MIN, SPACING_MAX))
    if polygon is not None and len(np.asarray(polygon)) >= 3:
        mask = _polygon_mask(grey.shape, polygon)
        if margin > 0:
            k = int(max(1, round(float(margin))))
            mask = cv2.erode(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError("The outline is too thin for this margin.")
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    else:
        if box is None:
            box = (0, 0, w - 1, h - 1)
        x0, y0, x1, y1 = (float(v) for v in box)
        x0, y0 = max(x0 + margin, 0), max(y0 + margin, 0)
        x1, y1 = min(x1 - margin, w - 1), min(y1 - margin, h - 1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("The area is too small for this margin.")
        mask = np.zeros((h, w), np.uint8)
        mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 255

    xs = np.arange(x0 + spacing * 0.5, x1, spacing)
    ys = np.arange(y0 + spacing * 0.5, y1, spacing)
    if not len(xs) or not len(ys):
        raise ValueError("Nothing fits at this spacing; use a smaller one.")
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
    inside = mask[np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1),
                  np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)] > 0
    pts = pts[inside]
    if not len(pts):
        raise ValueError("No grid point landed on the cell.")

    if snap:
        quality = cv2.cornerMinEigenVal(grey, blockSize=5, ksize=3)
        radius = max(1, int(round(spacing * SNAP_RADIUS_FRAC)))
        moved = []
        for x, y in pts:
            cx, cy = int(round(x)), int(round(y))
            a, b = max(cy - radius, 0), min(cy + radius + 1, h)
            c, d = max(cx - radius, 0), min(cx + radius + 1, w)
            patch = quality[a:b, c:d]
            if not patch.size:
                continue
            j, i = np.unravel_index(int(np.argmax(patch)), patch.shape)
            if float(patch[j, i]) < float(min_texture):
                continue                   # flat: nothing to follow here
            moved.append((c + i, a + j))
        pts = (np.array(moved, dtype=np.float32) if moved
               else np.empty((0, 2), np.float32))
        if len(pts):
            # the snap can land two seeds on one corner; keep one of each
            _, keep = np.unique(np.round(pts).astype(np.int32), axis=0,
                                return_index=True)
            pts = pts[np.sort(keep)]
    if not len(pts):
        raise ValueError(
            "Every grid point sat on a flat patch. Lower the texture "
            "threshold, raise the contrast, or use a wider spacing.")
    if len(pts) > max_points:
        keep = np.linspace(0, len(pts) - 1, int(max_points)).astype(int)
        pts = pts[keep]
    return np.ascontiguousarray(pts, dtype=np.float32)


# ============================================================ tracking ==
def _lk_params(window, levels):
    window = int(window) | 1
    return dict(
        winSize=(window, window), maxLevel=int(levels),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        minEigThreshold=1e-4)


def _inside(points, shape, edge=2.0):
    h, w = shape[:2]
    return ((points[:, 0] >= edge) & (points[:, 0] <= w - 1 - edge)
            & (points[:, 1] >= edge) & (points[:, 1] <= h - 1 - edge))


def _affine_from(before, after, good):
    """A similarity fit of how the trusted points moved, for the rest."""
    if int(np.count_nonzero(good)) < 3:
        return None
    src = before[good].astype(np.float64)
    dst = after[good].astype(np.float64)
    matrix, _inliers = cv2.estimateAffinePartial2D(
        src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2),
        method=cv2.LMEDS, maxIters=2000, refineIters=10)
    return matrix


def _apply_affine(matrix, points):
    if matrix is None:
        return points.copy()
    out = points @ matrix[:, :2].T + matrix[:, 2]
    return out.astype(np.float32)


def track_field(video_path, seeds, start_frame=0, end_frame=None, *,
                window=WINDOW_PX, levels=PYRAMID_LEVELS,
                fb_tol=FB_TOLERANCE_PX, reference=True, contrast=1.0,
                clahe=True, progress=None):
    """
    Follow every seeded point through every frame. See the module note.

    Returns a dict:
      frames        (T,)      the frame numbers read
      points        (T, N, 2) where every point was, in pixels
      state         (T, N)    LOST / ESTIMATED / CHAINED / ANCHORED
      fb_error      (T, N)    the round-trip error of the flow that was kept
      seeds         (N, 2)    where they started
      fps, start_frame, end_frame, window_size, method, n_points
      anchored_frac (T,)      share of points measured from the reference
    """
    seeds = np.ascontiguousarray(np.asarray(seeds, dtype=np.float32))
    if seeds.ndim != 2 or seeds.shape[1] != 2 or not len(seeds):
        raise ValueError("Seeds must be an (N, 2) array of pixel positions.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start_frame = int(max(0, start_frame))
        last = (total - 1) if total > 0 else start_frame
        end_frame = int(last if end_frame is None else min(end_frame, last))
        if end_frame < start_frame:
            raise ValueError("The last frame is before the first.")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read frame {start_frame}.")
        reference_grey = prepare(frame, contrast, clahe)
        shape = reference_grey.shape
        n = len(seeds)
        count = end_frame - start_frame + 1
        points = np.full((count, n, 2), np.nan, np.float32)
        state = np.zeros((count, n), np.uint8)
        fb_error = np.full((count, n), np.nan, np.float32)
        points[0] = seeds
        state[0] = ANCHORED
        fb_error[0] = 0.0
        frames = np.arange(start_frame, end_frame + 1, dtype=np.int64)

        lk = _lk_params(window, levels)
        previous_grey = reference_grey
        previous_points = seeds.copy()
        read_to = 0
        for row in range(1, count):
            ok, frame = capture.read()
            if not ok:
                break
            grey = prepare(frame, contrast, clahe)

            # --- chained: the previous frame to this one -----------------
            ahead, ok_a, _err = cv2.calcOpticalFlowPyrLK(
                previous_grey, grey, previous_points, None, **lk)
            back, ok_b, _err = cv2.calcOpticalFlowPyrLK(
                grey, previous_grey, ahead, None, **lk)
            chain_fb = np.linalg.norm(back - previous_points, axis=1)
            good_chain = (ok_a.ravel().astype(bool) & ok_b.ravel().astype(bool)
                          & (chain_fb <= fb_tol) & _inside(ahead, shape))

            best = np.where(good_chain[:, None], ahead, np.nan).astype(np.float32)
            kept = np.where(good_chain, CHAINED, LOST).astype(np.uint8)
            error = np.where(good_chain, chain_fb, np.nan).astype(np.float32)

            # --- direct: the reference frame to this one -----------------
            if reference:
                guess = np.where(good_chain[:, None], ahead,
                                 previous_points).astype(np.float32)
                guess = np.ascontiguousarray(guess)
                straight, ok_c, _err = cv2.calcOpticalFlowPyrLK(
                    reference_grey, grey, seeds, guess,
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
                home, ok_d, _err = cv2.calcOpticalFlowPyrLK(
                    grey, reference_grey, straight,
                    np.ascontiguousarray(seeds.copy()),
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
                straight_fb = np.linalg.norm(home - seeds, axis=1)
                good_straight = (ok_c.ravel().astype(bool)
                                 & ok_d.ravel().astype(bool)
                                 & (straight_fb <= fb_tol)
                                 & _inside(straight, shape))
                best = np.where(good_straight[:, None], straight, best)
                kept = np.where(good_straight, ANCHORED, kept).astype(np.uint8)
                error = np.where(good_straight, straight_fb, error)

            # --- whatever is left is carried, and said to be -------------
            missing = kept == LOST
            if missing.any():
                matrix = _affine_from(seeds, best, ~missing)
                if matrix is not None:
                    carried = _apply_affine(matrix, seeds)
                    best[missing] = carried[missing]
                    kept[missing] = ESTIMATED
                else:
                    best[missing] = previous_points[missing]

            points[row] = best
            state[row] = kept
            fb_error[row] = error
            read_to = row
            previous_grey = grey
            previous_points = np.ascontiguousarray(
                np.where(np.isfinite(best), best, previous_points
                         ).astype(np.float32))
            if progress is not None and (row % 10 == 0 or row == count - 1):
                try:
                    if progress(row + 1, count):
                        break
                except Exception:
                    pass
    finally:
        capture.release()

    if read_to + 1 < count:                 # a short read is a short run
        keep = read_to + 1
        frames, points = frames[:keep], points[:keep]
        state, fb_error = state[:keep], fb_error[:keep]
    anchored = (state == ANCHORED).mean(axis=1).astype(np.float32)
    return {
        "method": METHOD, "version": VERSION,
        "frames": frames, "points": points, "state": state,
        "fb_error": fb_error, "seeds": seeds,
        "fps": float(fps), "start_frame": int(start_frame),
        "end_frame": int(frames[-1]) if len(frames) else int(start_frame),
        "window_size": int(window) | 1, "levels": int(levels),
        "fb_tol": float(fb_tol), "reference": bool(reference),
        "n_points": int(len(seeds)), "anchored_frac": anchored,
    }


# ============================================================= metrics ==
def _neighbour_index(seeds, k=NEIGHBOURS):
    """The k nearest other points of each point, in the reference frame."""
    k = int(max(3, min(int(k), len(seeds) - 1)))
    diff = seeds[:, None, :] - seeds[None, :, :]
    distance = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1)[:, :k], k


def deformation(seeds, positions, neighbours=NEIGHBOURS):
    """
    The local deformation gradient F at every point, for one frame.

    Each point's own neighbours say what happened around it: with dX the
    reference offsets to them and dx the offsets now, F is the 2x2 that
    best maps one onto the other (least squares). Everything else -- areal
    strain, the principal strains, the rotation -- is read off F, so they
    are all the same measurement seen from different sides.
    """
    index, k = _neighbour_index(seeds, neighbours)
    dX = seeds[index] - seeds[:, None, :]                 # (N, k, 2)
    dx = positions[index] - positions[:, None, :]
    # F = (dx^T dX)(dX^T dX)^-1, per point
    xtx = np.einsum("nki,nkj->nij", dX, dX)
    xty = np.einsum("nki,nkj->nij", dX, dx)
    det = xtx[:, 0, 0] * xtx[:, 1, 1] - xtx[:, 0, 1] * xtx[:, 1, 0]
    safe = np.abs(det) > 1e-9
    inverse = np.zeros_like(xtx)
    inverse[safe, 0, 0] = xtx[safe, 1, 1]
    inverse[safe, 1, 1] = xtx[safe, 0, 0]
    inverse[safe, 0, 1] = -xtx[safe, 0, 1]
    inverse[safe, 1, 0] = -xtx[safe, 1, 0]
    inverse[safe] /= det[safe, None, None]
    F = np.einsum("nij,nik->njk", inverse, xty)           # (N, 2, 2)
    F[~safe] = np.nan
    return F


def _principal(F):
    """Small-strain principal values and the rotation, from F."""
    E = 0.5 * (F + np.transpose(F, (0, 2, 1))) - np.eye(2)
    trace = E[:, 0, 0] + E[:, 1, 1]
    diff = E[:, 0, 0] - E[:, 1, 1]
    radius = np.sqrt(0.25 * diff ** 2 + E[:, 0, 1] ** 2)
    first = 0.5 * trace + radius
    second = 0.5 * trace - radius
    # Positive is counter-clockwise as seen on the screen. Image rows run
    # downwards, so the sign is the opposite of the one the raw matrix
    # gives, and getting that wrong turns every cell the wrong way.
    rotation = -np.degrees(np.arctan2(0.5 * (F[:, 1, 0] - F[:, 0, 1]),
                                      0.5 * (F[:, 0, 0] + F[:, 1, 1])))
    areal = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0] - 1.0
    return first, second, rotation, areal


def field_metrics(result, um_per_px=None, axis=None, neighbours=NEIGHBOURS,
                  smooth=5):
    """
    What the field did, frame by frame and point by point.

    Per point and frame: speed, displacement from the reference, areal
    strain, the two principal strains, the local rotation. Per frame: the
    median and spread of each, the stretch along the cell's long axis (so
    a shortening in per cent, measured from the whole field rather than
    from two ends), and how many points were really measured.

    ``um_per_px`` turns pixels into microns wherever a length appears;
    ``axis`` is the cell's long axis (dx, dy) -- without it the field's own
    principal direction on the first strained frame is used.
    """
    points = np.asarray(result["points"], dtype=np.float64)
    seeds = np.asarray(result["seeds"], dtype=np.float64)
    state = np.asarray(result["state"])
    fps = float(result["fps"])
    scale = float(um_per_px) if um_per_px else 1.0
    unit = "um" if um_per_px else "px"
    T, N, _ = points.shape

    displacement = np.linalg.norm(points - seeds[None, :, :], axis=2)
    velocity = np.full((T, N), np.nan)
    if T > 2:
        central = (points[2:] - points[:-2]) * (fps / 2.0)
        velocity[1:-1] = np.linalg.norm(central, axis=2)
        velocity[0] = np.linalg.norm((points[1] - points[0]) * fps, axis=1)
        velocity[-1] = np.linalg.norm((points[-1] - points[-2]) * fps, axis=1)
    if smooth and smooth > 1 and T > smooth:
        kernel = np.ones(int(smooth)) / float(int(smooth))
        velocity = np.apply_along_axis(
            lambda col: np.convolve(col, kernel, mode="same"), 0, velocity)

    areal = np.full((T, N), np.nan)
    eps1 = np.full((T, N), np.nan)
    eps2 = np.full((T, N), np.nan)
    spin = np.full((T, N), np.nan)
    axis_stretch = np.full(T, np.nan)
    mean_F = np.full((T, 2, 2), np.nan)
    for row in range(T):
        F = deformation(seeds, points[row], neighbours)
        first, second, rotation, change = _principal(F)
        eps1[row], eps2[row], spin[row], areal[row] = (first, second,
                                                       rotation, change)
        with np.errstate(invalid="ignore"):
            mean_F[row] = np.nanmedian(F, axis=0)

    if axis is None:
        # the direction that shortens most, taken from the frame where the
        # field is furthest from the reference
        pick = int(np.nanargmax(np.nanmedian(np.abs(areal), axis=1))) if T > 1 else 0
        F = mean_F[pick]
        if np.all(np.isfinite(F)):
            values, vectors = np.linalg.eigh(0.5 * (F + F.T))
            axis = vectors[:, int(np.argmin(values))]
        else:
            axis = np.array([1.0, 0.0])
    axis = np.asarray(axis, dtype=np.float64).ravel()[:2]
    norm = float(np.linalg.norm(axis)) or 1.0
    axis = axis / norm
    for row in range(T):
        F = mean_F[row]
        if np.all(np.isfinite(F)):
            axis_stretch[row] = float(np.linalg.norm(F @ axis))

    measured = (state >= CHAINED)
    counted = measured.sum(axis=1).astype(int)

    def middle(values):
        with np.errstate(invalid="ignore"):
            return np.nanmedian(np.where(measured, values, np.nan), axis=1)

    def spread(values):
        with np.errstate(invalid="ignore"):
            kept = np.where(measured, values, np.nan)
            lo = np.nanpercentile(kept, 25, axis=1)
            hi = np.nanpercentile(kept, 75, axis=1)
        return lo, hi

    speed_lo, speed_hi = spread(velocity)
    strain_lo, strain_hi = spread(areal)
    shortening = (1.0 - axis_stretch) * 100.0
    return {
        "unit": unit, "scale": scale, "axis": axis,
        "time_s": (np.asarray(result["frames"]) - result["start_frame"]) / fps,
        "speed": velocity * scale, "displacement": displacement * scale,
        "areal_strain": areal, "eps1": eps1, "eps2": eps2, "rotation": spin,
        "speed_median": middle(velocity) * scale,
        "speed_p25": speed_lo * scale, "speed_p75": speed_hi * scale,
        "speed_p90": np.nanpercentile(np.where(measured, velocity, np.nan),
                                      90, axis=1) * scale,
        "displacement_median": middle(displacement) * scale,
        "areal_strain_median": middle(areal),
        "areal_strain_p25": strain_lo, "areal_strain_p75": strain_hi,
        "eps1_median": middle(eps1), "eps2_median": middle(eps2),
        "rotation_median": middle(spin),
        "axis_stretch": axis_stretch, "shortening_pct": shortening,
        "points_measured": counted,
        "points_anchored": (state == ANCHORED).sum(axis=1).astype(int),
        "n_points": int(N),
    }


def frame_table(result, metrics):
    """One row per frame: the whole field summarised, nothing sampled."""
    import pandas as pd
    unit = metrics["unit"]
    frames = np.asarray(result["frames"])
    table = {
        "time_s": np.round(metrics["time_s"], 6),
        "frame": frames.astype(int),
        f"speed_median_{unit}_per_s": np.round(metrics["speed_median"], 4),
        f"speed_p25_{unit}_per_s": np.round(metrics["speed_p25"], 4),
        f"speed_p75_{unit}_per_s": np.round(metrics["speed_p75"], 4),
        f"speed_p90_{unit}_per_s": np.round(metrics["speed_p90"], 4),
        f"displacement_median_{unit}": np.round(metrics["displacement_median"], 4),
        "areal_strain_median": np.round(metrics["areal_strain_median"], 6),
        "areal_strain_p25": np.round(metrics["areal_strain_p25"], 6),
        "areal_strain_p75": np.round(metrics["areal_strain_p75"], 6),
        "principal_strain_1_median": np.round(metrics["eps1_median"], 6),
        "principal_strain_2_median": np.round(metrics["eps2_median"], 6),
        "rotation_deg_median": np.round(metrics["rotation_median"], 4),
        "axis_stretch": np.round(metrics["axis_stretch"], 6),
        "shortening_pct": np.round(metrics["shortening_pct"], 4),
        "points_measured": metrics["points_measured"],
        "points_anchored": metrics["points_anchored"],
        "points_total": metrics["n_points"],
    }
    return pd.DataFrame(table)


def point_table(result, metrics, every=1):
    """
    One row per point per frame: the field itself, not a summary.

    ``every`` keeps every nth frame, for when the whole thing is larger
    than a spreadsheet will take. It is 1 by default: nothing is dropped.
    """
    import pandas as pd
    every = int(max(1, every))
    points = np.asarray(result["points"])[::every]
    state = np.asarray(result["state"])[::every]
    frames = np.asarray(result["frames"])[::every]
    times = np.asarray(metrics["time_s"])[::every]
    unit, scale = metrics["unit"], metrics["scale"]
    T, N, _ = points.shape
    index = np.arange(N)
    return pd.DataFrame({
        "time_s": np.repeat(np.round(times, 6), N),
        "frame": np.repeat(frames.astype(int), N),
        "point": np.tile(index, T),
        f"x_{unit}": np.round(points[:, :, 0].ravel() * scale, 4),
        f"y_{unit}": np.round(points[:, :, 1].ravel() * scale, 4),
        f"speed_{unit}_per_s": np.round(
            np.asarray(metrics["speed"])[::every].ravel(), 4),
        f"displacement_{unit}": np.round(
            np.asarray(metrics["displacement"])[::every].ravel(), 4),
        "areal_strain": np.round(
            np.asarray(metrics["areal_strain"])[::every].ravel(), 6),
        "state": [STATE_NAMES.get(int(v), "") for v in state.ravel()],
    })


# ============================================================= drawing ==
# Colour by the job it does: one hue, light to dark, for a magnitude
# (speed); two hues with a grey middle for a signed quantity (strain,
# where shortening and stretching are opposites and zero means nothing).
# The steps are a validated ramp, used as given rather than invented here.
SEQUENTIAL_HEX = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                  "#2370cd", "#1757ac", "#0e3d7e")
DIVERGING_HEX = ("#0e3d7e", "#1b64be", "#338ced", "#9dc8f7", "#efefef",
                 "#f3a3a3", "#ec4647", "#c42c2d", "#8f1f20")
INK = (25, 25, 25)             # BGR, the text ink
PAPER = (247, 247, 247)


def _hex_to_bgr(value):
    value = value.lstrip("#")
    return (int(value[4:6], 16), int(value[2:4], 16), int(value[0:2], 16))


def _ramp(hexes, n=256):
    stops = np.array([_hex_to_bgr(h) for h in hexes], dtype=np.float64)
    x = np.linspace(0.0, 1.0, len(stops))
    out = np.empty((n, 3), np.uint8)
    fine = np.linspace(0.0, 1.0, n)
    for channel in range(3):
        out[:, channel] = np.interp(fine, x, stops[:, channel]).astype(np.uint8)
    return out


_SEQ = _ramp(SEQUENTIAL_HEX)
_DIV = _ramp(DIVERGING_HEX)


def colour_for(values, low, high, diverging=False):
    """A colour per value, from the ramp that fits what it means."""
    values = np.asarray(values, dtype=np.float64)
    span = float(high - low) or 1.0
    t = np.clip((values - low) / span, 0.0, 1.0)
    table = _DIV if diverging else _SEQ
    index = np.nan_to_num(t * (len(table) - 1), nan=0.0).astype(int)
    return table[index]


def _text(image, where, words, scale=0.45, colour=INK, thick=1, plate=True):
    """
    Readable on any frame: ink on a pale plate the width of the words.

    Drawn once, not twice. A thicker outline of the same string is not the
    same string: OpenCV widens every glyph with the stroke, so the outline
    drifts right and leaves a ghost of the last few letters.
    """
    x, y = int(where[0]), int(where[1])
    (w, h), base = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX,
                                   scale, thick)
    if plate:
        pad = max(3, int(round(4 * scale / 0.45)))
        x0, y0 = max(x - pad, 0), max(y - h - pad, 0)
        x1 = min(x + w + pad, image.shape[1])
        y1 = min(y + base + pad, image.shape[0])
        if x1 > x0 and y1 > y0:
            patch = image[y0:y1, x0:x1]
            panel = np.full_like(patch, PAPER, dtype=np.uint8)
            cv2.addWeighted(panel, 0.78, patch, 0.22, 0, patch)
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                colour, thick, cv2.LINE_AA)


def _legend(image, low, high, label, diverging=False, k=1.0):
    """A colour bar with its two ends written out, bottom right."""
    h, w = image.shape[:2]
    width, height = int(170 * k), int(10 * k)
    x1, y1 = w - int(16 * k), h - int(26 * k)
    x0, y0 = x1 - width, y1 - height
    if x0 < 0 or y0 < 0:
        return
    bar = np.linspace(low, high, width)
    strip = colour_for(bar, low, high, diverging).reshape(1, width, 3)
    image[y0:y0 + height, x0:x1] = np.repeat(strip, height, axis=0)
    cv2.rectangle(image, (x0 - 1, y0 - 1), (x1, y1), INK, 1, cv2.LINE_AA)
    _text(image, (x0, y0 - int(6 * k)), label, 0.42 * k)
    _text(image, (x0, y1 + int(14 * k)), f"{low:g}", 0.40 * k)
    end = f"{high:g}"
    _text(image, (x1 - int(8 * k * len(end)), y1 + int(14 * k)), end, 0.40 * k)


def _triangles(seeds):
    try:
        from scipy.spatial import Delaunay
    except Exception:                       # pragma: no cover
        return None
    if len(seeds) < 4:
        return None
    try:
        return Delaunay(np.asarray(seeds, dtype=np.float64)).simplices
    except Exception:                       # pragma: no cover
        return None


def overlay_frame(frame_bgr, result, metrics, row, mode="speed", *,
                  arrows=True, trails=24, scale_um_per_px=None,
                  speed_max=None, strain_max=None, dot=3, triangles=None,
                  show_legend=True, show_time=True, arrow_gain=1.0):
    """
    One frame with the field drawn on it.

    ``mode``: "speed" (points on a one-hue ramp), "strain" (a mesh of the
    cell filled by how much each patch stretched or shortened) or "plain"
    (points alone). ``arrows`` adds the velocity direction, ``trails`` how
    many frames of tail to draw behind each point.
    """
    image = frame_bgr.copy()
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # Everything drawn scales with the frame, so a 4K recording does not
    # get the dots and lettering of a 480-pixel one.
    k = float(np.clip(image.shape[0] / 480.0, 0.75, 4.0))
    dot = max(2, int(round(dot * k)))
    line = max(1, int(round(k)))
    points = np.asarray(result["points"])
    state = np.asarray(result["state"])
    row = int(np.clip(row, 0, len(points) - 1))
    here = points[row]
    good = np.isfinite(here).all(axis=1)
    speed = np.asarray(metrics["speed"])[row]
    strain = np.asarray(metrics["areal_strain"])[row]

    if speed_max is None:
        speed_max = float(np.nanpercentile(metrics["speed"], 98)) or 1.0
    if strain_max is None:
        strain_max = float(np.nanpercentile(
            np.abs(np.asarray(metrics["areal_strain"])), 98)) or 0.05

    if mode == "strain":
        if triangles is None:
            triangles = _triangles(result["seeds"])
        if triangles is not None:
            tint = image.copy()
            middle = np.nanmean(strain[triangles], axis=1)
            colours = colour_for(middle, -strain_max, strain_max, True)
            order = np.argsort(np.nan_to_num(np.abs(middle)))
            for face in order:
                tri = triangles[face]
                if not good[tri].all() or not np.isfinite(middle[face]):
                    continue
                cv2.fillConvexPoly(
                    tint, np.round(here[tri]).astype(np.int32),
                    tuple(int(v) for v in colours[face]), cv2.LINE_AA)
            cv2.addWeighted(tint, 0.55, image, 0.45, 0, image)

    if trails and row > 0:
        first = max(0, row - int(trails))
        tail = points[first:row + 1]
        for index in np.nonzero(good)[0]:
            path = tail[:, index, :]
            keep = np.isfinite(path).all(axis=1)
            if keep.sum() < 2:
                continue
            cv2.polylines(image, [np.round(path[keep]).astype(np.int32)],
                          False, (90, 90, 90), line, cv2.LINE_AA)

    if mode == "speed":
        colours = colour_for(speed, 0.0, speed_max)
    elif mode == "strain":
        colours = colour_for(strain, -strain_max, strain_max, True)
    else:
        colours = np.repeat(np.array([[224, 140, 51]], np.uint8),
                            len(here), axis=0)

    if arrows and row > 0:
        step = points[row] - points[max(0, row - 1)]
        length = np.linalg.norm(step, axis=1)
        showing = good & np.isfinite(length) & (length > 0.05)
        gain = float(arrow_gain) * 6.0
        for index in np.nonzero(showing)[0]:
            a = tuple(np.round(here[index]).astype(int))
            b = tuple(np.round(here[index] + step[index] * gain).astype(int))
            cv2.arrowedLine(image, a, b, (40, 40, 40), line + 1,
                            cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(image, a, b,
                            tuple(int(v) for v in colours[index]), line,
                            cv2.LINE_AA, tipLength=0.35)

    # In strain mode the mesh already carries the colour, so the dots are
    # there to say where the measurements are, not to repeat it.
    plain_dots = mode == "strain"
    for index in np.nonzero(good)[0]:
        centre = tuple(np.round(here[index]).astype(int))
        colour = tuple(int(v) for v in colours[index])
        if state[row, index] <= ESTIMATED:
            cv2.circle(image, centre, dot + 1, (60, 60, 60), line,
                       cv2.LINE_AA)
        elif plain_dots:
            cv2.circle(image, centre, max(1, dot - 1), (245, 245, 245), -1,
                       cv2.LINE_AA)
            cv2.circle(image, centre, max(1, dot - 1), (40, 40, 40), line,
                       cv2.LINE_AA)
        else:
            cv2.circle(image, centre, dot, colour, -1, cv2.LINE_AA)
            cv2.circle(image, centre, dot, (35, 35, 35), line, cv2.LINE_AA)

    if show_time:
        seconds = float(np.asarray(metrics["time_s"])[row])
        frame_no = int(np.asarray(result["frames"])[row])
        measured = int(np.asarray(metrics["points_measured"])[row])
        lines = [f"{seconds:.3f} s   frame {frame_no}",
                 f"{measured} of {len(here)} points measured"]
        if np.isfinite(metrics["shortening_pct"][row]):
            lines.append("field shortening "
                         f"{metrics['shortening_pct'][row]:+.2f} %")
        for n, words in enumerate(lines):
            _text(image, (int(12 * k), int((26 + 20 * n) * k)), words,
                  (0.52 if n == 0 else 0.44) * k, INK, line)

    if scale_um_per_px:
        bar_um = _nice_bar(scale_um_per_px, image.shape[1])
        pixels = int(round(bar_um / float(scale_um_per_px)))
        h = image.shape[0]
        x0, y = int(16 * k), h - int(20 * k)
        cv2.line(image, (x0, y), (x0 + pixels, y), PAPER, line + 4,
                 cv2.LINE_AA)
        cv2.line(image, (x0, y), (x0 + pixels, y), INK, line + 1, cv2.LINE_AA)
        _text(image, (x0, y - int(8 * k)), f"{bar_um:g} um", 0.42 * k)

    if show_legend:
        if mode == "strain":
            _legend(image, -round(strain_max, 3), round(strain_max, 3),
                    "areal strain  (- shorter, + longer)", True, k)
        elif mode == "speed":
            unit = metrics["unit"]
            _legend(image, 0, round(speed_max, 2), f"speed ({unit}/s)", False,
                    k)
    return image


def _nice_bar(um_per_px, width_px):
    """A round number of microns that is a sensible fraction of the frame."""
    want = width_px * 0.18 * float(um_per_px)
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500):
        if step >= want:
            return step
    return 1000


def write_overlay_video(video_path, result, metrics, out_path, *,
                        mode="speed", fps=None, arrows=True, trails=24,
                        scale_um_per_px=None, every=1, progress=None,
                        **drawing):
    """
    The tracked field, drawn over the recording, as a playable file.

    Written with the same codec as the clipper (mp4v), one frame per
    tracked frame unless ``every`` thins it for a quick look.
    """
    points = np.asarray(result["points"])
    frames = np.asarray(result["frames"])
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open {video_path}")
    writer = None
    written = 0
    triangles = _triangles(result["seeds"]) if mode == "strain" else None
    speed_max = float(np.nanpercentile(metrics["speed"], 98)) or 1.0
    strain_max = float(np.nanpercentile(
        np.abs(np.asarray(metrics["areal_strain"])), 98)) or 0.05
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
        out_fps = float(fps or result["fps"]) / float(max(1, int(every)))
        for row in range(len(points)):
            ok, frame = capture.read()
            if not ok:
                break
            if row % int(max(1, every)):
                continue
            painted = overlay_frame(
                frame, result, metrics, row, mode=mode, arrows=arrows,
                trails=trails, scale_um_per_px=scale_um_per_px,
                speed_max=speed_max, strain_max=strain_max,
                triangles=triangles, **drawing)
            if writer is None:
                h, w = painted.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    out_fps, (w, h))
                if not writer.isOpened():
                    raise ValueError("Could not open the video writer.")
            writer.write(painted)
            written += 1
            if progress is not None and (written % 10 == 0):
                try:
                    if progress(row + 1, len(points)):
                        break
                except Exception:
                    pass
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return {"path": str(out_path), "frames": written, "fps": out_fps,
            "mode": mode}
