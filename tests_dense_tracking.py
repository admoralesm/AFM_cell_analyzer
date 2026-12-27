"""
Checks for dense_tracking.py, the dense motion field.

Every check writes a small synthetic recording whose truth is known -- a
textured cell that shortens along a known axis by a known amount, and
sometimes slides or turns as well -- and asks the engine to give that back:
the positions, the strain, the shortening, and the drawings.

    python3 tests_dense_tracking.py
"""
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                                            # noqa: E402
import dense_tracking as dt                           # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


def make_cell(path, n=90, fps=30.0, amplitude=0.08, drift=0.0, turn=0.0,
              seed=5, w=480, h=360):
    """
    A textured ellipse that shortens along x by ``amplitude`` at its peak,
    optionally sliding by ``drift`` px per frame and turning by ``turn``
    degrees in all. Returns the true x-stretch per frame.
    """
    rng = np.random.default_rng(seed)
    bg = 120 + cv2.GaussianBlur(
        rng.normal(0, 3, (h, w)).astype(np.float32), (0, 0), 2)
    tex = cv2.GaussianBlur(
        rng.normal(0, 40, (h, w)).astype(np.float32), (0, 0), 1.1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, a, b = 240.0, 180.0, 120.0, 46.0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    truth = np.empty(n)
    for i in range(n):
        phase = i / max(n - 1, 1)
        s = 1.0 - amplitude * np.sin(np.pi * phase) ** 2        # x stretch
        angle = np.radians(turn * phase)
        shift = drift * i
        # map output pixels back to the reference texture
        ux = (xx - cx - shift) * np.cos(-angle) - (yy - cy) * np.sin(-angle)
        uy = (xx - cx - shift) * np.sin(-angle) + (yy - cy) * np.cos(-angle)
        rx, ry = ux / s, uy
        cell = cv2.remap(tex, (cx + rx).astype(np.float32),
                         (cy + ry).astype(np.float32), cv2.INTER_LINEAR)
        stripes = 26 * np.sin(2 * np.pi * rx / 7.0)
        inside = ((rx / a) ** 2 + (ry / b) ** 2) <= 1.0
        img = bg.copy()
        img[inside] = (bg + 45 + cell + stripes)[inside]
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = np.clip(img + rng.normal(0, 2.0, (h, w)), 0, 255)
        writer.write(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR))
        truth[i] = s
    writer.release()
    return truth, (cx, cy, a, b)


def ellipse_polygon(cx, cy, a, b, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + a * np.cos(t), cy + b * np.sin(t)])


def run(path, polygon, spacing=11.0, **kwargs):
    frame = dt.prepare(cv2.VideoCapture(str(path)).read()[1])
    seeds = dt.seed_grid(frame, polygon=polygon, spacing=spacing)
    result = dt.track_field(path, seeds, **kwargs)
    metrics = dt.field_metrics(result, axis=(1.0, 0.0))
    return seeds, result, metrics


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="dense_"))

    print("a cell that shortens along x, nothing else moving:")
    video = tmp / "shorten.mp4"
    truth, (cx, cy, a, b) = make_cell(video, n=90, amplitude=0.08)
    polygon = ellipse_polygon(cx, cy, a * 0.92, b * 0.88)
    seeds, result, metrics = run(video, polygon)
    check("the grid fills the cell", 80 <= len(seeds) <= 400,
          f"{len(seeds)} points")
    check("one row per frame, nothing sampled",
          len(result["frames"]) == 90 and result["points"].shape[0] == 90,
          f"{result['points'].shape}")
    check("every frame keeps every point",
          result["points"].shape[1] == len(seeds))
    measured = (result["state"] >= dt.CHAINED).mean()
    check("almost every point is really measured", measured > 0.95,
          f"{measured * 100:.1f} %")
    anchored = (result["state"] == dt.ANCHORED).mean()
    check("and most of them against the reference frame", anchored > 0.80,
          f"{anchored * 100:.1f} %")

    peak = int(np.argmin(truth))
    want = (1.0 - truth[peak]) * 100.0
    got = metrics["shortening_pct"][peak]
    check("the field's shortening matches the truth", abs(got - want) < 1.0,
          f"{got:.2f} % against {want:.2f} %")
    rest = metrics["shortening_pct"][0]
    check("and is zero where nothing has happened yet", abs(rest) < 0.3,
          f"{rest:+.3f} %")

    strain = metrics["areal_strain_median"][peak]
    check("the areal strain is the shortening, with no thickening",
          abs(strain - (truth[peak] - 1.0)) < 0.012,
          f"{strain:+.4f} against {truth[peak] - 1:+.4f}")
    eps1, eps2 = metrics["eps1_median"][peak], metrics["eps2_median"][peak]
    check("the two principal strains separate the axes",
          abs(eps2 - (truth[peak] - 1.0)) < 0.015 and abs(eps1) < 0.012,
          f"e1 {eps1:+.4f}, e2 {eps2:+.4f}")
    check("the rotation stays at zero",
          abs(metrics["rotation_median"][peak]) < 1.0,
          f"{metrics['rotation_median'][peak]:+.2f} deg")

    print("\nthe same cell, sliding across the field:")
    video = tmp / "drift.mp4"
    truth, (cx, cy, a, b) = make_cell(video, n=60, amplitude=0.06, drift=0.6)
    polygon = ellipse_polygon(cx, cy, a * 0.92, b * 0.88)
    seeds, result, metrics = run(video, polygon)
    moved = np.nanmedian(metrics["displacement"][-1])
    check("the displacement is the distance it slid",
          abs(moved - 0.6 * 59) < 2.0, f"{moved:.1f} px against 35.4")
    peak = int(np.argmin(truth))
    check("sliding does not become strain",
          abs(metrics["shortening_pct"][peak] - (1 - truth[peak]) * 100) < 1.2,
          f"{metrics['shortening_pct'][peak]:.2f} %")

    print("\nand turning:")
    video = tmp / "turn.mp4"
    truth, (cx, cy, a, b) = make_cell(video, n=60, amplitude=0.05, turn=8.0)
    polygon = ellipse_polygon(cx, cy, a * 0.92, b * 0.88)
    seeds, result, metrics = run(video, polygon)
    # The frames turn the cell clockwise on screen; the field reports it
    # as a positive angle, counter-clockwise being negative there.
    check("the rotation is read off the field",
          abs(metrics["rotation_median"][-1] - 8.0) < 1.5,
          f"{metrics['rotation_median'][-1]:+.2f} deg against +8")
    check("turning does not become strain",
          abs(metrics["areal_strain_median"][-1]) < 0.02,
          f"{metrics['areal_strain_median'][-1]:+.4f}")

    print("\nwhat comes out:")
    video = tmp / "table.mp4"
    truth, (cx, cy, a, b) = make_cell(video, n=40, amplitude=0.07)
    polygon = ellipse_polygon(cx, cy, a * 0.92, b * 0.88)
    seeds, result, metrics = run(video, polygon)
    frames = dt.frame_table(result, metrics)
    check("the frame table has one row per frame", len(frames) == 40,
          f"{len(frames)} rows, {len(frames.columns)} columns")
    check("it carries the field's own quantities",
          {"speed_median_px_per_s", "areal_strain_median", "shortening_pct",
           "rotation_deg_median", "points_measured"} <= set(frames.columns))
    points = dt.point_table(result, metrics)
    check("the point table is every point on every frame",
          len(points) == 40 * len(seeds), f"{len(points):,} rows")
    scaled = dt.field_metrics(result, um_per_px=0.25, axis=(1.0, 0.0))
    check("microns scale the lengths and not the strains",
          abs(np.nanmedian(scaled["displacement"][-1])
              - 0.25 * np.nanmedian(metrics["displacement"][-1])) < 1e-6
          and abs(scaled["areal_strain_median"][-1]
                  - metrics["areal_strain_median"][-1]) < 1e-12)

    print("\nthe drawings:")
    shot = cv2.VideoCapture(str(video)).read()[1]
    for mode in ("speed", "strain", "plain"):
        painted = dt.overlay_frame(shot, result, metrics, 20, mode=mode,
                                   scale_um_per_px=0.25)
        differs = float(np.mean(np.abs(painted.astype(float)
                                       - shot.astype(float))))
        check(f"the {mode} overlay draws on the frame",
              painted.shape == shot.shape and differs > 0.5,
              f"mean change {differs:.1f}")
    out = tmp / "overlay.mp4"
    made = dt.write_overlay_video(video, result, metrics, out, mode="strain",
                                  scale_um_per_px=0.25)
    info = cv2.VideoCapture(str(out))
    count = int(info.get(cv2.CAP_PROP_FRAME_COUNT))
    info.release()
    check("the overlay video has every tracked frame",
          made["frames"] == 40 and abs(count - 40) <= 1,
          f"{made['frames']} written, {count} in the file")

    print("\nseeding:")
    grey = dt.prepare(shot)
    few = dt.seed_grid(grey, polygon=polygon, spacing=30.0)
    many = dt.seed_grid(grey, polygon=polygon, spacing=9.0)
    check("a smaller spacing gives more points", len(many) > 2 * len(few),
          f"{len(few)} at 30 px, {len(many)} at 9 px")
    inside = cv2.pointPolygonTest
    ok = all(inside(polygon.astype(np.float32), (float(x), float(y)), False)
             >= 0 for x, y in many)
    check("every seed is on the cell", ok)
    box = dt.seed_grid(grey, box=(100, 120, 380, 240), spacing=20.0)
    check("a box works when there is no outline", len(box) > 30,
          f"{len(box)} points")

    print("\ndense tracking failures:", len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
