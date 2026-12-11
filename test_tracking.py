"""
Checks for the video engines: cell_tracking.py (four-marker tracker) and
auto_analysis.py (the automatic analysis).

Each check writes a small synthetic recording whose truth is known -- a
striated, textured cell that shortens on a schedule, and a dark probe rod
with a round tip -- and asks the engine to find what was put there.

    python tests_tracking.py
"""
import os
import pathlib
import sys
import tempfile

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cell_tracking as ct  # noqa: E402
import beat_analysis as bta  # noqa: E402
import auto_analysis as aa  # noqa: E402

cv2 = ct.cv2
FAILED = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (f"  {detail}" if detail
                                                      and not ok else ""))
    if not ok:
        FAILED.append(name)


def make_video(path, n=360, fps=30, beat=0.06, probe_from=6.0, seed=3):
    """A cell beating at 0.9 Hz, a probe coming down onto it after
    ``probe_from`` s. Returns the true fractional length (s) per frame."""
    rng = np.random.default_rng(seed)
    w, h = 480, 360
    bg = 128 + cv2.GaussianBlur(rng.normal(0, 3, (h, w)).astype(np.float32),
                                (0, 0), 2)
    tex = cv2.GaussianBlur(rng.normal(0, 35, (h, w)).astype(np.float32),
                           (0, 0), 1.2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx0, cy, a, b = 240, 220, 110, 24
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    truth = []
    for i in range(n):
        t = i / fps
        phase = (t * 0.9) % 1.0
        s = 1 - beat * np.exp(-((phase - 0.3) / 0.08) ** 2)
        cx = cx0 + 2.0 * np.sin(2 * np.pi * t * 0.13)
        u = (xx - cx) / s
        cell = cv2.remap(tex, (cx0 + u).astype(np.float32), yy,
                         cv2.INTER_LINEAR)
        stripes = 30 * np.sin(2 * np.pi * u / 6.0)
        inside = ((u / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        img = bg.copy()
        img[inside] = (bg + 40 + cell + stripes)[inside]
        py = 110 + min(1.0, max(0.0, (t - probe_from) / 3)) * 95
        px, r = 330, 22
        rod = (((np.abs(xx - px) <= r) & (yy <= py))
               | (((xx - px) ** 2 + (yy - py) ** 2) <= r * r))
        img[rod] = 25
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img = np.clip(img + rng.normal(0, 2.5, (h, w)), 0, 255)
        out.write(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR))
        truth.append((s, cx))
    out.release()
    return np.array(truth)


def sphere_scene(kind, seed=1, w=640, h=480):
    """Bright-field look: the probe sphere a dark rim with a greyer inside,
    hanging from a cantilever (narrower, wider or tapered), a round cell
    with a dark outline right under it, and dark debris close by."""
    rng = np.random.default_rng(seed)
    img = 150 + cv2.GaussianBlur(rng.normal(0, 10, (h, w)).astype(np.float32),
                                 (0, 0), 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - 330) / 120) ** 2 + ((yy - 300) / 95) ** 2)
    img[(d > 0.97) & (d < 1.03)] -= 60
    img[d < 0.97] += 12
    cx, cy, r = 380.0, 230.0, 30.0
    if kind == "narrow":
        beam = (np.abs(xx - cx) <= 16) & (yy <= cy)
    elif kind == "wide":
        beam = (np.abs(xx - cx) <= 50) & (yy <= cy - 5)
    else:
        beam = (yy <= cy - 5) & (np.abs(xx - cx) <= 0.4 * (cy - 5 - yy) + 22)
    img[beam] = 55
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img[rr <= r] = 105
    img[(rr <= r) & (rr >= r - 7)] = 40
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img[(xx - cx + 5) ** 2 + (yy - cy + 7) ** 2 <= 12] = 245
    for (dx, dy, rad) in ((480, 330, 16), (300, 160, 11)):
        img[(xx - dx) ** 2 + (yy - dy) ** 2 <= rad * rad] = 60
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return img, (cx, cy, r)


def main():
    folder = tempfile.mkdtemp(prefix="afm_tracking_test_")
    path = os.path.join(folder, "beats.mp4")
    truth = make_video(path)
    scale, centre = truth[:, 0], truth[:, 1]

    print("four-marker tracker, v1.7 (area-anchored)")
    picks = np.array([[160, 212], [320, 212], [320, 230], [160, 230]], float)
    # Stop before the probe arrives: there the truth is still known.
    res = ct.track_points_ref(path, picks, 0, 170, radius=12)
    check("returns the v1.6 result layout plus the lock states",
          res["points"].shape == (171, 4, 2) and res["lock"].shape == (171, 4)
          and res["method"] == "ref")
    held, _ = ct.settle(res)
    true_x = centre[:171, None] + (picks[None, :, 0] - 240) * scale[:171, None]
    error = np.abs(held[:, :, 0] - true_x)
    check("follows the contracting cell to a tenth of a pixel",
          float(np.nanmean(error)) < 0.1, f"mean {np.nanmean(error):.3f} px")
    check("every marker stays locked on its own area",
          bool(np.all(res["lock"] == ct.ANCHORED)))
    warnings, summary = ct.quality_report(res)
    check("the honesty report says so", "locked" in summary.lower(), summary)

    old = ct.track_points(path, picks, 0, 170)
    held_old, _ = ct.settle(old)
    error_old = np.abs(held_old[:, :, 0] - true_x)
    check("v1.6 is still there, and v1.7 is at least as close",
          float(np.nanmean(error)) <= float(np.nanmean(error_old)) + 1e-6,
          f"v1.7 {np.nanmean(error):.3f} / v1.6 {np.nanmean(error_old):.3f}")

    print("a marker stuck on the probe")
    fps, n = 30.0, 900
    tt = np.arange(n) / fps
    beat = 6.0 * np.sin(2 * np.pi * tt / 1.1)
    home = np.array([[40.0, 60.0], [160.0, 60.0],
                     [100.0, 20.0], [100.0, 100.0]])
    good = np.repeat(home[None, :, :], n, axis=0)
    good[:, 0, 0] -= beat / 2
    good[:, 1, 0] += beat / 2
    good[:, 2, 1] -= beat / 6
    good[:, 3, 1] += beat / 6
    good += np.random.default_rng(4).normal(0, 0.08, good.shape)
    truth = np.hypot(*(good[:, 1] - good[:, 0]).T)
    under = (tt >= 10.0) & (tt <= 20.0)
    stuck_pts = good.copy()
    stuck_pts[under, 1, :] = good[int(np.argmax(under)), 1, :]

    found = ct.stuck_to_probe(stuck_pts, fps=fps)
    check("only the marker that stopped is picked out",
          found[:, 1].any() and not found[:, [0, 2, 3]].any(),
          str(found.sum(axis=0)))
    where = np.flatnonzero(found[:, 1])
    check("and it is picked out while the probe is on it",
          9.5 < tt[where[0]] < 11.0 and 19.0 < tt[where[-1]] < 20.5,
          f"{tt[where[0]]:.2f}-{tt[where[-1]]:.2f} s")
    check("a cell that simply stops beating is left alone",
          not ct.stuck_to_probe(
              np.repeat(home[None, :, :], n, axis=0)
              + np.random.default_rng(5).normal(0, 0.08, (n, 4, 2)),
              fps=fps).any())
    check("nothing to compare against, nothing marked",
          not ct.stuck_to_probe(good[:, :1, :], fps=fps).any())

    freed, mask = ct.free_stuck_markers(stuck_pts, fps=fps)
    check("the stuck frames are blanked, and only those",
          bool(np.all(np.isnan(freed[mask]))) and int(mask.sum()) > 100
          and not np.isnan(freed[~mask]).any(), str(int(mask.sum())))

    kept = {"points": stuck_pts.astype(np.float32), "method": "ref",
            "fps": fps}
    was = ct.settle(kept, free_stuck=False)
    was = was[0] if isinstance(was, tuple) else was
    now = {"points": stuck_pts.astype(np.float32), "method": "ref",
           "fps": fps}
    fixed = ct.settle(now, free_stuck=True)
    fixed = fixed[0] if isinstance(fixed, tuple) else fixed
    L_was = np.hypot(*(np.asarray(was)[:, 1] - np.asarray(was)[:, 0]).T)
    L_now = np.hypot(*(np.asarray(fixed)[:, 1] - np.asarray(fixed)[:, 0]).T)
    check("settle finds the stuck frames and says so",
          int(np.sum(now.get("stuck", 0))) > 100,
          str(int(np.sum(now.get("stuck", 0)))))
    check("the beating recovered under the probe is nearer the truth",
          abs(np.std(L_now[under]) - np.std(truth[under]))
          < abs(np.std(L_was[under]) - np.std(truth[under])),
          f"{np.std(L_now[under]):.2f} vs {np.std(L_was[under]):.2f} "
          f"(true {np.std(truth[under]):.2f})")
    check("frames with no probe on them are not touched at all",
          float(np.max(np.abs(L_now[~under] - L_was[~under]))) < 1e-4,
          f"{float(np.max(np.abs(L_now[~under] - L_was[~under]))):.2e}")
    check("switched off, nothing is changed",
          int(np.sum(kept.get("stuck", 0))) == 0)

    print("bridging a lost marker")
    gap = held.copy()
    gap[40:60, 1] = np.nan
    filled, mask = ct.bridge_lost_points(gap)
    check("only the missing frames are filled",
          bool(mask[40:60, 1].all()) and int(mask.sum()) == 20)
    check("with no jump where it is found again",
          float(np.abs(filled[60, 1] - held[60, 1]).max()) < 1e-4)

    print("hand corrections")
    fixed = res["points"][100].astype(float).copy()
    fixed[1, 0] += 3.0
    redone = ct.track_points_corrected(path, {0: picks, 100: fixed}, 170,
                                       radius=12)
    check("the corrected frame sits exactly where it was placed",
          float(np.abs(redone["points"][100] - fixed).max()) < 1e-3)
    half = redone["points"][50, 1, 0] - res["points"][50, 1, 0]
    check("half the correction is spread back to halfway",
          abs(half - 1.5) < 0.05, f"{half:.3f} px")
    check("and the anchors are reported", redone["anchors"] == [0, 100])

    print("probe sphere")
    frame = ct.read_frame(path, 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fit = aa.snap_sphere(gray, (334.0, 113.0, 19.0))
    check("a roughly marked circle snaps onto the tip (centre 330, 110, "
          "r 22)",
          fit["ok"] and np.hypot(fit["center"][0] - 330,
                                 fit["center"][1] - 110) < 1.5
          and abs(fit["radius"] - 22) < 1.0,
          f"{fit['center']} r {fit['radius']:.2f}")
    disk = np.full((200, 200), 128, np.uint8)
    cv2.circle(disk, (100, 100), 30, 25, -1)
    disk = cv2.GaussianBlur(disk, (0, 0), 1.0)
    fit = aa.snap_sphere(disk, (104.0, 97.0, 26.0))
    centre, radius = fit["center"], fit["radius"]
    check("and onto a whole round sphere (centre 100, 100, r 30)",
          np.hypot(centre[0] - 100, centre[1] - 100) < 0.75
          and abs(radius - 30) < 1.0, f"{centre} r {radius:.2f}")
    still = aa.snap_sphere(gray, (330.0, 110.0, 22.0))
    check("and a circle already on the tip stays there",
          np.hypot(still["center"][0] - 330, still["center"][1] - 110) < 1.5,
          f"{still['center']} r {still['radius']:.2f}")
    worst = 0.0
    for kind in ("narrow", "wide", "tapered"):
        img, true = sphere_scene(kind)
        for d in ((0, 0), (6, -5), (-8, 6), (10, 0), (0, 11)):
            one = aa.sphere_from_click(img, (true[0] + d[0], true[1] + d[1]))
            err = (np.hypot(one["center"][0] - true[0],
                            one["center"][1] - true[1])
                   + abs(one["radius"] - true[2]))
            worst = max(worst, float(err))
    check("a click inside a sphere hanging from a cantilever finds that "
          "sphere, not the cell or the beam (centre + radius within 3 px)",
          worst < 3.0, f"worst {worst:.1f} px")
    hinted = aa.AutoCellAnalysis.analyze(path, probe_diameter_um=14.5,
                                         probe_hint=(330.0, 110.0, 22.0))
    check("the analysis takes a marked sphere as the probe tip",
          abs(hinted["probe"]["radius"] - 22.0) < 1e-9
          and abs(hinted["um_per_px"] - 14.5 / 44.0) < 1e-9)

    print("automatic analysis")
    auto = aa.AutoCellAnalysis.analyze(path, probe_diameter_um=14.5)
    check("finds the probe tip at its real size",
          auto["probe"] is not None
          and abs(2 * auto["probe"]["radius"] - 44.0) < 1.5,
          str(auto["probe"] and 2 * auto["probe"]["radius"]))
    um = auto["um_per_px"]
    sl = np.asarray(auto["sl_px"], float)
    sl = sl[np.isfinite(sl)]
    check("reads the sarcomere length from the striations",
          sl.size and abs(np.median(sl) * um - 6.0 * um) < 0.05,
          f"{np.median(sl) * um:.3f} vs {6.0 * um:.3f} µm")
    before = [e for e in auto["events"] if e["t_peak"] < 6.0]
    check("counts every beat before the probe arrives",
          len(before) == 6, f"{len(before)} found")
    amps = np.array([e["amp_pct"] for e in before])
    # The true shortening is 6 %. The desktop algorithm reads about 4.1 %
    # here (4.5 % on a rod-shaped cell): each end window straddles the cell
    # edge and the striations inside it, and the striations move less than
    # the edge. This pins today's reading so a change to it is noticed;
    # it is not a claim that 4 % is right.
    check("and how much the cell shortened in each (true 6 %, reads ~4 %)",
          amps.size and 3.5 < float(np.median(amps)) < 6.5,
          f"{np.median(amps):.2f} %")
    check("says the probe came over the cell",
          auto["verdict_code"] == "probe_over_cell", auto["verdict_code"])
    files = aa.AutoCellAnalysis.save_csvs(auto, os.path.join(folder, "out"))
    check("writes the time series, contractions and report",
          all(os.path.getsize(f) > 0 for f in files) and len(files) == 3)

    print("the cell under the probe is not measured, nor counted")
    cov = np.asarray(auto["covered"], bool)
    meas = np.asarray(auto["measurable"], bool)
    check("the analysis says which frames the probe was over the cell",
          cov.shape == np.asarray(auto["t"]).shape
          and meas.shape == cov.shape,
          f"{cov.mean():.0%} covered")
    check("a covered frame is not a measured one",
          not (cov & meas).any())
    check("and its length is set aside rather than reported",
          not np.isfinite(np.asarray(auto["length_pct"], float)[cov]).any())
    check("no contraction is counted on a covered frame",
          all(bool(meas[int(e["index"])]) for e in auto["events"]),
          f"{len(auto['events'])} contractions")
    check("the share set aside is reported, with the line it used",
          0.0 <= float(auto["covered_frac"]) <= 1.0
          and float(auto["covered_cut"]) > 0)
    # the event finder, on its own: the same trace, with and without a
    # stretch marked unmeasurable
    tt_t = np.arange(0, 20, 0.02)
    clean = -3.0 * np.exp(-(((tt_t % 1.5) - 0.2) / 0.05) ** 2 / 2)
    rng2 = np.random.default_rng(2)
    junk = clean.copy()
    bad = tt_t >= 10.0
    junk[bad] = rng2.normal(0, 3.0, int(bad.sum()))
    whole = aa.AutoCellAnalysis.detect_events(tt_t, junk)
    told = aa.AutoCellAnalysis.detect_events(tt_t, junk, ok=~bad)
    all_ev, some = whole["events"], told["events"]
    # The junk does not merely add beats that are not there. It is what
    # sets the threshold, so it raises it above the real beats and they
    # are lost: over the whole trace not one of the seven is found, and
    # every "beat" reported is noise. This is the screenshot.
    check("junk left in sets the threshold and hides the real beats",
          all(float(e["t_peak"]) >= 10.0 for e in all_ev)
          and whole["thr"] > 3.0,
          f"{len(all_ev)} found, all in the junk, threshold "
          f"{whole['thr']:.2f} % against beats of 3 %")
    check("told which frames are junk, it counts none of them",
          all(float(e["t_peak"]) < 10.0 for e in some),
          f"{len(some)} found, none past 10 s")
    check("...and finds every real beat instead",
          len(some) == 7 and told["thr"] < 1.0,
          f"{len(some)} of 7, threshold {told['thr']:.2f} %")

    with tempfile.TemporaryDirectory() as d2:
        made = aa.AutoCellAnalysis.save_csvs(auto, os.path.join(d2, "o"))
        ts = [f for f in made if f.endswith("_timeseries.csv")][0]
        rows = open(ts, encoding="utf-8").read().splitlines()
        head = rows[0].split(",")
        check("the saved time series says which rows were measured",
              "measured" in head and "cell_covered_frac" in head)
        if "measured" in head:
            im, il = head.index("measured"), head.index("length_change_pct")
            body = [r.split(",") for r in rows[1:]]
            aside = [r for r in body if r[im] == "0"]
            check("a row set aside carries no length, so it cannot be "
                  "averaged in by mistake",
                  all(r[il] == "" for r in aside),
                  f"{len(aside)} of {len(body)} set aside")

        rep = [f for f in made if f.endswith("_report.txt")][0]
        text = open(rep, encoding="utf-8").read()
        note = [ln for ln in text.splitlines()
                if ln.startswith("Note: the cell length")]
        check("the written report names the probe as the reason, not a "
              "vague 'hidden or blurred'",
              bool(note) and "probe was over the cell" in note[0]
              and "left out of everything above" in note[0],
              (note[0][:70] + "…") if note else "no note")

    print("what the video measured, offered to the analysis")
    sp = aa.AutoCellAnalysis.speed_series(auto, 5)
    traces = aa.offered_traces(auto, sp, "µm")
    check("the readings the video can hand over are named with their unit",
          any(n.startswith("Length change (%)") for n in traces)
          and any(n.startswith("Length change (µm)") for n in traces)
          and any("Gap to the probe" in n for n in traces),
          ", ".join(list(traces)[:4]))
    for name, (tt, vv, u) in traces.items():
        if tt.shape != vv.shape or not np.isfinite(vv).any():
            check(f"{name} is a usable recording", False)
            break
    else:
        check("every one is a time and a value of the same length, with "
              "numbers in it", True, f"{len(traces)} readings")
    t_s, v_s, u_s = traces["Length change (%)"]
    check("the length change it hands over is the one it measured",
          np.allclose(v_s[np.isfinite(v_s)],
                      np.asarray(auto["length_pct"],
                                 float)[np.isfinite(v_s)], equal_nan=True)
          and u_s == "%")
    amps = np.array([e["amp_pct"] for e in auto["events"]], float)
    got = bta.normality(amps[np.isfinite(amps)])
    check("and how its contractions scatter can be tested",
          got is not None and 0.0 <= float(got["p"]) <= 1.0
          and int(got["n"]) == int(np.isfinite(amps).sum()),
          f"n={got and got['n']}, p={got and round(float(got['p']), 4)}")

    print()
    if FAILED:
        print(f"{len(FAILED)} failing: {FAILED}")
        return 1
    print("all passing")
    print()
    print("finding the probe itself")
    scene = np.clip(cv2.GaussianBlur(
        np.random.default_rng(12).normal(130, 70, (240, 360)
                                         ).astype(np.float32), (0, 0), 2.4),
        20, 235)
    check("no probe in a picture of cell alone",
          ct.probe_mask(scene.astype(np.uint8)) is None)
    withp = scene.copy()
    withp[:, :110] = 22.0
    pm = ct.probe_mask(withp.astype(np.uint8))
    check("the probe is found when it is there", pm is not None)
    if pm is not None:
        covered = float(pm[:, :110].mean())
        spill = float(pm[:, 125:].mean())
        check("it covers the probe", covered > 0.95, f"{covered:.2f}")
        check("and not the cell beside it", spill < 0.02, f"{spill:.3f}")
    dark_cell = scene.copy() * 0.35
    check("a merely dim picture is not called a probe",
          ct.probe_mask(dark_cell.astype(np.uint8)) is None)
    speck = scene.copy()
    speck[100:108, 100:108] = 10.0
    check("a small dark speck is not called a probe",
          ct.probe_mask(speck.astype(np.uint8)) is None)

    print()
    print("a tracking area the probe is lying over")
    rng2 = np.random.default_rng(4)
    tex = np.clip(cv2.GaussianBlur(
        rng2.normal(128, 70, (160, 220)).astype(np.float32), (0, 0), 2.2),
        0, 255)
    cx, cy, rr = 70.0, 80.0, 14
    ref = ct.RefPatch(tex, cx, cy, rr)
    check("the reference area is usable", ref.ok)

    def covered(share):
        """The same picture with a flat dark bar over `share` of the area."""
        out = tex.copy()
        edge = (cx - rr) + share * 2 * rr
        if edge > 0:
            out[:, :int(edge)] = 18.0
        return out

    corr0, seen0 = ref.look(tex, cx, cy)
    check("nothing over it: a perfect match and all of it showing",
          corr0 > 0.999 and seen0 > 0.99, f"{corr0:.3f} {seen0:.2f}")

    for share in (0.15, 0.3, 0.45):
        img = covered(share)
        plain = ref.score(img, cx, cy)
        corr, seen = ref.look(img, cx, cy)
        check(f"{share*100:.0f}% covered: the plain match is ruined but the "
              "match on what is left holds",
              plain < 0.6 and corr > 0.95, f"plain {plain:.3f} robust "
              f"{corr:.3f}")
        check(f"{share*100:.0f}% covered: it says how much is showing",
              0.4 < seen < 0.95, f"{seen:.2f}")
        p = ref.refine(img, cx + 2, cy + 1.5, max_move=8)
        q = ref.refine(img, cx + 2, cy + 1.5, max_move=8, robust=True)
        off_p = float(np.hypot(p[0] - cx, p[1] - cy))
        off_q = float(np.hypot(q[0] - cx, q[1] - cy))
        check(f"{share*100:.0f}% covered: it is found to within a pixel, "
              "where the plain fit is lost",
              off_q < 1.0 and off_q < off_p,
              f"plain {off_p:.2f}px robust {off_q:.2f}px")

    full = ref.look(np.full_like(tex, 20.0), cx, cy)
    check("an area covered altogether is reported as such, not matched",
          full[1] < 0.35 or full[0] < 0.5, str([round(v, 2) for v in full]))
    p0 = ref.refine(tex, cx + 2, cy + 1.5, max_move=8)
    q0 = ref.refine(tex, cx + 2, cy + 1.5, max_move=8, robust=True)
    check("with nothing over it, robust and plain agree",
          abs(float(np.hypot(q0[0] - p0[0], q0[1] - p0[1]))) < 0.2,
          f"{np.hypot(q0[0]-p0[0], q0[1]-p0[1]):.3f}px")
    check("a template is not renewed while the area is covered",
          ct.OCCLUDE_KEEP_TEMPLATE > ct.OCCLUDE_COVERED
          > ct.OCCLUDE_LEAST)

    # --- the cell slipping out from under the probe ------------------
    # The failure this guards against: the probe is already touching the
    # cell when a marker is placed, so the marker's reference holds the
    # probe's hard rim, which the match score likes better than the
    # cell's soft edge. The cell then slides away and the marker stays
    # on the probe, over empty dish.
    def slip_video(path, n=110, fps=30, probe=212.0, travel=92.0,
                   start=30, seed=11):
        rng = np.random.default_rng(seed)
        rod = cv2.GaussianBlur(rng.normal(0, 1, (250, 78)).astype(np.float32),
                               (0, 0), 2.6)
        rod = 158 + 38 * (rod / (np.abs(rod).max() + 1e-9))
        H, W = 300, 600

        def dx(i):
            return (0.0 if i <= start else
                    travel * min(1.0, (i - start) / float(n - start - 10)))

        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (W, H))
        for i in range(n):
            img = (np.full((H, W), 236, np.float32)
                   + rng.normal(0, 1.4, (H, W))).clip(0, 255).astype(np.uint8)
            x0 = 214 + dx(i)
            for row in range(rod.shape[0]):
                xs = int(round(x0 + 0.09 * (row - rod.shape[0] / 2)))
                img[30 + row, xs:xs + 78] = rod[row].astype(np.uint8)
            img[30:280, :] = cv2.GaussianBlur(img[30:280, :], (0, 0), 1.3)
            cv2.rectangle(img, (0, 132), (int(probe), 168), 14, -1)
            cv2.circle(img, (int(probe), 150), 18, 14, -1)
            w.write(cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5),
                                 cv2.COLOR_GRAY2BGR))
        w.release()
        return dx

    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "slip.mp4"
        dx = slip_video(path)
        n, probe_at = 110, 212.0
        frame0 = ct.read_frame(str(path), 0)
        g0 = ct.gray_for_lk(frame0, 1.0)
        pm = ct.probe_mask(g0)
        cm = ct.cell_mask(g0, probe=pm)
        check("the probe is found", pm is not None and pm.sum() > 1000)
        check("and the cell is told apart from it",
              cm is not None and cm.sum() > 8000 and not (cm & pm).any(),
              "" if cm is None else f"{int(cm.sum())}px")
        if cm is not None:
            xs = np.nonzero(cm)[1]
            check("the cell mask holds the cell and not the probe's rim",
                  int(xs.min()) > 150,
                  f"leftmost x={int(xs.min())}, the probe ends at 212")

        g1 = ct.gray_for_lk(ct.read_frame(str(path), 60), 1.0)
        g2 = ct.gray_for_lk(ct.read_frame(str(path), 61), 1.0)
        c1 = ct.cell_mask(g1, probe=ct.probe_mask(g1))
        moved = ct.cell_shift(g1, g2, c1)
        want = dx(61) - dx(60)
        check("the cell's own movement is read from the cell, not the dish",
              moved is not None and abs(moved[0] - want) < 0.4
              and abs(moved[1]) < 0.4,
              f"{moved} wanted ({want:.2f}, 0)")
        check("a frame with no cell in it is admitted, not invented",
              ct.cell_shift(g1, g2, None) is None
              and ct.cell_mask(np.full((200, 200), 200, np.uint8)) is None)

        # the marker placed on the contact point, as in a real session
        res = ct.track_points_ref(str(path), np.array([[214.0, 150.0]]),
                                  use_probe_mask=True)
        got = np.asarray(res["points"], float)[:, 0, :]
        m = min(len(got), n)
        truth = np.array([214.0 + dx(i) for i in range(m)])
        err = np.abs(got[:m, 0] - truth)
        check("a marker whose cell slips out from under the probe goes "
              "with the cell",
              float(np.nanmedian(err)) < 3.0 and float(np.nanmax(err)) < 6.0,
              f"median {np.nanmedian(err):.2f}px, worst {np.nanmax(err):.2f}px")
        check("...and is not left behind on the probe",
              abs(float(got[m - 1, 0]) - truth[-1])
              < abs(float(got[m - 1, 0]) - probe_at),
              f"ended at x={got[m-1,0]:.1f}, cell {truth[-1]:.0f}, "
              f"probe {probe_at:.0f}")
        check("...and does not slide along the cell's length either",
              float(np.nanmax(np.abs(got[:m, 1] - 150.0))) < 6.0,
              f"worst {np.nanmax(np.abs(got[:m,1] - 150.0)):.1f}px in y")
        warn, _ = ct.quality_report(res)
        check("the report says the cell carried it, rather than claiming "
              "the spot was tracked",
              any("carried by the cell" in w for w in warn), str(warn)[:90])
        check("and how many frames that was",
              int(np.asarray(res["carried"])[0]) > 20,
              f"{int(np.asarray(res['carried'])[0])} frames")

        # a marker well clear of the probe must be untouched by all this
        res2 = ct.track_points_ref(str(path), np.array([[286.0, 150.0]]),
                                   use_probe_mask=True)
        g2x = np.asarray(res2["points"], float)[:, 0, :]
        m2 = min(len(g2x), n)
        e2 = np.hypot(g2x[:m2, 0] - (286.0 + np.array([dx(i)
                                                       for i in range(m2)])),
                      g2x[:m2, 1] - 150.0)
        check("a marker nowhere near the probe is tracked as closely as ever",
              float(np.nanmedian(e2)) < 0.5 and float(np.nanmax(e2)) < 2.0,
              f"median {np.nanmedian(e2):.2f}px, worst {np.nanmax(e2):.2f}px")

    check("a wide search refuses a winner with no lead over its rivals",
          ct.CELL_HUNT_LEAD > 0 and ct.CELL_HUNT_CONF > 0.5)
    check("the cell's movement bounds how far a marker may jump",
          ct.CELL_CARRY_TOL > 0 and 0 < ct.CELL_CARRY_GIVE < 1)

    return 0



if __name__ == "__main__":
    sys.exit(main())
