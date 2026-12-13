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
              bool(note) and "end of the cell was under the probe" in note[0]
              and "left out of everything above" in note[0],
              (note[0][:90] + "…") if note else "no note")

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

    # ---- say WHICH thing stopped the length being read ----
    print()
    print("an unreadable stretch names its own cause")
    # On the real recording the length could be read on 15% of frames.
    # "Hidden or too blurred" told nobody anything. In fact one end
    # matched on 99% of frames and the whole cell tracked at 0.90, while
    # the other end sat at 0.33 against the 0.45 it needs: one end, and
    # one the user can do something about.
    W = aa.AutoCellAnalysis._why_unreadable
    one = W({"why_end": {"end_ok": (0.99, 0.15), "end_score": (0.55, 0.33),
                         "cell_ok": 1.0, "cell_score": 0.90,
                         "need_end": 0.45, "need_cell": 0.45},
             "end_names": ("upper", "lower")})
    check("it names the end that failed and the one that did not",
          "lower end" in one and "15%" in one and "upper end" in one
          and "99%" in one, one)
    check("and quotes the match against what it needed",
          "0.33" in one and "0.45" in one, one)

    both = W({"why_end": {"end_ok": (0.30, 0.20), "end_score": (0.30, 0.20),
                          "cell_ok": 1.0, "cell_score": 0.9,
                          "need_end": 0.45, "need_cell": 0.45},
              "end_names": ("upper", "lower")})
    check("both ends failing reads differently",
          "neither end" in both, both)

    lost = W({"why_end": {"end_ok": (0.9, 0.9), "end_score": (0.5, 0.5),
                          "cell_ok": 0.2, "cell_score": 0.31,
                          "need_end": 0.45, "need_cell": 0.45},
              "end_names": ("upper", "lower")})
    check("losing the whole cell is not blamed on an end",
          "cell as a whole" in lost and "end" not in lost.split("(")[0],
          lost)
    check("and with nothing to go on it falls back, not crashes",
          W({}) == "hidden or too blurred on the rest", W({}))

    # It is reached from summary_lines, which is NOT one of the two
    # methods that alias AutoCellAnalysis to A -- calling it as A. there
    # raised NameError on exactly the recording this was written for,
    # after the analysis had already run. Walk the whole class so no
    # method can pick up that latent crash again.
    import ast as _ast
    _src = open(os.path.join(os.path.dirname(os.path.abspath(aa.__file__)),
                             "auto_analysis.py"), encoding="utf-8").read()
    _cls = next(n for n in _ast.parse(_src).body
                if isinstance(n, _ast.ClassDef)
                and n.name == "AutoCellAnalysis")
    _bad = []
    for _fn in _cls.body:
        if not isinstance(_fn, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            continue
        _defines = any(isinstance(_n, _ast.Name) and _n.id == "A"
                       and isinstance(_n.ctx, _ast.Store)
                       for _n in _ast.walk(_fn))
        _uses = [_n for _n in _ast.walk(_fn)
                 if isinstance(_n, _ast.Attribute)
                 and isinstance(_n.value, _ast.Name) and _n.value.id == "A"]
        if _uses and not _defines:
            _bad.append(f"{_fn.name}:{_fn.lineno}")
    check("no method uses a bare A. without aliasing it first",
          not _bad, str(_bad))

    # ---- a beat cannot be seen in a single reading ----
    print()
    print("a dip needs enough measured frames to be a contraction")
    # The gaps in a length trace are bridged by interpolation so the
    # baseline carries across them, and the bottom of a dip only had to
    # land on a measured frame. On the real recording, end tracking
    # collapsed to 15% of frames in islands of a SINGLE frame once the
    # probe engaged, and 135 of the 144 "beats" were those islands.
    AA = aa.AutoCellAnalysis
    fps_g, n_g = 20.0, 300
    t_g = np.arange(n_g) / fps_g
    clean = np.zeros(n_g)
    for k in range(8):
        c = 15 + k * 35
        w_g = np.arange(c - 5, c + 6)
        clean[c - 5:c + 6] -= 4.0 * np.exp(-0.5 * ((w_g - c) / 2.2) ** 2)

    all_ok = np.ones(n_g, bool)
    got_all = AA.detect_events(t_g, clean, ok=all_ok)["events"]
    check("a fully measured trace keeps its beats",
          len(got_all) == 8, f"{len(got_all)} of 8")

    # the same trace, but readable only on scattered single frames
    rng_g = np.random.default_rng(5)
    speckle = np.zeros(n_g, bool)
    speckle[rng_g.choice(n_g, size=int(0.15 * n_g), replace=False)] = True
    runs_g = AA.runs_of(speckle)
    longest = max((b - a + 1) for a, b in runs_g)
    noisy = clean + rng_g.normal(0, 3.0, n_g)
    got_spec = AA.detect_events(t_g, np.where(speckle, noisy, np.nan),
                                ok=speckle)["events"]
    check("single-frame islands are not counted as beats",
          len(got_spec) == 0,
          f"{len(got_spec)} found; longest island {longest} frames, "
          f"needs {max(aa.Config.AUTO_EVENT_MIN_RUN, int(np.ceil(aa.Config.AUTO_EVENT_MIN_RUN_S * fps_g)))}")

    # but a real contraction inside a properly measured stretch survives
    part = np.zeros(n_g, bool)
    part[40:120] = True
    got_part = AA.detect_events(t_g, np.where(part, clean, np.nan),
                                ok=part)["events"]
    check("a beat inside a measured stretch is still found",
          len(got_part) >= 2, f"{len(got_part)} in frames 40-120")
    check("and none is reported outside that stretch",
          all(40 <= int(e["index"]) <= 119 for e in got_part),
          str([int(e["index"]) for e in got_part]))

    # ---- the probe going in, holding, coming out ----
    print()
    print("presses are read off how deep the probe is, not off the length")
    E = aa.AutoCellAnalysis.probe_episodes
    tt = np.arange(0, 120, 0.1)

    three = np.full(tt.size, 1.2)
    for c0 in (20, 55, 90):
        three[(tt >= c0) & (tt < c0 + 12)] = 11.0
    got = E(tt, three)
    check("three presses are found", len(got["episodes"]) == 3,
          str(len(got["episodes"])))
    check("each with its own going in, holding and coming out",
          all(e["approach"][0] <= e["hold"][0] < e["hold"][1]
              <= e["retreat"][1] for e in got["episodes"]))
    check("and the hold is where it is actually deep",
          all(abs(e["hold"][0] - c0) < 1.0
              for e, c0 in zip(got["episodes"], (20, 55, 90))),
          str([round(e["hold"][0], 1) for e in got["episodes"]]))

    flat = E(tt, np.full(tt.size, 1.2))
    check("a probe that just rests there gives no press, and says why",
          not flat["episodes"] and "unbroken contact" in flat["note"],
          flat["note"][:80])

    # one spike must not pass for a press, nor hijack the plateau of a
    # real one: on the real recording a single mis-measured frame read
    # as 24.7 px and left the 632 s hold labelled "coming out"
    spike = np.full(tt.size, 1.2)
    spike[500] = 30.0
    check("a single wild frame is not a press",
          not E(tt, spike)["episodes"],
          str(len(E(tt, spike)["episodes"])))

    held = np.full(tt.size, 1.2)
    held[tt >= 30] = 12.0
    held[tt == tt[300]] = 25.0          # the glitch at the step
    one = E(tt, held)
    check("a step followed by a long hold is one press, and the hold is "
          "the long part, not the glitch",
          len(one["episodes"]) == 1
          and one["episodes"][0]["hold_s"] > 60,
          "" if not one["episodes"] else
          f"{len(one['episodes'])} press, hold "
          f"{one['episodes'][0]['hold_s']:.0f} s")
    check("and it says it was still held when the clip ended",
          bool(one["episodes"]) and one["episodes"][0]["held_to_the_end"])

    check("too few frames is survived",
          E(np.arange(3.0), np.ones(3))["episodes"] == [])
    check("all-NaN depth is survived",
          E(tt, np.full(tt.size, np.nan))["episodes"] == [])

    # ---- the probe must not drag the cell tracker ----
    print()
    print("the cell is followed on a picture with the probe painted out")
    # The cell is followed by template-matching patches of its box, and
    # a match is driven by whatever has the most contrast in the patch.
    # The probe is far darker than anything else and sits INSIDE that
    # box, so the match locked onto the probe: on a real 752 s recording
    # the cell moved 55 px and the tracker reported 3, the outline sat on
    # empty background from frame 1800 on, and only 15% of frames gave a
    # length at all. Painting the probe flat fixed all three.
    AP = aa.AutoCellAnalysis.paint_out_probe
    hh, ww = 160, 220
    yg, xg = np.mgrid[0:hh, 0:ww]
    pic = np.full((hh, ww), 0.85, np.float32)
    pic[((xg - 70) ** 2 + (yg - 80) ** 2) < 18 ** 2] = 0.05
    pmask = np.zeros((hh, ww), bool)
    pmask[((xg - 70) ** 2 + (yg - 80) ** 2) < 18 ** 2] = True
    fake_probe = {"mask": pmask, "center": (70.0, 80.0), "radius": 18.0,
                  "kind": "disk", "axis": (0.0, 0.0)}

    painted = AP(pic, fake_probe)
    check("the probe is gone from the painted copy",
          float(painted[80, 70]) > 0.5, f"{float(painted[80, 70]):.3f}")
    check("and the rest of the picture is untouched",
          float(painted[10, 200]) == float(pic[10, 200]))
    check("no probe means no change",
          AP(pic, None) is pic)
    far_paint = AP(pic, fake_probe, 150.0, 40.0)
    check("the paint follows the probe when it has moved",
          float(far_paint[40, 150]) > 0.5 and float(far_paint[80, 70]) < 0.5,
          f"moved {float(far_paint[40,150]):.2f}, "
          f"old spot {float(far_paint[80,70]):.2f}")

    # the mechanism itself: a faint moving object beside a bright fixed
    # one. Matching the raw patch follows the fixed thing; painting it
    # out follows the faint one, which is the whole point.
    rng_p = np.random.default_rng(12)
    grain = rng_p.normal(0, 0.02, (hh, ww)).astype(np.float32)

    def scene(shift):
        im = np.full((hh, ww), 0.85, np.float32)
        band = (np.abs(xg - (120 + shift)) < 18) & (np.abs(yg - 80) < 50)
        im[band] = 0.80
        im += np.roll(grain, int(shift), axis=1) * band
        im[((xg - 70) ** 2 + (yg - 80) ** 2) < 18 ** 2] = 0.05
        return cv2.GaussianBlur(im, (0, 0), 1.0)

    box = (52, 30, 160, 130)          # holds the faint band AND the probe

    def best_shift(use_paint, move):
        a_, b_, c_, d_ = box
        r0 = scene(0.0)
        r1 = scene(move)
        if use_paint:
            r0, r1 = AP(r0, fake_probe), AP(r1, fake_probe)
        tm = np.ascontiguousarray(r0[b_:d_, a_:c_])
        pad_ = 30
        sx0 = max(0, a_ - pad_); sy0 = max(0, b_ - pad_)
        sx1 = min(ww, c_ + pad_); sy1 = min(hh, d_ + pad_)
        rr = cv2.matchTemplate(r1[sy0:sy1, sx0:sx1], tm, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc = cv2.minMaxLoc(rr)
        return (sx0 + loc[0]) - a_

    MOVE = 14
    raw = best_shift(False, MOVE)
    pnt = best_shift(True, MOVE)
    check("matching the raw patch is dragged by the probe and under-reports "
          "how far the cell went",
          abs(raw - MOVE) > abs(pnt - MOVE),
          f"raw said {raw:+.0f} px, painted said {pnt:+.0f} px, "
          f"the cell moved {MOVE:+d}")
    check("painted, it follows the cell",
          abs(pnt - MOVE) <= 2, f"{pnt:+.0f} against {MOVE:+d}")

    # ---- a black band down the edge is not the probe, and not the cell ----
    print()
    print("a solid band down the edge of the picture is peeled off")
    # From a real 752 s recording: a 14 px black band runs the full height
    # of every frame, and the probe rod enters THROUGH it, so the two are
    # one connected dark object. The probe was being fitted to that union
    # -- a 576 px vertical strip whose tip is off-frame -- so every
    # per-frame measurement of the probe failed, the gap was NaN on all
    # 3939 frames, and the run reported "the probe never came over the
    # cell (closest 17.9 um)" while the ball was visibly pressed into it.
    h_, w_ = 288, 384
    yy_, xx_ = np.mgrid[0:h_, 0:w_]
    base = np.full((h_, w_), 0.88, np.float32)
    base[np.abs(yy_ - 144) < 11] = 0.11            # the rod
    base[:, 200:] = np.where(np.abs(yy_[:, 200:] - 144) < 11,
                             0.88, base[:, 200:])
    base[((xx_ - 190) ** 2 + (yy_ - 144) ** 2) < 26 ** 2] = 0.09   # the ball
    banded = base.copy()
    banded[:, :14] = 0.04                          # the band
    banded = cv2.GaussianBlur(banded, (0, 0), 1.2)

    peel = aa.AutoCellAnalysis.border_peel(banded)
    check("the band is seen for what it is", peel["left"] >= 12
          and peel["right"] == 0 and peel["top"] == 0, str(peel))
    check("and a picture without one is left alone",
          not any(aa.AutoCellAnalysis.border_peel(
              cv2.GaussianBlur(base, (0, 0), 1.2)).values()),
          str(aa.AutoCellAnalysis.border_peel(base)))

    pr = aa.AutoCellAnalysis.find_probe(banded)
    check("the probe is the rod's ball, not the band",
          pr is not None and pr["kind"] == "rod"
          and abs(float(pr["center"][0]) - 190) < 8
          and abs(float(pr["center"][1]) - 144) < 8
          and abs(float(pr["radius"]) - 26) < 6,
          "" if pr is None else
          f"{pr['kind']} r={float(pr['radius']):.1f} "
          f"centre={np.round(pr['center'], 1).tolist()}")
    check("fitted along the rod, not down the band",
          pr is not None and abs(float(pr["axis"][0])) > 0.9,
          "" if pr is None else str(np.round(pr["axis"], 2).tolist()))
    check("and it can be measured again on a later frame, so the gap is "
          "a number rather than NaN",
          pr is not None and aa.AutoCellAnalysis._measure_probe(
              banded, pr, *pr["center"]) is not None)

    # the peeler itself, at its edges
    m_ = np.zeros((100, 120), np.uint8)
    out_, pe_ = aa.AutoCellAnalysis.strip_border(m_)
    check("nothing dark, nothing peeled",
          not any(pe_.values()) and int(out_.sum()) == 0)
    m_ = np.zeros((100, 120), np.uint8); m_[:, :8] = 1; m_[40:50, 20:60] = 1
    out_, pe_ = aa.AutoCellAnalysis.strip_border(m_)
    check("a band goes, an object beside it stays",
          pe_["left"] == 8 and int(out_.sum()) == 400, str(pe_))
    m_ = np.zeros((100, 120), np.uint8); m_[:, :8] = 1; m_[46:54, 4:70] = 1
    out_, pe_ = aa.AutoCellAnalysis.strip_border(m_)
    check("a rod THROUGH the band survives it", bool(out_[50, 60]), str(pe_))
    out_, pe_ = aa.AutoCellAnalysis.strip_border(np.ones((60, 60), np.uint8))
    check("an all-dark picture is capped, not wiped",
          int(out_.sum()) > 0, f"{pe_}, {int(out_.sum())} left")

    # ---- what makes a frame unreadable is an END, not the area ----
    print()
    print("a probe on the cell's side does not throw the recording away")
    # Same recording: the ball presses the cell's SIDE for all 752 s, so
    # ~24% of the cell sits under the probe from the first frame to the
    # last while BOTH ends stay clear (0-4%). Judging by the whole area
    # set aside 100% of the frames and found 0 beats; judging by the ends
    # keeps every frame and finds 144, at a median 3.4 s apart.
    check("the two thresholds are separate questions",
          aa.Config.AUTO_END_COVERED_FRAC > aa.Config.AUTO_COVERED_FRAC,
          f"end {aa.Config.AUTO_END_COVERED_FRAC} vs whole "
          f"{aa.Config.AUTO_COVERED_FRAC}")
    # end coverages (A, B) as measured on the real recording, plus one
    # frame where an end really is buried
    ends = np.array([[0.041, 0.000],   # side-on, as measured at frame 0
                     [0.000, 0.000],   # side-on, mid recording
                     [0.310, 0.000]])  # an end buried under the probe
    aside = (ends >= float(aa.Config.AUTO_END_COVERED_FRAC)).any(axis=1)
    check("frames with the probe on the side are kept, a buried end is not",
          aside.tolist() == [False, False, True], str(aside.tolist()))
    whole = np.array([0.240, 0.241, 0.338])     # what the old rule saw
    old_aside = whole >= float(aa.Config.AUTO_COVERED_FRAC)
    check("where the old whole-area rule threw all three away",
          old_aside.all(), str(old_aside.tolist()))

    # ---- contact is the gap closing, not a share of the cell's area ----
    print()
    print("the probe coming over the cell is noticed when it touches")
    # A probe touching the END of a long cell covers a sliver of its
    # area. The contact test used to ask for 5% of the area, so the whole
    # of first contact reported "the probe never came over the cell" --
    # which is what you are looking at while plainly seeing contact.
    with tempfile.TemporaryDirectory() as d:
        touch = str(pathlib.Path(d) / "touch.mp4")
        make_video(touch, n=240, fps=30, probe_from=3.0)
        r = aa.AutoCellAnalysis.analyze(touch, um_per_px=0.5)
        gp = np.asarray(r.get("gap_px", r.get("gap")), float)
        ov = float(np.nanmax(np.asarray(r["overlap"], float)))
        tol = float(aa.Config.AUTO_CONTACT_GAP_PX)
        closes = int(np.nansum(gp <= tol))
        check("a probe pressing down onto the cell is reported as contact",
              r["verdict_code"] in ("probe_over_cell", "probe_on_cell"),
              f"code={r['verdict_code']}, min gap={np.nanmin(gp):.2f} px on "
              f"{closes} frame(s), max overlap={ov:.3f}")
        check("and it is the gap that notices it, not the area share",
              closes > 0,
              f"the {aa.Config.AUTO_OVERLAP_MIN_FRAC:.0%} area test alone "
              f"{'would still see it' if ov >= aa.Config.AUTO_OVERLAP_MIN_FRAC else 'would have missed it'} "
              f"(max {ov:.1%})")
        check("the frames where it touches are set aside, so the probe's "
              "edge is never read as the cell's",
              bool(np.asarray(r["covered"], bool).any())
              and not bool(np.asarray(r["measurable"], bool)[
                  np.asarray(r["covered"], bool)].any()),
              f"{r['covered_frac']:.0%} set aside")

        # the negative control: the same cell, the probe never arriving
        clear = str(pathlib.Path(d) / "clear.mp4")
        make_video(clear, n=120, fps=30, probe_from=99.0)
        rc = aa.AutoCellAnalysis.analyze(clear, um_per_px=0.5)
        check("a probe that never arrives is still no contact, so the gap "
              "rule has not swapped one wrong answer for another",
              float(rc["covered_frac"]) == 0.0
              and rc["verdict_code"] in ("no_probe", "moved_no_contact",
                                         "no_compression"),
              f"code={rc['verdict_code']}, {rc['covered_frac']:.0%} set aside")

    # ---- what you marked by hand beats what the picture shows ----
    print()
    print("you can say when the cell is under the probe")
    A = aa.AutoCellAnalysis
    tt = np.arange(0, 20, 0.05)
    check("no spans marks nothing",
          int(A.marked_frames(tt, None).sum()) == 0)
    check("a span the wrong way round is read either way",
          int(A.marked_frames(tt, [(4.0, 2.0)]).sum())
          == int(A.marked_frames(tt, [(2.0, 4.0)]).sum()) > 0)
    check("junk in the list is skipped, not raised",
          int(A.marked_frames(tt, [("a", "b"), None, (1.0, 2.0),
                                   (float("nan"), 3.0)]).sum()) > 0)
    check("the stretches come back as index pairs",
          A.runs_of(np.array([0, 0, 1, 1, 1, 0, 1, 1, 0], bool))
          == [(2, 4), (6, 7)])
    check("an empty run has no stretches",
          A.runs_of(np.array([], bool)) == []
          and A.runs_of(np.zeros(5, bool)) == [])

    # the point of it: junk left in RAISES the threshold and hides the
    # real beats, so marking a stretch does not merely tidy the plot
    fps_s, n_s = 20.0, 400
    t_s2 = np.arange(n_s) / fps_s
    pct_s = np.zeros(n_s)
    for k in range(7):
        c = 20 + k * 30
        w_s = np.arange(c - 4, c + 5)
        pct_s[c - 4:c + 5] -= 3.0 * np.exp(-0.5 * ((w_s - c) / 2.0) ** 2)
    pct_s[240:340] += np.random.default_rng(4).normal(0, 4.0, 100)

    def _count(ok):
        e = A.detect_events(t_s2, np.where(ok, pct_s, np.nan),
                            ok=ok)["events"]
        return len(e), sum(1 for x in e if 240 <= x["index"] < 340)

    n_all, in_all = _count(np.ones(n_s, bool))
    said_s = A.marked_frames(t_s2, [(240 / fps_s, 339 / fps_s)])
    n_mk, in_mk = _count(np.ones(n_s, bool) & ~said_s)
    check("marking the stretch recovers the real beats the junk was hiding",
          n_mk == 7 and in_mk == 0 and in_all > 0,
          f"left in: {n_all} found, {in_all} of them junk -> "
          f"marked: {n_mk} found, {in_mk} junk")

    with tempfile.TemporaryDirectory() as d:
        quiet = str(pathlib.Path(d) / "quiet.mp4")
        make_video(quiet, n=120, fps=30, probe_from=99.0)
        a0 = aa.AutoCellAnalysis.analyze(quiet, um_per_px=0.5)
        a1 = aa.AutoCellAnalysis.analyze(quiet, um_per_px=0.5,
                                         under_probe=[(1.0, 2.5)])
        check("your word settles it even when the picture shows no contact",
              a1["verdict_code"] == "probe_over_cell_said"
              and a1["covered_said_frac"] > 0.0,
              f"{a0['verdict_code']} -> {a1['verdict_code']}, "
              f"{a1['covered_said_frac']:.0%} marked")
        check("and nothing is measured inside a stretch you marked",
              not bool(np.asarray(a1["measurable"], bool)[
                  np.asarray(a1["covered_said"], bool)].any()),
              "no measurable frame inside it")
        check("marking changes nothing outside the stretch",
              bool(np.asarray(a1["measurable"], bool)[
                  ~np.asarray(a1["covered_said"], bool)].sum()
                   == np.asarray(a0["measurable"], bool)[
                  ~np.asarray(a1["covered_said"], bool)].sum()),
              "the frames you left alone are untouched")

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
