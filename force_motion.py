"""
Force and motion: an AFM force trace and a video length-change trace of the
same cell, recorded at the same time, put on one clock and compared beat by
beat.

The two recordings start at different moments, so the first job is the
offset between their clocks: the shift that best lines the force up with
the length change (a cross-correlation over every shift, or near one that
is typed in). Then, for each beat found in the force, the length change
in the same stretch of time: how far the cell shortened, when, how long
after the force, the force per % of shortening, and the loop that force
against shortening draws through the beat.

Times are in seconds. Force in whatever unit it comes in (µN), length
change in % (or µm). Pure numpy, so it can be tested on its own:
python tests_force_motion.py
"""

import numpy as np

SIGNS = ("Auto", "Length decreases", "Length increases")


def clean(t, y):
    """The finite points, sorted by time, with repeated times dropped."""
    t = np.asarray(t, float).ravel()
    y = np.asarray(y, float).ravel()
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    if t.size:
        keep = np.r_[True, np.diff(t) > 0]
        t, y = t[keep], y[keep]
    return t, y


def step_of(t):
    """The typical time between points (the median step)."""
    t = np.asarray(t, float)
    return float(np.median(np.diff(t))) if t.size > 1 else float("nan")


def best_offset(tf, f, tm, m, dt=None, centre=None, window=None,
                min_overlap=0.3):
    """
    The shift of the motion's clock onto the force's: a frame at motion
    time t happened at force time t + offset. Found as the shift where
    the force and the length change are most alike (the largest
    correlation, of either sign, of the two resampled on one grid of step
    ``dt``), over every shift where at least ``min_overlap`` of the shorter
    recording overlaps the other, or only within ``window`` s of
    ``centre`` when those are given.

    Returns offset (s), r (the correlation there; negative when the length
    falls as the force rises), sign (+1/−1), overlap (s), and lags / rs:
    the correlation at every shift tried.
    """
    tf, f = clean(tf, f)
    tm, m = clean(tm, m)
    if tf.size < 4 or tm.size < 4:
        return None
    if dt is None:
        dt = max(min(step_of(tm), step_of(tf) * 4) / 2.0, 1e-4)
    gf = np.arange(tf[0], tf[-1], dt)
    gm = np.arange(tm[0], tm[-1], dt)
    if gf.size < 4 or gm.size < 4:
        return None
    a = np.interp(gf, tf, f)
    b = np.interp(gm, tm, m)
    a = (a - a.mean()) / (a.std() or 1.0)
    b = (b - b.mean()) / (b.std() or 1.0)
    n = gf.size + gm.size - 1
    size = 1 << int(np.ceil(np.log2(n)))
    # c[k]: sum of a[i] b[i − k'] for every shift; by FFT
    full = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)),
                        size)
    # shifts k from −(len b − 1) to len a − 1: a[i] lines up with b[i − k]
    c = np.r_[full[-(gm.size - 1):], full[:gf.size]]
    ks = np.arange(-(gm.size - 1), gf.size)
    # the points that overlap at each shift, to make a mean of the products
    count = np.minimum(gf.size, ks + gm.size) - np.maximum(0, ks)
    rs = np.where(count > 0, c / np.maximum(count, 1), 0.0)
    # motion grid point j is at gm[0] + j·dt; it lines up with force grid
    # point j + k, at gf[0] + (j + k)·dt: offset = gf[0] − gm[0] + k·dt
    lags = gf[0] - gm[0] + ks * dt
    ok = count >= min_overlap * min(gf.size, gm.size)
    if centre is not None and window is not None:
        ok &= np.abs(lags - float(centre)) <= float(window)
    if not ok.any():
        return None
    i = int(np.flatnonzero(ok)[np.argmax(np.abs(rs[ok]))])
    return {"offset": float(lags[i]), "r": float(rs[i]),
            "sign": 1 if rs[i] >= 0 else -1,
            "overlap": float(count[i] * dt),
            "lags": lags[ok], "rs": rs[ok]}


def crossing(t, y, level, after=None, before=None, rising=True):
    """The first time ``y`` passes ``level`` going up (or down), between
    ``after`` and ``before``, interpolated between the two points either
    side. None if it does not."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    sel = np.ones(t.size, bool)
    if after is not None:
        sel &= t >= after
    if before is not None:
        sel &= t <= before
    idx = np.flatnonzero(sel)
    for i, j in zip(idx[:-1], idx[1:]):
        a, b = y[i] - level, y[j] - level
        if (a < 0 <= b) if rising else (a > 0 >= b):
            return float(t[i] + (t[j] - t[i]) * (-a) / (b - a))
    return None


def loop_area(x, y):
    """The area a closed loop of points encloses (the shoelace formula),
    whatever way round it goes."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return float("nan")
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
                 / 2.0)


def shortening(tm, m, sign):
    """The length change turned into shortening (larger when the cell is
    shorter): −m when a contraction makes the length fall (sign −1), m when
    it makes it rise."""
    return -np.asarray(m, float) if sign < 0 else np.asarray(m, float)


def beat_motion(beats, tf, f, tm, m, offset, sign, pad=0.3, before=1.0):
    """
    Each force beat with the cell's shortening in the same stretch of time.

    ``beats``: dicts with t0 and t1 (where the beat starts and ends, s on
    the force clock), t_peak (the force peak), t_half (the force at half
    its height on the rise) and any values to carry along. ``tf``/``f``:
    the force against time, its baseline taken away. ``tm``/``m``: the
    length change on the motion clock; ``offset`` puts it on the force
    clock; ``sign`` is −1 when a contraction makes the length fall.

    For each beat, in [t0 − pad, t1 + pad]: the shortening (its largest
    value less the median over ``before`` s before the beat), when it is
    largest, when it is half way there, the delays after the force (peak
    to peak, half to half), the force per % of shortening, and the loop
    (force against shortening at each frame) with its area. Beats with no
    frame in their stretch get NaN.
    """
    tf, f = clean(tf, f)
    tm, m = clean(tm, m)
    tmo = tm + float(offset)
    s = shortening(tmo, m, sign)
    out = []
    for b in beats:
        row = dict(b)
        a, z = float(b["t0"]) - pad, float(b["t1"]) + pad
        inside = (tmo >= a) & (tmo <= z)
        prior = (tmo >= float(b["t0"]) - before) & (tmo < float(b["t0"]))
        nan = float("nan")
        row.update(shortening=nan, t_short=nan, t_short_half=nan,
                   delay_peak=nan, delay_half=nan, force_per_short=nan,
                   loop_area=nan, loop_x=np.array([]), loop_y=np.array([]),
                   frames=int(inside.sum()))
        if inside.sum() >= 2:
            rest = float(np.median(s[prior])) if prior.sum() >= 2 \
                else float(np.median(s[inside]))
            ts, ss = tmo[inside], s[inside] - rest
            k = int(np.argmax(ss))
            amp = float(ss[k])
            row["shortening"] = amp
            row["t_short"] = float(ts[k])
            if amp > 0:
                half = crossing(ts, ss, amp / 2.0, before=ts[k])
                row["t_short_half"] = half if half is not None else nan
                if b.get("force") is not None and np.isfinite(b["force"]):
                    row["force_per_short"] = float(b["force"]) / amp
            # (rounded to 1 ns: the clocks' sums leave dust like 6E-12;
            # + 0.0 makes −0 plain 0)
            if b.get("t_peak") is not None:
                row["delay_peak"] = round(
                    row["t_short"] - float(b["t_peak"]), 9) + 0.0
            if b.get("t_half") is not None and np.isfinite(row["t_short_half"]):
                row["delay_half"] = round(
                    row["t_short_half"] - float(b["t_half"]), 9) + 0.0
            fx = np.interp(ts, tf, f, left=nan, right=nan)
            row["loop_x"], row["loop_y"] = ss, fx
            row["loop_area"] = loop_area(ss, fx)
        out.append(row)
    return out


def motion_peaks(tm, m, sign, min_gap=1.0, k=4.0):
    """
    The contractions in a length change: where the shortening (``m``
    turned by ``sign``, as in ``shortening``) has a top more than ``k``
    noise SDs above its median, at least ``min_gap`` s from a taller one.
    The noise is read on the differences between frames (robust: the
    median, ×1.4826/√2), so slow beats do not count as noise. A list of
    {"t": the frame's time, "amp": the shortening there, from the median},
    in time order.
    """
    tm, m = clean(tm, m)
    if tm.size < 3:
        return []
    s = shortening(tm, m, sign)
    s = s - np.median(s)
    noise = 1.4826 * float(np.median(np.abs(np.diff(s)))) / np.sqrt(2.0)
    if not noise > 0:
        noise = 1.4826 * float(np.median(np.abs(s))) or 1e-12
    top = np.flatnonzero((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:])
                         & (s[1:-1] > k * noise)) + 1
    kept = []
    for i in top[np.argsort(-s[top], kind="stable")]:
        if all(abs(tm[i] - tm[j]) >= min_gap for j in kept):
            kept.append(int(i))
    return [{"t": float(tm[i]), "amp": float(s[i])} for i in sorted(kept)]


def correlation(x, y):
    """Pearson's r of the finite pairs and how many there were; r is NaN
    with fewer than three or no spread."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


# ============================== before, during and after the compression ==
#
# A compression recording has three parts: the cell at rest while the
# probe comes down, the stretch while it is held pressed, and the cell at
# rest again once the probe lifts. The video's length trace shows all
# three plainly — flat, away, flat — so they are read off that and then
# carried onto the force's clock through the offset already found, which
# is what puts the two recordings side by side part for part.

PHASES = ("Before compression", "Compression", "After compression")


def smooth(y, n):
    """A short moving median: one noisy frame is gone, a step stays."""
    y = np.asarray(y, float)
    n = int(n)
    n = n + 1 if n % 2 == 0 else n
    if n < 3 or y.size < n:
        return y.copy()
    wide = np.pad(y, n // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(wide, n),
                     axis=-1)


def resting_level(sm, edge=None):
    """Where the length sits while nothing is pressing it: the middle of
    the quiet frames at each end of the recording, which is what the
    compression is measured against."""
    sm = np.asarray(sm, float)
    edge = int(edge or max(3, sm.size // 12))
    edge = min(edge, max(1, sm.size // 2))
    return float(np.median(np.concatenate([sm[:edge], sm[-edge:]])))


def compression_phases(tm, m, least=0.2, shortest=0.05):
    """
    The three parts of a compression, read off the video's length trace.

    The resting level is taken from the quiet frames at the two ends. The
    compression is then the longest stretch where the length stays clear
    of that level — clear by ``least`` of the whole excursion, or by four
    times the frame-to-frame noise, whichever is the larger, so a trace
    that never really leaves its rest is not carved up into phases.
    ``shortest`` is the least of the recording a compression may take up
    before it is called noise instead.

    -> {"before", "during", "after": (from, to) in the video's own time;
    "rest": the resting level; "held": the mean length while pressed;
    "moved": how far from rest that is; "noise"}, or None.
    """
    tm = np.asarray(tm, float)
    m = np.asarray(m, float)
    keep = np.isfinite(tm) & np.isfinite(m)
    tm, m = tm[keep], m[keep]
    if tm.size < 12 or float(tm[-1] - tm[0]) <= 0:
        return None
    sm = smooth(m, max(3, m.size // 80))
    rest = resting_level(sm)
    away = sm - rest
    noise = float(np.median(np.abs(np.diff(sm)))) * 1.4826 or 0.0
    reach = float(np.max(np.abs(away)))
    if reach <= 0:
        return None
    level = max(least * reach, 4.0 * noise)
    out = np.abs(away) > level
    runs, start = [], None
    for n, here in enumerate(out):
        if here and start is None:
            start = n
        elif not here and start is not None:
            runs.append((start, n - 1))
            start = None
    if start is not None:
        runs.append((start, out.size - 1))
    if not runs:
        return None
    first, last = max(runs, key=lambda r: tm[r[1]] - tm[r[0]])
    held_for = float(tm[last] - tm[first])
    if held_for < shortest * float(tm[-1] - tm[0]):
        return None
    held = float(np.median(m[first:last + 1]))
    return {"before": (float(tm[0]), float(tm[first])),
            "during": (float(tm[first]), float(tm[last])),
            "after": (float(tm[last]), float(tm[-1])),
            "rest": rest, "held": held, "moved": held - rest,
            "noise": noise, "level": level,
            "frames": (int(first), int(last))}


def phase_on_force(phases, offset):
    """The three parts as they fall on the force's clock: the video's
    times plus the offset already found between the two recordings."""
    if not phases:
        return None
    return {name: (phases[name][0] + float(offset),
                   phases[name][1] + float(offset))
            for name in ("before", "during", "after")}


def phase_summary(phases, offset, tf, f, tm, m):
    """
    What the force and the length were doing in each of the three parts.
    The parts are found on the video's clock and read on the force's, so
    this is the two recordings matched part for part.
    -> [{"phase", "from", "to", "lasts", "force_mean", "force_peak",
    "force_sd", "length_mean", "length_change", "points"}].
    """
    on_force = phase_on_force(phases, offset)
    if not on_force:
        return []
    tf = np.asarray(tf, float)
    f = np.asarray(f, float)
    tm = np.asarray(tm, float)
    m = np.asarray(m, float)
    rows = []
    for name, key in zip(PHASES, ("before", "during", "after")):
        lo, hi = on_force[key]
        inside = (tf >= lo) & (tf <= hi)
        here = f[inside]
        was = (tm >= lo - float(offset)) & (tm <= hi - float(offset))
        length = m[was]
        row = {"phase": name, "from": lo, "to": hi, "lasts": hi - lo,
               "points": int(inside.sum())}
        if here.size:
            row.update(force_mean=float(np.mean(here)),
                       force_sd=float(np.std(here)),
                       force_peak=float(here[np.argmax(np.abs(here))]))
        if length.size:
            row.update(length_mean=float(np.mean(length)),
                       length_change=float(length[-1] - length[0]))
        rows.append(row)
    return rows


# ============================= which video goes with which AFM recording ==
#
# A cell's folder holds several recordings and several videos, and which
# belongs with which is usually remembered rather than written down. Both
# kinds of recording see the same beating cell, so the question can be
# settled from the recordings themselves: lay every video against every
# recording, and the pair that lines up is the pair that was taken at the
# same time.

MATCH_GOOD = 0.55        # a correlation at or above this is a real match
MATCH_MAYBE = 0.35       # below this, nothing worth suggesting


def beat_rate(t, y, lo=0.2, hi=6.0):
    """How often the cell beats, in beats per second, from where the
    signal's own rhythm is strongest. -> (rate, how strong), or
    (nan, 0)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if t.size < 32 or float(t[-1] - t[0]) <= 0:
        return float("nan"), 0.0
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return float("nan"), 0.0
    v = y - np.mean(y)
    if float(np.std(v)) <= 0:
        return float("nan"), 0.0
    # from how far the signal has to be slid along itself before it
    # looks like itself again. A sharp beat has strong harmonics, and
    # the strongest line in a spectrum is often one of those rather
    # than the beating itself; sliding finds the beat, not its echo.
    v = v / float(np.std(v))
    whole = np.correlate(v, v, mode="full")[v.size - 1:]
    whole = whole / float(whole[0])
    first = max(int(round(1.0 / (float(hi) * dt))), 2)
    last = min(int(round(1.0 / (float(lo) * dt))), whole.size - 1)
    if last <= first + 1:
        return float("nan"), 0.0
    look = whole[first:last + 1]
    k = int(np.argmax(look))
    best = float(look[k])
    if best <= 0.1:
        return float("nan"), 0.0
    lag = first + k
    # the top of the peak, read between the two samples either side
    if 0 < k < look.size - 1:
        a, b, c = float(look[k - 1]), best, float(look[k + 1])
        under = a - 2 * b + c
        if abs(under) > 1e-12:
            lag = lag + 0.5 * (a - c) / under
    period = float(lag) * dt
    if period <= 0:
        return float("nan"), 0.0
    return 1.0 / period, float(np.clip(best, 0.0, 1.0))


def match_score(tf, f, tm, m, dt=None):
    """
    How well one video goes with one recording: the two laid against
    each other at every shift, and the best agreement found.
    -> {"r", "offset", "sign", "overlap", "rate_f", "rate_m",
    "rate_gap"}, or None where either is too short to say.
    """
    try:
        got = best_offset(tf, f, tm, m, dt=dt)
    except Exception:
        return None
    if not got or not np.isfinite(got.get("r", np.nan)):
        return None
    offset, r = float(got["offset"]), float(got["r"])
    sign = int(got.get("sign") or (1 if r >= 0 else -1))
    overlap = float(got.get("overlap") or 0.0)
    rate_f, _sf = beat_rate(tf, f)
    rate_m, _sm = beat_rate(tm, m)
    gap = (abs(rate_f - rate_m) / max(rate_f, rate_m)
           if np.isfinite(rate_f) and np.isfinite(rate_m)
           and max(rate_f, rate_m) > 0 else float("nan"))
    return {"r": float(abs(r)), "offset": float(offset), "sign": int(sign),
            "overlap": float(overlap), "rate_f": rate_f, "rate_m": rate_m,
            "rate_gap": gap}


def suggest_pairs(recordings, videos, dt=None):
    """
    Every recording laid against every video, and the pairings that hold
    up offered in order.

    ``recordings`` and ``videos`` are [(name, t, values)]. Each is used
    once: the best pair is taken, then the best of what is left, and so
    on, so two recordings are never both given the same video. A pair
    whose agreement is below MATCH_MAYBE is not offered at all.
    -> [{"force", "motion", "r", "offset", "sign", "overlap",
    "rate_gap", "verdict"}], best first.
    """
    tried = []
    for fi, (fname, tf, f) in enumerate(recordings or ()):
        for mi, (mname, tm, m) in enumerate(videos or ()):
            got = match_score(tf, f, tm, m, dt=dt)
            if got is None or got["r"] < MATCH_MAYBE:
                continue
            tried.append(dict(got, force=fname, motion=mname,
                              _fi=fi, _mi=mi))
    tried.sort(key=lambda one: one["r"], reverse=True)
    out, used_f, used_m = [], set(), set()
    for one in tried:
        if one["_fi"] in used_f or one["_mi"] in used_m:
            continue
        used_f.add(one["_fi"])
        used_m.add(one["_mi"])
        rate_ok = not np.isfinite(one["rate_gap"]) or one["rate_gap"] < 0.1
        one["verdict"] = ("a good match" if one["r"] >= MATCH_GOOD
                          and rate_ok else
                          "they beat at the same rate, but the two traces "
                          "agree only loosely" if rate_ok else
                          "worth a look, but they do not beat at the same "
                          "rate")
        out.append({k: v for k, v in one.items() if not k.startswith("_")})
    return out
