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


def _on_grid(t, y, dt):
    g = np.arange(t[0], t[-1], dt)
    return g, np.interp(g, t, y)


def _detrend(v):
    """The straight line through it taken off."""
    if v.size < 3:
        return v
    x = np.linspace(-1.0, 1.0, v.size)
    return v - np.polyval(np.polyfit(x, v, 1), x)


def _smooth(v, n):
    n = int(max(1, min(n, v.size)))
    if n <= 1 or v.size < 3:
        return np.asarray(v, float).copy()
    pad = n // 2
    wide = np.r_[np.full(pad, v[0]), v, np.full(n - 1 - pad, v[-1])]
    return np.convolve(wide, np.ones(n) / n, mode="valid")[:v.size]


def _unit(v):
    v = v - v.mean()
    return v / (v.std() or 1.0)


def _band(v, dt, period, which):
    """
    One of the two things both instruments see.

    "slow" is the presses: each happens once, so it says which press is
    which. The instrument's own slow wander is taken off, because it is
    slower than any press and would otherwise be the largest thing in
    the band and decide the match by itself.

    "fast" is the beats: they repeat, so they cannot say which beat is
    which, but within one beat they place the two recordings against
    each other far more finely than the presses can.
    """
    slow_n = max(int(round(1.5 * period / dt)), 3)
    v = _detrend(v)
    if which == "slow":
        very = max(slow_n * 8, int(v.size / 5), slow_n + 2)
        return _smooth(v, slow_n) - _smooth(v, very)
    return v - _smooth(v, slow_n)


def _shifts(ga, a, gb, b, dt, min_overlap, centre=None, window=None,
            prefer_overlap=False):
    """The agreement at every shift: (lags, rs, overlap counts)."""
    n = ga.size + gb.size - 1
    size = 1 << int(np.ceil(np.log2(max(n, 2))))
    full = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)),
                        size)
    c = np.r_[full[-(gb.size - 1):], full[:ga.size]]
    ks = np.arange(-(gb.size - 1), ga.size)
    count = np.minimum(ga.size, ks + gb.size) - np.maximum(0, ks)
    if prefer_overlap:
        # divided by the most that could overlap rather than by what
        # does, so a shift lining up two presses out of three cannot
        # score as well as one lining up all three
        rs = c / float(max(count.max(), 1))
    else:
        rs = np.where(count > 0, c / np.maximum(count, 1), 0.0)
    lags = ga[0] - gb[0] + ks * dt
    ok = count >= min_overlap * min(ga.size, gb.size)
    if centre is not None and window is not None:
        ok &= np.abs(lags - float(centre)) <= float(window)
    if not ok.any():
        return None
    return lags[ok], rs[ok], count[ok]


def _top(lags, rs, counts, dt, refine=True, apart=0.0):
    """
    The best shift, read between the samples either side of it, and how
    far it beats the best rival that is nowhere near it.

    That margin is the honest measure of whether to believe it: a second
    peak almost as good somewhere else means the two recordings do not
    say which is right. Measured instead against the spread of all the
    shifts, it looked surest exactly when it was wrong, because many
    equally good peaks make a wide spread.
    """
    i = int(np.argmax(np.abs(rs)))
    off, r = float(lags[i]), float(rs[i])
    if refine and 0 < i < rs.size - 1:
        a, b, c = abs(rs[i - 1]), abs(rs[i]), abs(rs[i + 1])
        under = a - 2 * b + c
        if abs(under) > 1e-12:
            step = 0.5 * (a - c) / under
            if -1.0 < step < 1.0:
                off += step * dt
    size = np.abs(rs)
    best = float(size[i])
    away = np.abs(lags - lags[i]) > float(apart)
    rival = float(size[away].max()) if away.any() else 0.0
    return {"offset": off, "r": r, "sign": 1 if r >= 0 else -1,
            "overlap": float(counts[i] * dt), "lags": lags, "rs": rs,
            "peak": best, "rival": rival,
            "confidence": float((best - rival) / (best or 1e-9))}


PRESS_ENOUGH = 0.25      # below this share, the video shows no press


def agreement_at(tf, f, tm, m, offset, dt=None):
    """
    How well the two recordings agree once the video is shifted by
    ``offset`` -> (r, seconds of overlap).

    This is r as the rest of the app has always meant it: the plain
    correlation of the two recordings as they come, between −1 and 1,
    which is what MATCH_GOOD is a threshold on and what decides whether
    a force file and a video are a pair at all. The matching itself
    works on the presses and the beats separately, and those scores are
    on their own scales and are no use for that question.
    """
    tf, f = clean(tf, f)
    tm, m = clean(tm, m)
    if tf.size < 2 or tm.size < 2:
        return 0.0, 0.0
    shifted = tm + float(offset)
    lo, hi = max(tf[0], shifted[0]), min(tf[-1], shifted[-1])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return 0.0, 0.0
    if dt is None:
        dt = max(min(step_of(tm), step_of(tf) * 4) / 2.0, 1e-4)
    g = np.arange(lo, hi, dt)
    if g.size < 8:
        return 0.0, float(hi - lo)
    a, b = np.interp(g, tf, f), np.interp(g, shifted, m)
    # Each instrument's own slow wander taken off first. It is the
    # largest thing in either recording and has nothing to do with the
    # other instrument, so left in it decides the number: a real pair of
    # a drifting recording scored 0.43, under the 0.55 that makes them a
    # pair, while two recordings of different cells whose drifts happen
    # to agree scored higher. Taking it off, a real pair scores 0.88 to
    # 0.95 whatever the drift, and different cells stay near 0.5.
    wander = max(int(g.size / 5), 3)
    a, b = a - _smooth(a, wander), b - _smooth(b, wander)
    a, b = a - a.mean(), b - b.mean()
    size = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
    if size <= 0:
        return 0.0, float(hi - lo)
    return float((a * b).sum() / size), float(hi - lo)


def offset_choices(tf, f, tm, m, most=4, **kw):
    """
    The shifts worth considering, best first, each well clear of the
    others. -> [{"offset", "r", "score"}], or [].

    Matching on one press alone cannot say which press in the video it
    is: one press looks much like another, so there is a real answer
    for each of them and nothing in the recordings to choose between.
    Rather than pick one and be wrong a third of the time, the few that
    fit are offered and the person says which. ``score`` is each one's
    agreement as a fraction of the best.
    """
    got = best_offset(tf, f, tm, m, **kw)
    if not got:
        return []
    lags = np.asarray(got.get("coarse_lags", got.get("lags", ())), float)
    rs = np.abs(np.asarray(got.get("coarse_rs", got.get("rs", ())), float))
    if lags.size != rs.size or lags.size < 3:
        return [{"offset": got["offset"], "r": got["r"], "score": 1.0}]
    period = float(got.get("beat_period", 0.0) or 0.0)
    # far enough apart to be a different press, not the same one read a
    # beat along
    apart = max(2.5 * period, 6.0 * float(np.median(np.diff(lags)) or 0.0))
    best = float(rs.max()) or 1e-9
    out, taken = [], np.zeros(lags.size, bool)
    for _ in range(int(most)):
        room = ~taken
        if not room.any():
            break
        i = int(np.flatnonzero(room)[np.argmax(rs[room])])
        if rs[i] <= 0 or rs[i] < 0.25 * best:
            break
        here = float(lags[i])
        # each one placed finely, the same way the best one is
        close = best_offset(tf, f, tm, m, centre=here,
                            window=max(0.6 * period, 3 * (lags[1] - lags[0])),
                            min_overlap=0.05,
                            **{k: v for k, v in kw.items()
                               if k not in ("centre", "window",
                                            "min_overlap")})
        out.append({"offset": float(close["offset"]) if close else here,
                    "r": float(close["r"]) if close else float(rs[i]),
                    "score": float(rs[i] / best)})
        taken |= np.abs(lags - here) <= apart
    if out:
        out[0]["offset"] = float(got["offset"])
        out[0]["r"] = float(got["r"])
    return out


def best_offset(tf, f, tm, m, dt=None, centre=None, window=None,
                min_overlap=0.3, on=None, mode="auto", refine=True):
    """
    The shift of the motion's clock onto the force's: a frame at motion
    time t happened at force time t + offset.

    The two recordings are of the same cell at the same moment, so they
    share two things: the presses, which happen once each, and the
    beats, which repeat. Matched in that order — the presses to say
    which press is which, then the beats, within one beat of that
    answer, to place the two finely. Matching the recordings as they
    come instead lets whichever is largest decide, which is usually the
    instrument's own slow wander, and the beats then settle on the
    wrong one as readily as the right one.

    ``on`` is (from, to) in force time: only that stretch of the force
    recording is used, for picking out one press to align on.
    ``mode`` "level" matches the recordings as they come, as before.

    Returns offset (s), r (the agreement there; negative when the length
    falls as the force rises), sign (+1/−1), overlap (s), lags / rs (the
    agreement at every shift), confidence (0–1: how far the answer beats
    its nearest rival), only_to_a_beat (the video shows no press, so the
    beats alone place it, and any whole number of beats would do as
    well), and beat_period (s).
    """
    tf, f = clean(tf, f)
    tm, m = clean(tm, m)
    if on is not None and tf.size:
        lo, hi = float(min(on)), float(max(on))
        keep = (tf >= lo) & (tf <= hi)
        tf, f = tf[keep], f[keep]
    if tf.size < 4 or tm.size < 4:
        return None
    if dt is None:
        dt = max(min(step_of(tm), step_of(tf) * 4) / 2.0, 1e-4)
    gf, af = _on_grid(tf, f, dt)
    gm, am = _on_grid(tm, m, dt)
    if gf.size < 8 or gm.size < 8:
        return None

    rate, _ = beat_rate(tm, m)
    if not np.isfinite(rate) or rate <= 0:
        rate, _ = beat_rate(tf, f)
    period = (1.0 / rate) if (np.isfinite(rate) and rate > 0) else \
        max((gm[-1] - gm[0]) / 12.0, 10 * dt)

    def answer(got):
        """r and overlap as the rest of the app means them, whatever the
        matching used to find the shift."""
        got["match"] = got["r"]            # what the matching scored
        r, span = agreement_at(tf, f, tm, m, got["offset"], dt)
        got["r"], got["overlap"] = r, span
        got["sign"] = 1 if r >= 0 else -1
        return got

    if mode == "level":
        got = _shifts(gf, _unit(af), gm, _unit(am), dt, min_overlap,
                      centre, window)
        return answer(_top(*got, dt, refine, apart=1.5 * period)) \
            if got else None

    slow_f, slow_m = _band(af, dt, period, "slow"), _band(am, dt, period,
                                                         "slow")

    def share(band, whole):
        wide = float(np.std(_detrend(whole)))
        return float(np.std(band)) / (wide or 1e-9)

    press_f, press_m = share(slow_f, af), share(slow_m, am)
    shared = min(press_f, press_m)

    coarse = _shifts(gf, _unit(slow_f), gm, _unit(slow_m), dt, min_overlap,
                     centre, window, prefer_overlap=True)
    if coarse is None:
        return None
    found = _top(*coarse, dt, refine, apart=1.5 * period)
    # with no press in the video there is nothing that happens once to
    # line up, so the beats alone fix the offset and only to within one
    # beat, however sharp the peak looks
    found["confidence"] *= float(np.clip(shared / 0.35, 0.0, 1.0))
    found.update(press_force=press_f, press_video=press_m, shared=shared,
                 beat_period=float(period),
                 only_to_a_beat=bool(shared < PRESS_ENOUGH))

    # the coarse surface spans every shift, so it is what says which
    # other alignments are worth offering; the fine one covers less than
    # a beat either side and would only ever offer this same answer
    found["coarse_lags"], found["coarse_rs"] = found["lags"], found["rs"]
    near = _shifts(gf, _unit(_band(af, dt, period, "fast")),
                   gm, _unit(_band(am, dt, period, "fast")), dt, 0.05,
                   centre=found["offset"], window=0.45 * period)
    if near is None:
        found["coarse"] = found["offset"]
        return answer(found)
    fine = _top(*near, dt, refine, apart=0.35 * period)
    if fine["confidence"] < 0.02:
        found["coarse"] = found["offset"]
        return answer(found)
    fine["fine_margin"] = fine["confidence"]
    fine["coarse"] = found["offset"]
    for key in ("confidence", "press_force", "press_video", "shared",
                "only_to_a_beat", "beat_period", "coarse_lags", "coarse_rs"):
        fine[key] = found[key]
    return answer(fine)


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
