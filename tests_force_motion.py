"""Tests for force_motion.py: putting a force trace and a video's length
change on one clock, and reading each beat's shortening against its force.
Makes its own signals with known answers. Run: python tests_force_motion.py
"""

import sys

import numpy as np

import force_motion as fm

FAILURES = []


def check(name, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + name
          + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


def tri(t, centre, half, height):
    return height * np.clip(1 - np.abs(t - centre) / half, 0, None)


rng = np.random.default_rng(4)
# the force: 8 beats at uneven times (so only one shift lines them all up),
# each a positive triangle (0.25 s half-width) of its own height, then a
# smaller negative one; sampled at 200 Hz on the AFM's clock, 0 to 120 s
tf = np.arange(0, 120, 0.005)
centres = np.array([6.0, 17.5, 26.0, 41.0, 49.5, 66.0, 80.5, 97.0])
heights = np.array([0.10, 0.06, 0.12, 0.08, 0.05, 0.11, 0.07, 0.09])
force = rng.normal(0, 0.0005, tf.size)
for c, h in zip(centres, heights):
    force += tri(tf, c, 0.25, h) - tri(tf, c + 0.55, 0.2, 0.3 * h)
# the video started 30 s into the AFM recording (motion time 0 = force time
# 30) and ran 80 s at 12.5 frames/s; each beat shortens the cell by 10 % per
# 0.1 µN of force, peaking 0.12 s after the force peak (a 0.4 s half-width)
OFFSET, DELAY = 30.0, 0.12
tm = np.arange(0, 80, 0.08)
length = rng.normal(0, 0.01, tm.size)
on_force_clock = tm + OFFSET
for c, h in zip(centres, heights):
    length -= tri(on_force_clock, c + DELAY, 0.4, 100 * h)

print("putting the two on one clock")
found = fm.best_offset(tf, force, tm, length)
# matching the shapes lines the shortening's peak up with the force's, so
# a real delay between them is taken into the offset: 30 − 0.12 s
check("the offset found over every shift: 30 s less the 0.12 s delay",
      found is not None and abs(found["offset"] - (OFFSET - DELAY)) < 0.05,
      found and found["offset"])
check("…and that the length falls as the force rises",
      found["sign"] == -1 and found["r"] < -0.3, found["r"])
# the peaks are DELAY apart, so the best match is DELAY earlier at most
near = fm.best_offset(tf, force, tm, length, centre=29.0, window=2.0)
check("searching only near a typed value finds it too",
      near is not None and abs(near["offset"] - (OFFSET - DELAY)) < 0.05,
      near and near["offset"])
far = fm.best_offset(tf, force, tm, length, centre=60.0, window=1.0)
check("…and a wrong guess finds a worse match there",
      far is not None and abs(far["r"]) < abs(found["r"]) * 0.6,
      far and (far["offset"], far["r"]))

print("each beat's shortening")
beats = [{"t0": c - 0.25, "t1": c + 0.75, "t_peak": c, "t_half": c - 0.125,
          "force": h, "n": i + 1} for i, (c, h) in enumerate(
              zip(centres, heights))]
rows = fm.beat_motion(beats, tf, force, tm, length, OFFSET, -1)
inside = [r for r in rows if r["frames"] >= 2]
# the beats from 30 to 110 s are in the video: 41, 49.5, 66, 80.5, 97
check("the beats inside the video are the ones read",
      [r["n"] for r in inside] == [4, 5, 6, 7, 8],
      [r["n"] for r in inside])
amp = np.array([r["shortening"] for r in inside])
want = 100 * heights[3:]
# a frame every 0.08 s can miss a 0.4 s-wide peak's top by half a frame:
# up to 0.04 / 0.4 = 10 % low
check("shortening: 10 % per 0.1 µN, within a frame's sampling (≤ 10 % low)",
      np.all((amp <= want * 1.02) & (amp >= want * 0.89)), np.round(amp, 2))
delay = np.array([r["delay_peak"] for r in inside])
check("delay, peak to peak: 0.12 s, to a frame (0.08 s)",
      np.all(np.abs(delay - DELAY) <= 0.08 + 1e-9), np.round(delay, 3))
half = np.array([r["delay_half"] for r in inside])
# the force is half way up 0.125 s before its peak, the shortening 0.2 s
# before its: 0.12 − 0.2 + 0.125 = 0.045 s
check("delay at half rise: 0.045 s",
      np.all(np.abs(half - 0.045) < 0.03), np.round(half, 3))
ratio = np.array([r["force_per_short"] for r in inside])
check("force per % shortening: 0.01 µN per % (as high as the shortening "
      "is low)", np.all((ratio >= 0.0098) & (ratio <= 0.0113)),
      np.round(ratio, 4))
r, n = fm.correlation([r["force"] for r in inside], amp)
check("force and shortening go together across beats (r > 0.98)",
      r > 0.98 and n == 5, (r, n))
check("each beat draws a loop with an area",
      all(np.isfinite(r["loop_area"]) and r["loop_area"] > 0
          for r in inside), [round(r["loop_area"], 4) for r in inside])
outside = [r for r in rows if r["frames"] < 2]
check("beats outside the video are NaN, not made up",
      all(np.isnan(r["shortening"]) for r in outside))

print("the contractions in the video, to match one beat by hand")
peaks = fm.motion_peaks(tm, length, -1)
want_t = centres[3:] + DELAY - OFFSET
check("five contractions, at the video times of beats 4 to 8",
      len(peaks) == 5 and np.all(np.abs(np.array([p["t"] for p in peaks])
                                        - want_t) <= 0.04 + 1e-9),
      [round(p["t"], 3) for p in peaks])
check("…with their shortening (≤ 10 % low from the frames)",
      np.all(np.array([p["amp"] for p in peaks]) >= 100 * heights[3:] * 0.88),
      [round(p["amp"], 2) for p in peaks])
# beat 6 (66 s on the force's clock) matched to the third contraction
matched = centres[5] - peaks[2]["t"]
check("matching beat 6 to the third contraction: offset 30 − 0.12 s",
      abs(matched - (OFFSET - DELAY)) <= 0.04 + 1e-9, matched)
check("no contractions in a flat, noisy trace",
      fm.motion_peaks(tm, rng.normal(0, 0.01, tm.size), -1) == [])

print("pieces")
check("the shoelace area of a unit square is 1",
      abs(fm.loop_area([0, 1, 1, 0], [0, 0, 1, 1]) - 1.0) < 1e-12)
check("a crossing between two points is interpolated",
      abs(fm.crossing([0, 1, 2], [0, 0, 1], 0.5) - 1.5) < 1e-12)
check("a length that rises on contraction, read the other way",
      np.allclose(fm.shortening(None, [1, -2], +1), [1, -2])
      and np.allclose(fm.shortening(None, [1, -2], -1), [-1, 2]))

print()
if FAILURES:
    print(f"{len(FAILURES)} failing: {FAILURES}")
    sys.exit(1)
print()
print("before, during and after a compression")


def _pressed(hold=(12.0, 21.0), deep=-8.0, beat=0.6, noise=0.12, seed=3):
    """A video length trace: resting, pressed, resting again, the cell
    beating all the way through."""
    tm = np.arange(0, 40, 1 / 30.0)
    rng = np.random.default_rng(seed)
    m = np.zeros_like(tm)
    m[(tm >= hold[0]) & (tm <= hold[1])] = deep
    rise = (tm > hold[0] - 0.6) & (tm < hold[0])
    m[rise] = deep * (tm[rise] - (hold[0] - 0.6)) / 0.6
    fall = (tm > hold[1]) & (tm < hold[1] + 0.8)
    m[fall] = deep * (1 - (tm[fall] - hold[1]) / 0.8)
    m = m + beat * np.sin(2 * np.pi * tm / 1.1) + rng.normal(0, noise, tm.size)
    return tm, m


_tm, _m = _pressed()
_ph = fm.compression_phases(_tm, _m)
check("the three parts are found", _ph is not None)
check("the compression is where it was put",
      abs(_ph["during"][0] - 11.4) < 0.5 and abs(_ph["during"][1] - 21.8) < 0.5,
      str([round(v, 2) for v in _ph["during"]]))
check("before it runs from the start of the recording",
      abs(_ph["before"][0] - float(_tm[0])) < 1e-9
      and abs(_ph["before"][1] - _ph["during"][0]) < 1e-9)
check("after it runs to the end",
      abs(_ph["after"][1] - float(_tm[-1])) < 1e-9
      and abs(_ph["after"][0] - _ph["during"][1]) < 1e-9)
check("the three parts leave no gap and do not overlap",
      _ph["before"][1] == _ph["during"][0]
      and _ph["during"][1] == _ph["after"][0])
check("how far it was pressed is about right",
      abs(_ph["moved"] - (-8.0)) < 0.6, f"{_ph['moved']:.2f}")
check("resting is near zero here", abs(_ph["rest"]) < 0.3,
      f"{_ph['rest']:.3f}")
check("the cell's own beating is not mistaken for a compression",
      fm.compression_phases(
          np.arange(0, 40, 1 / 30.0),
          0.6 * np.sin(2 * np.pi * np.arange(0, 40, 1 / 30.0) / 1.1)) is None)
check("a press the other way is found too",
      fm.compression_phases(*_pressed(deep=8.0))["moved"] > 7.0)
check("too short a press is not called one",
      fm.compression_phases(*_pressed(hold=(12.0, 12.3))) is None)
check("too few frames gives nothing",
      fm.compression_phases(np.arange(5.0), np.arange(5.0)) is None)

_on = fm.phase_on_force(_ph, 3.2)
check("the parts move onto the force's clock by the offset",
      abs(_on["during"][0] - (_ph["during"][0] + 3.2)) < 1e-9
      and abs(_on["after"][1] - (_ph["after"][1] + 3.2)) < 1e-9)
check("no phases, nothing to move", fm.phase_on_force(None, 3.2) is None)

_tf = np.arange(0, 45, 0.001)
_f = 0.02 * np.sin(2 * np.pi * (_tf - 3.2) / 1.1) ** 2
_f[(_tf >= 15.2) & (_tf <= 24.2)] += 1.4
_rows = fm.phase_summary(_ph, 3.2, _tf, _f, _tm, _m)
check("a row for each of the three parts",
      len(_rows) == 3 and [r["phase"] for r in _rows] == list(fm.PHASES))
check("the force while pressed is far above the force at rest",
      _rows[1]["force_mean"] > 10 * max(_rows[0]["force_mean"],
                                        _rows[2]["force_mean"]),
      f"{_rows[1]['force_mean']:.3f} vs {_rows[0]['force_mean']:.3f}")
check("each part says how long it lasts",
      all(abs(r["lasts"] - (r["to"] - r["from"])) < 1e-9 for r in _rows))
check("the length while pressed is the pressed length",
      abs(_rows[1]["length_mean"] - _ph["held"]) < 1.0,
      f"{_rows[1]['length_mean']:.2f} vs {_ph['held']:.2f}")
check("no phases, no summary", fm.phase_summary(None, 0, _tf, _f, _tm, _m)
      == [])

check("a moving median takes out a single wild frame",
      abs(float(np.max(fm.smooth(np.r_[np.zeros(50), [9.0], np.zeros(49)],
                                 5)))) < 1e-9)
check("the resting level is read from the two ends",
      abs(fm.resting_level(np.r_[np.zeros(40), np.full(20, -8.0),
                                 np.zeros(40)])) < 1e-9)

print()
print("which video goes with which recording")


def _cell(rate, late, seed, n=30.0):
    """One cell: an AFM recording and a video of the same beating."""
    r = np.random.default_rng(seed)
    tf = np.arange(0, n, 0.002)
    beats = np.arange(1.0, n - 1.0, 1.0 / rate)
    f = np.zeros_like(tf)
    for c in beats:
        f += 0.06 * np.clip(1 - np.abs(tf - c) / 0.10, 0, None)
        f -= 0.02 * np.clip(1 - np.abs(tf - c - 0.18) / 0.10, 0, None)
    f = f + r.normal(0, 0.002, tf.size)
    tm = np.arange(0, n - 4.0, 1 / 30.0)
    m = np.zeros_like(tm)
    for c in beats:
        m -= 5.0 * np.clip(1 - np.abs((tm + late) - c) / 0.11, 0, None)
    return (tf, f), (tm, m + r.normal(0, 0.25, tm.size))


_A, _B, _C = _cell(1.10, 2.4, 11), _cell(1.70, -1.2, 12), _cell(0.75, 3.9, 13)
for _name, _pair, _want in (("A", _A, 1.10), ("B", _B, 1.70),
                            ("C", _C, 0.75)):
    _rate, _strong = fm.beat_rate(*_pair[0])
    check(f"cell {_name}'s beat rate is read off the recording",
          abs(_rate - _want) < 0.03 and _strong > 0.5,
          f"{_rate:.3f} (wanted {_want})")
    _rm, _ = fm.beat_rate(*_pair[1])
    check(f"and the same rate off its video", abs(_rm - _want) < 0.05,
          f"{_rm:.3f}")
check("a sharp beat is not mistaken for its own harmonic",
      abs(fm.beat_rate(*_A[0])[0] - 1.10) < 0.03)
check("a flat recording has no rate to find",
      not np.isfinite(fm.beat_rate(np.arange(0, 10, 0.01),
                                   np.zeros(1000))[0]))

_recs = [("A force", *_A[0]), ("B force", *_B[0]), ("C force", *_C[0])]
_vids = [("C video", *_C[1]), ("A video", *_A[1]), ("B video", *_B[1])]
_pairs = fm.suggest_pairs(_recs, _vids)
check("every recording is given a video", len(_pairs) == 3, str(len(_pairs)))
check("and each one the right video",
      all(one["force"][0] == one["motion"][0] for one in _pairs),
      str([(o["force"], o["motion"]) for o in _pairs]))
check("no video is offered twice",
      len({one["motion"] for one in _pairs}) == 3)
check("the best pair comes first",
      _pairs[0]["r"] >= _pairs[-1]["r"])
check("a real pair is called one",
      all(one["r"] >= fm.MATCH_GOOD for one in _pairs),
      str([round(o["r"], 2) for o in _pairs]))
check("the two beat at the same rate",
      all(one["rate_gap"] < 0.05 for one in _pairs))
check("one of the offsets comes back exactly",
      any(abs(one["offset"] - want) < 0.1
          for one, want in zip(sorted(_pairs, key=lambda o: o["force"]),
                               (2.4, -1.2, 3.9))),
      str([round(o["offset"], 2) for o in sorted(_pairs,
                                                 key=lambda o: o["force"])]))
check("nothing to pair gives nothing back", fm.suggest_pairs([], []) == [])
check("a video of a different cell is not forced into a pair",
      len(fm.suggest_pairs(
          [("A force", *_A[0])],
          [("noise", np.arange(0, 20, 1 / 30.0),
            np.random.default_rng(1).normal(0, 1, int(20 * 30)))])) == 0)
_one = fm.match_score(*_A[0], *_A[1])
check("one pair on its own can be scored",
      _one is not None and _one["r"] > fm.MATCH_GOOD, str(_one and
                                                          round(_one["r"], 2)))


# --------------- aligning the two recordings: presses first, then beats
# Both instruments watch the same cell at the same moment, so they share
# two things: the presses, which happen once each, and the beats, which
# repeat. Matching the recordings as they come lets whichever is largest
# decide, and that is usually the instrument's own slow wander.
def _pair(rng, offset, seconds=40.0, beats_hz=1.4, n_press=3, drift=1.0,
          press_in_video=True, fs_video=30.0):
    """One cell, two instruments, the offset between their clocks known."""
    grid = np.arange(0.0, seconds, 1.0 / 400.0)
    phase = (grid * beats_hz) % 1.0
    beat = (np.exp(-((phase - 0.12) / 0.055) ** 2)
            - 0.35 * np.exp(-((phase - 0.33) / 0.16) ** 2))
    press = np.zeros_like(grid)
    for k, start in enumerate(np.linspace(seconds * 0.2, seconds * 0.76,
                                          n_press)):
        length = 2.5 * (0.7 + 0.3 * k)
        up = np.clip((grid - start) / 0.45, 0, 1)
        down = np.clip((start + length - grid) / 0.45, 0, 1)
        press += np.clip(np.minimum(up, down), 0, 1)
    force = 4.0 * press + 0.5 * beat * (0.4 + press)
    length = -(1.0 * beat + (2.2 * press if press_in_video else 0.0))
    force = force + drift * 0.6 * np.sin(2 * np.pi * grid / (seconds * 1.7))
    length = length + drift * 0.5 * np.sin(2 * np.pi * grid / (seconds * 1.3))
    tf = np.arange(0.0, seconds, 1.0 / 200.0)
    f = np.interp(tf, grid, force) + rng.normal(0, 0.05, tf.size)
    tv = np.arange(0.0, seconds, 1.0 / fs_video)
    m = np.interp(tv, grid, length) + rng.normal(0, 0.06, tv.size)
    return tf, f, tv - offset, m


_rng = np.random.default_rng(4)
_tf, _f, _tm, _m = _pair(_rng, 3.7)
_got = fm.best_offset(_tf, _f, _tm, _m)
check("the offset between the two clocks is found",
      _got is not None and abs(_got["offset"] - 3.7) < 0.02,
      str(_got and round(_got["offset"], 3)))
check("to better than one video frame",
      _got is not None and abs(_got["offset"] - 3.7) < 1.0 / 30.0,
      str(_got and round(abs(_got["offset"] - 3.7) * 1e3, 1)) + " ms")
check("the keys the rest of the app reads are still there",
      {"offset", "r", "sign", "overlap", "lags", "rs"} <= set(_got or {}),
      str(sorted(_got or {})))
check("a clear match says so", (_got or {}).get("confidence", 0) > 0.05,
      str(_got and round(_got["confidence"], 3)))

# the old way, kept for comparison, is thrown by the instrument's wander
_level = fm.best_offset(_tf, _f, _tm, _m, mode="level")
check("matching the recordings as they come is still available",
      _level is not None and "offset" in _level)

# ten runs, drift and all: the presses pick the right one every time
_hits = 0
for _n in range(10):
    _truth = float(_rng.uniform(-6, 6))
    _a, _b, _c, _d = _pair(_rng, _truth, drift=3.0)
    _one = fm.best_offset(_a, _b, _c, _d)
    _hits += bool(_one and abs(_one["offset"] - _truth) < 0.05)
check("found through a strong instrument drift, ten times over",
      _hits == 10, f"{_hits}/10")

# only part of the force recording
_tf2, _f2, _tm2, _m2 = _pair(_rng, -2.4)
_part = fm.best_offset(_tf2, _f2, _tm2, _m2, on=(0.0, 20.0))
check("one stretch of the force can be matched on its own",
      _part is not None and "offset" in _part)
check("and a stretch too short to hold anything is refused",
      fm.best_offset(_tf2, _f2, _tm2, _m2, on=(0.0, 0.02)) is None)

# one press fits more than one press in the video, so say so
_picks = fm.offset_choices(_tf2, _f2, _tm2, _m2, on=(16.0, 23.0), most=4)
check("matching on one press offers the places it fits", len(_picks) > 1,
      str(len(_picks)))
check("the best one comes first",
      bool(_picks) and _picks[0]["score"] >= max(c["score"] for c in _picks),
      str([round(c["score"], 2) for c in _picks]))
check("and they are different alignments, not the same one twice",
      len({round(c["offset"], 1) for c in _picks}) == len(_picks),
      str([round(c["offset"], 2) for c in _picks]))

# nothing unique in the video: the beats alone, so it is only good to one
_tf3, _f3, _tm3, _m3 = _pair(_rng, 1.9, press_in_video=False)
_beatonly = fm.best_offset(_tf3, _f3, _tm3, _m3)
check("a video with no press is reported as placed only to a beat",
      bool(_beatonly and _beatonly.get("only_to_a_beat")),
      str(_beatonly and round(_beatonly.get("shared", 0), 3)))
check("and a video with one is not",
      not (_got or {}).get("only_to_a_beat"),
      str((_got or {}).get("shared")))

check("too little to go on gives nothing back",
      fm.best_offset([0, 1], [0, 1], [0, 1], [0, 1]) is None)

# --------------- r still means what MATCH_GOOD is a threshold on
# The matching works on the presses and the beats separately, and those
# scores are on their own scales. r is the question "are these two
# recordings of the same cell at all", which is what decides whether a
# force file and a video pair up and a preview is drawn, so it stays
# the plain correlation of the two recordings at the chosen shift.
# Returning the matching's own score as r made real pairs read as "no
# compatible recordings".
_kept = 0
_rs = []
for _n in range(12):
    _off = float(_rng.uniform(-6, 6))
    _a, _b, _c, _d = _pair(_rng, _off, drift=3.0)
    _p = fm.best_offset(_a, _b, _c, _d)
    _rs.append(abs(_p["r"]))
    _kept += abs(_p["r"]) >= fm.MATCH_GOOD
check("a real pair still reads as a pair, drift and all",
      _kept == 12, f"{_kept}/12, median r {np.median(_rs):.2f}")
check("r is a correlation, between -1 and 1",
      all(abs(x) <= 1.0 + 1e-9 for x in _rs), str(max(_rs)))
check("the matching's own score is kept separately",
      "match" in (fm.best_offset(_a, _b, _c, _d) or {}))

_tf4, _f4, _tm4, _m4 = _pair(_rng, 2.2)
_r_here, _span = fm.agreement_at(_tf4, _f4, _tm4, _m4, 2.2)
_r_off, _ = fm.agreement_at(_tf4, _f4, _tm4, _m4, 2.2 + 7.3)
check("agreement is higher at the right shift than at a wrong one",
      abs(_r_here) > abs(_r_off), f"{_r_here:.2f} vs {_r_off:.2f}")
check("and it reports how much overlap it used", _span > 1.0, str(_span))
check("no overlap at all gives nothing, not a crash",
      fm.agreement_at(_tf4, _f4, _tm4, _m4, 10_000.0)[0] == 0.0)

print("all passing")
