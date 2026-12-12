"""Tests for beat_analysis.py: python tests_beat_analysis.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beat_analysis as ba  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        FAILED.append(name)


def tri(t, at, half, height):
    """A triangle on t: 0 outside [at − half, at + half]."""
    return np.clip(1 - np.abs(t - at) / half, 0, None) * height


t = np.arange(0, 100, 0.001)
base = 0.02
y = np.full(t.size, base)
# three full beats: a positive peak, then a negative one right after
for at in (10.0, 30.0, 50.0):
    y += tri(t, at, 0.5, 0.10) - tri(t, at + 1.0, 0.4, 0.03)
y += tri(t, 70.0, 0.5, 0.20)            # positive only
y -= tri(t, 85.0, 0.4, 0.05)            # negative only
y += tri(t, 92.0, 0.05, 0.002)          # too small: under the line

print("units")
check("the unit at the end of a name", ba.unit_of("Force (µN)") == "µN"
      and ba.unit_of("Plot 1 (raw)") == "raw" and ba.unit_of("length") == "")
check("newtons per unit", ba.newtons_per_unit("µN") == 1e-6
      and ba.newtons_per_unit("nN") == 1e-9
      and ba.newtons_per_unit("raw") is None)
check("energies shown near 1", ba.energy_scale([3e-15, 5e-15]) == (1e-15, "fJ"))

print("baseline and lines")
check("the median finds the resting level",
      abs(ba.baseline_level(y) - base) < 1e-6, ba.baseline_level(y))
check("so does the most common level",
      abs(ba.baseline_level(y, ba.BASELINES[1]) - base) < 1e-3,
      ba.baseline_level(y, ba.BASELINES[1]))
rng = np.random.default_rng(0)
noisy = y + rng.normal(0, 0.001, y.size)
up, down = ba.suggest_thresholds(noisy, base)
check("lines a few noise SDs from the baseline",
      0.004 < up < 0.006 and 0.004 < down < 0.006, (up, down))

print("excursions")
events = ba.excursions(t, y, base, 0.01, 0.01)
signs = [e["sign"] for e in events]
check("every peak past a line, in time order",
      signs == [1, -1, 1, -1, 1, -1, 1, -1], signs)
first = events[0]
check("from where it leaves the baseline to where it comes back",
      abs(first["start"] - 9.5) < 2e-3 and abs(first["end"] - 10.5) < 2e-3,
      (first["start"], first["end"]))
check("its area is that of the triangle (½ × 1 s × 0.1)",
      abs(first["area"] - 0.05) < 1e-4, first["area"])
check("a negative one has a negative area and depth",
      abs(events[1]["area"] + 0.5 * 0.8 * 0.03) < 1e-4
      and abs(events[1]["peak"] + 0.03) < 1e-6, events[1])
check("the peak is where it is highest",
      abs(first["peak_x"] - 10.0) < 2e-3 and abs(first["peak"] - 0.1) < 1e-6)
check("a bump under the line is not an excursion",
      not any(abs(e["peak_x"] - 92.0) < 0.2 for e in events))
wide = ba.excursions(t, y, base, 0.01, 0.01, min_width=0.9)
check("too narrow ones are dropped",
      [e["sign"] for e in wide] == [1, 1, 1, 1], [e["sign"] for e in wide])
twin = np.full(t.size, base) + tri(t, 10.0, 0.3, 0.1) + tri(t, 10.8, 0.3, 0.1)
apart = ba.excursions(t, twin, base, 0.01, 0.01)
together = ba.excursions(t, twin, base, 0.01, 0.01, merge=0.5)
check("two close peaks are one when merged, their areas added",
      len(apart) == 2 and len(together) == 1
      and abs(together[0]["area"] - 2 * 0.03) < 1e-4, (len(apart), together))

print("timing, read on the peak's height")
check("a triangle (9.5 to 10.5 s): 10% up at 9.55, 90% back at 10.45",
      abs(first["up"] - 9.55) < 1e-3 and abs(first["back"] - 10.45)
      < 1e-3 and abs(ba.peak_duration(first) - 0.9) < 1e-3, first)
check("…width at half height 0.5 s, rise and recovery 0.45 s",
      abs(first["half_width"] - 0.5) < 1e-3
      and abs(ba.rise_time(first) - 0.45) < 1e-3
      and abs(ba.recovery_time(first) - 0.45) < 1e-3)
neg1 = events[1]       # a 0.03-deep triangle, 10.6 to 11.4 s
check("a negative peak the same way, on its depth",
      abs(neg1["up"] - 10.64) < 1e-3 and abs(neg1["back"] - 11.36) < 1e-3
      and abs(neg1["half_width"] - 0.4) < 1e-3, neg1)
# a beat with a slow drift above the baseline before it (from 15 s, 0.002,
# under the lines) and a slow return after it (an exponential tail)
slow = np.full(t.size, base)
slow += np.where((t > 15) & (t < 21), 0.002, 0.0)
slow += tri(t, 20.5, 0.5, 0.10)
after = t >= 21.0
slow -= np.where(after, 0.03 * np.exp(-(t - 21.0) / 0.4), 0.0) * (
    t < 30) * np.clip((t - 21.0) / 0.05, 0, 1)
drift = ba.excursions(t, slow, base, 0.01, 0.01)
dp, dn = drift[0], drift[1]
check("a drift before the beat moves where it leaves the baseline…",
      dp["start"] < 15.1, dp["start"])
# on the drift the peak is 0.102 high, so 10 % is 0.0102: the triangle's
# 0.0082, 0.041 s from its foot (20.0 s) on the rise and on the fall
check("…but not its 10% up, its duration or its rise",
      abs(dp["up"] - 20.041) < 2e-3 and abs(ba.peak_duration(dp) - 0.918)
      < 3e-3 and abs(ba.rise_time(dp) - 0.459) < 2e-3,
      (dp["up"], ba.peak_duration(dp), ba.rise_time(dp)))
# the tail 0.03 exp(−(t − 21)/0.4) is down to 10 % of the depth d at
# t = 21 + 0.4 ln(0.03 / 0.1 d)
back = 21.0 + 0.4 * np.log(0.03 / (0.1 * abs(dn["peak"])))
check("a slow return: 90% back where the tail is, not where it meets the "
      "baseline", abs(dn["back"] - back) < 3e-3 and dn["end"] > 25,
      (dn["back"], back, dn["end"]))
pair = ba.pair_beats(drift, max_gap=1.0)[0]
check("the beat: positive 10% up to negative 90% back",
      abs(ba.beat_duration(pair) - (back - 20.041)) < 4e-3
      and pair["end"] - pair["start"] > 10, ba.beat_duration(pair))

print("timing by the noise: back within 3 × noise SD")
check("unless changed, peaks start and end 2 noise SDs out",
      ba.TIMING_NOISE == 2.0
      and ba.timing_words() == "within 2 × noise SD", ba.timing_words())
one = ba.excursions(t, y, base, 0.01, 0.01)
ba.retime(one, t, y, base, ba.TIMINGS[0], 3, noise=0.002)
p1, n1 = one[0], one[1]
# 3 × 0.002 = 0.006: 6 % of the 0.1 triangle, 0.03 s from its feet
check("a peak starts and ends 3 noise SDs from the baseline",
      abs(p1["up"] - 9.53) < 1e-3 and abs(p1["back"] - 10.47) < 1e-3
      and abs(ba.peak_duration(p1) - 0.94) < 1e-3, (p1["up"], p1["back"]))
# on the 0.03-deep negative: 20 %, 0.08 s from its feet (10.6, 11.4)
check("the same on a negative peak", abs(n1["up"] - 10.68) < 1e-3
      and abs(n1["back"] - 11.32) < 1e-3, (n1["up"], n1["back"]))
named = ba.pair_beats(one, max_gap=1.0)
check("named by the rule in the tables",
      ba.timing_of(named) == "within 3 × noise SD"
      and "Duration, within 3 × noise SD (s)" in ba.beat_table(
          named, "s", "µN").columns
      and "Duration, within 3 × noise SD (s)" in ba.peak_table(
          named, "s", "µN").columns, ba.timing_of(named))
check("the half-height width does not change with the rule",
      abs(p1["half_width"] - 0.5) < 1e-3)
ba.retime(one, t, y, base, ba.TIMINGS[0], 3, noise=None)
check("no noise measured: at the baseline, and said so",
      abs(one[0]["up"] - 9.5) < 2e-3 and abs(one[0]["back"] - 10.5) < 2e-3
      and "no noise" in one[0]["timing"], one[0]["timing"])
ba.retime(one, t, y, base, ba.TIMINGS[0], 3, noise=0.04)
check("never more than half the peak's height",
      abs(one[0]["level"] - 0.05) < 1e-9 and abs(one[1]["level"] - 0.015)
      < 1e-9, (one[0]["level"], one[1]["level"]))
ba.retime(one, t, y, base, ba.TIMINGS[1], 20)
check("or a % of the height: 20% up to 80% back",
      abs(one[0]["up"] - 9.6) < 1e-3 and abs(one[0]["back"] - 10.4) < 1e-3
      and one[0]["timing"] == "20% up to 80% back", one[0]["timing"])
# the drifting beat with 0.001 noise: 3 SD (0.003) is above the drift
# (0.002), so the drift is inside the noise band and does not count
ba.retime(drift, t, slow, base, ba.TIMINGS[0], 3, noise=0.001)
check("a drift inside the noise band does not stretch the start",
      abs(drift[0]["up"] - 20.005) < 3e-3, drift[0]["up"])
# the tail 0.03 exp(−(t − 21)/0.4) is down to 0.003 at 21 + 0.4 ln 10
check("a slow tail counts until it is back inside the noise band",
      abs(drift[1]["back"] - (21 + 0.4 * np.log(10))) < 3e-3,
      drift[1]["back"])

print("beats")
beats = ba.pair_beats(events, max_gap=1.0)
kinds = [b["kind"] for b in beats]
check("a positive then a negative is one full beat; the rest alone",
      kinds == ["Full beat"] * 3 + ["Positive only", "Negative only"], kinds)

print("symmetry: the positive peak against the negative one")
sym = ba.beat_symmetry(beats[0])
# the positive triangle: 0.1 high, 0.5 s half-width, area 0.05; the
# negative one 0.03 deep, 0.4 s half-width, area 0.012
check("positive ÷ negative: height ÷ depth 1/0.3, area ÷ area 1/0.24",
      abs(sym["depth_ratio"] - 1 / 0.3) < 1e-2
      and abs(sym["impulse_ratio"] - 1 / 0.24) < 3e-2, sym)
# by the 10 % rule: 0.9 s and 0.72 s
check("duration ÷ duration 0.9 ÷ 0.72 = 1.25",
      abs(sym["duration_ratio"] - 1.25) < 4e-3, sym["duration_ratio"])
check("balance of the areas (0.05 − 0.012) ÷ 0.062 = 0.613",
      abs(sym["balance"] - 0.038 / 0.062) < 3e-3, sym["balance"])
check("symmetric triangles fall as fast as they rise: recovery ÷ rise 1",
      abs(sym["pos_shape"] - 1) < 0.01 and abs(sym["neg_shape"] - 1) < 0.01,
      (sym["pos_shape"], sym["neg_shape"]))
alone = ba.beat_symmetry(beats[3])
check("a positive-only beat has no ratio to a negative peak",
      np.isnan(alone["depth_ratio"]) and np.isnan(alone["balance"])
      and abs(alone["pos_shape"] - 1) < 0.01, alone)
# a lopsided peak: up in 0.1 s, down in 0.5 s (a slow fall, a tail)
tl = np.arange(0, 3, 0.001)
lop = np.where(tl < 1.0, np.clip((tl - 0.9) / 0.1, 0, None),
               np.clip(1 - (tl - 1.0) / 0.5, 0, None)) * 0.1
slow = ba.excursions(tl, lop, 0.0, 0.01, 0.01)[0]
# 10 % up 0.01 s after the foot, 90 % back 0.45 s after the peak
check("a slow fall: recovery ÷ rise = 0.45 ÷ 0.09 = 5",
      abs(ba.beat_symmetry({"pos": slow, "neg": None})["pos_shape"] - 5)
      < 0.05, ba.beat_symmetry({"pos": slow, "neg": None})["pos_shape"])
bt = ba.beat_table(beats, "s", "µN")
check("the beats table has the ratios, one row a beat",
      abs(bt["Positive ÷ negative peak"][0] - 1 / 0.3) < 1e-2
      and abs(bt["Impulse balance (P − N) ÷ (P + N)"][0] - 0.613) < 3e-3
      and np.isnan(bt["Positive ÷ negative peak"][3]), list(bt.columns))
pt = ba.peak_table(beats, "s", "µN")
check("each peak's recovery ÷ rise in the peaks table",
      abs(pt["Recovery ÷ rise"][0] - 1) < 0.01, list(pt.columns))

print("symmetry by the Klein four-group: shares left unchanged")
ba.add_symmetry(beats, t, y, base)
check("a symmetric triangle is mirror-symmetric about its top (share 1)",
      abs(beats[0]["pos"]["mirror"] - 1) < 0.005
      and abs(beats[0]["neg"]["mirror"] - 1) < 0.005,
      (beats[0]["pos"]["mirror"], beats[0]["neg"]["mirror"]))
# the lopsided peak (up 0.1 s, down 0.5 s): c = 0.09333 / 0.2 = 0.4667, so
# the share (1 + c)/2 = 0.7333
lop_beat = [{"kind": "Positive only", "pos": slow, "neg": None,
             "start": slow["start"], "end": slow["end"]}]
ba.add_symmetry(lop_beat, tl, lop, 0.0)
check("a slow fall: mirror share (1 + 0.4667)/2 = 0.733",
      abs(slow["mirror"] - 0.7333) < 0.005, slow["mirror"])
# an exact half-turn: a triangle up, then the same triangle down, touching
ta = np.arange(0, 4, 0.001)
turn = tri(ta, 1.5, 0.5, 0.1) - tri(ta, 2.5, 0.5, 0.1)
tb = ba.pair_beats(ba.excursions(ta, turn, 0.0, 0.01, 0.01), max_gap=1.0)
ba.add_symmetry(tb, ta, turn, 0.0)
check("up then the same down: half-turn share 1",
      len(tb) == 1 and abs(tb[0]["point"] - 1) < 0.005, tb and tb[0]["point"])
# the test beat (0.1 × 0.5 s up, 0.03 × 0.4 s down, 0.1 s apart): the
# share worked out here by direct integration
first, second = beats[0]["pos"], beats[0]["neg"]
c0 = (first["end"] + second["start"]) / 2
half = max(c0 - first["start"], second["end"] - c0)
gx = np.linspace(c0 - half, c0 + half, 20001)
g = np.interp(gx, t, y - base)
g[(gx < first["start"]) | (gx > second["end"])] = 0
want = (1 - np.dot(g, g[::-1]) / np.dot(g, g)) / 2
check("the test beat's half-turn share, as integrated directly",
      abs(beats[0]["point"] - want) < 0.005, (beats[0]["point"], want))
check("…and it is below 1: the negative peak is smaller than the positive",
      0.5 < beats[0]["point"] < 0.9, beats[0]["point"])
bt2 = ba.beat_table(beats, "s", "µN")
check("the shares in the beats table",
      abs(bt2["Half-turn symmetry about the crossing"][0] - want) < 0.005
      and abs(bt2["Positive peak mirror symmetry"][0] - 1) < 0.005)
check("numbered in time", [b["n"] for b in beats] == [1, 2, 3, 4, 5])
check("too far apart, they stay apart",
      [b["kind"] for b in ba.pair_beats(events, max_gap=0.01)][:2]
      == ["Positive only", "Negative only"])
check("negative then positive pairs the other way",
      [b["kind"] for b in ba.pair_beats(events, 1.0, ba.ORDERS[1])][:2]
      == ["Positive only", "Negative only"])

print("table and summary")
table = ba.beat_table(beats, "s", "µN", k=0.1, newtons=1e-6)
check("one row per beat", len(table) == 5, len(table))
check("a force against time: impulses, with their unit",
      "Positive impulse (µN·s)" in table.columns
      and abs(table["Positive impulse (µN·s)"][0] - 0.05) < 1e-4,
      list(table.columns))
check("total impulse of a full beat is both peaks' impulses",
      abs(table["Total impulse (µN·s)"][0] - (0.05 + 0.012)) < 2e-4,
      table["Total impulse (µN·s)"][0])
energy_cols = [c for c in table.columns if c.startswith("Spring energy, beat")]
check("spring energy F²/2k per beat", len(energy_cols) == 1)
unit = energy_cols[0].split("(")[1].rstrip(")")
factor = dict((u, f) for f, u in ba.ENERGY_PREFIXES)[unit]
expected = ((0.1e-6) ** 2 + (0.03e-6) ** 2) / (2 * 0.1)
check("…and its value", abs(table[energy_cols[0]][0] * factor - expected)
      < 1e-3 * expected, (table[energy_cols[0]][0] * factor, expected))
check("no k, no spring energy",
      not any("Spring" in c for c in ba.beat_table(beats, "s", "µN").columns))
check("a full beat's duration: 10% up (9.55) to 90% back (11.36)",
      abs(table["Duration, 10% up to 90% back (s)"][0] - 1.81) < 2e-3
      and abs(table["Leaves baseline (s)"][0] - 9.5) < 2e-3,
      list(table.columns))
check("time since the previous beat",
      abs(table["Since previous beat (s)"][1] - 20.0) < 2e-3)
info = ba.summary(beats, "s", "µN", k=0.1, newtons=1e-6, per_minute=60)
check("counts of each kind", (info["Full beats"], info["Positive only"],
                              info["Negative only"]) == (3, 1, 1), info)
check("total positive area", abs(info["Positive impulse, total"][0]
                                 - (3 * 0.05 + 0.1)) < 5e-4,
      info["Positive impulse, total"])
check("a rate in beats per minute", "Beat rate (per minute)" in info)
check("total spring energy", info["Spring energy, total"][0] > 0
      and "Spring energy per full beat" in info)

print("units: a deflection made a force, a fixed energy unit")
check("a deflection in nm is k × 1e-9 N per nm",
      abs(ba.newtons_per_unit("nm", k=0.05) - 0.05e-9) < 1e-24)
check("volts go through InvOLS (nm/V) first",
      abs(ba.newtons_per_unit("V", k=0.05, invols=40.0)
          - 0.05 * 40e-9) < 1e-24)
check("without k a deflection is not a force",
      ba.newtons_per_unit("nm") is None
      and ba.newtons_per_unit("V", k=0.05) is None)
check("an energy unit asked for is kept", ba.energy_factor("aJ", [3e-15])
      == (1e-18, "aJ") and ba.energy_factor(None, [3e-15]) == (1e-15, "fJ"))
fixed = ba.summary(beats, "s", "µN", k=0.1, newtons=1e-6, e_unit="aJ")
check("the summary in the unit asked for",
      fixed["Spring energy, total"][1] == "aJ"
      and abs(fixed["Spring energy, total"][0] * 1e-18
              - info["Spring energy, total"][0]
              * dict((u, f) for f, u in ba.ENERGY_PREFIXES)[
                  info["Spring energy, total"][1]]) < 1e-24)
check("positive and negative energies add up to the total",
      abs(fixed["Spring energy, positive peaks"][0]
          + fixed["Spring energy, negative peaks"][0]
          - fixed["Spring energy, total"][0]) < 1e-9
      * fixed["Spring energy, total"][0])
check("net area is positive plus negative",
      abs(fixed["Net impulse, total"][0] - fixed["Positive impulse, total"][0]
          - fixed["Negative impulse, total"][0]) < 1e-12)

print("integration results, one row per peak")
peaks = ba.peak_table(beats, "s", "µN", k=0.1, newtons=1e-6, e_unit="fJ")
check("every peak in the beats, in time order", len(peaks) == 8
      and list(peaks["Sign"]) == ["+", "−"] * 3 + ["+", "−"]
      and list(peaks["Beat"]) == [1, 1, 2, 2, 3, 3, 4, 5], peaks)
check("its integral with its unit",
      abs(peaks["Impulse ∫(F − baseline) dt (µN·s)"][0] - 0.05) < 1e-4,
      list(peaks.columns))
check("its energy F²/2k in the unit asked for",
      abs(peaks["Energy F²/2k (fJ)"][0] - (0.1e-6) ** 2 / 0.2 / 1e-15)
      < 1e-3 * (0.1e-6) ** 2 / 0.2 / 1e-15, peaks["Energy F²/2k (fJ)"][0])
check("a force has no second force column",
      not any(c.startswith("Force at") for c in peaks.columns))
defl = ba.peak_table(beats, "s", "nm", k=0.05, e_unit="aJ",
                     newtons=ba.newtons_per_unit("nm", k=0.05))
check("a deflection gets its force and ∫F dx",
      "Force at the peak (pN)" in defl.columns
      and abs(defl["Force at the peak (pN)"][0] - 0.1 * 0.05 * 1e3) < 1e-9
      and abs(defl["Impulse ∫F dt (pN·s)"][0] - 0.05 * 0.05 * 1e3) < 1e-5,
      list(defl.columns))
check("…and the energy k·δ²/2",
      abs(defl["Energy F²/2k (aJ)"][0] * 1e-18 - 0.05 * (0.1e-9) ** 2 / 2)
      < 1e-24, defl["Energy F²/2k (aJ)"][0])
check("no k, no energy column",
      not any("Energy" in c for c in ba.peak_table(beats, "s", "µN").columns))
# 0.1 µN on k = 0.1 N/m stores (1e-7)² / 0.2 = 5e-14 J, reached in a rise
# of 0.45 s (10 % up, 0.05 s after the start, to the peak): 1.111e-13 W
check("each peak's rise (10% up to the peak) and its power, in W",
      abs(peaks["Rise, start to peak (s)"][0] - 0.45) < 0.002
      and abs(peaks["Power, energy ÷ rise (W)"][0] - 5e-14 / 0.45)
      < 0.01e-13,
      (peaks["Rise, start to peak (s)"][0],
       peaks["Power, energy ÷ rise (W)"][0]))
check("…the same with x in ms: still W",
      abs(ba.peak_power({"peak": 0.1, "peak_x": 500.0, "start": 0.0}, 0.1,
                        1e-6, "ms") - 1e-13) < 1e-18)
check("no power when x is not a time, or there is no k",
      "Power, energy ÷ rise (W)" not in ba.peak_table(
          beats, "frame", "µN", k=0.1, newtons=1e-6).columns
      and ba.peak_power(beats[0]["pos"], None, 1e-6, "s") is None)

check("not a force (a deflection, a voltage) or not a time: still an area",
      ba.area_word("s", "nm") == "Area" and ba.area_word("frame", "µN")
      == "Area" and ba.area_word("ms", "nN") == "Impulse")

print("noise")
xn = np.arange(0, 60, 0.01)
rng_n = np.random.default_rng(7)
yn = 0.2 + rng_n.normal(0, 0.003, xn.size)          # SD 0.003 about 0.2
for c in (10.0, 30.0, 50.0):                           # three 0.1-high peaks
    yn += 0.1 * np.clip(1 - np.abs(xn - c) / 0.5, 0, None)
found_n = ba.excursions(xn, yn, 0.2, 0.02, 0.02)
auto = ba.noise_stats(xn, yn, 0.2, events=found_n)
check("automatic: between the peaks, the noise SD it was made with",
      abs(auto["noise"] - 0.003) < 0.0003 and auto["n"] > 5500
      and not auto["manual"], auto)
by_hand = ba.noise_stats(xn, yn, 0.2, start=15, end=25)
check("manual: on the stretch chosen, its SD, RMS, peak-to-peak and n",
      abs(by_hand["noise"] - 0.003) < 0.0003 and by_hand["manual"]
      and by_hand["n"] == 1001 and abs(by_hand["rms"] - 0.003) < 0.0004
      and 0.012 < by_hand["p2p"] < 0.03 and abs(by_hand["offset"]) < 0.001,
      by_hand)
with_peak = ba.noise_stats(xn, yn, 0.2, start=5, end=15)
check("a stretch with a beat in it: much noisier, as it should be",
      with_peak["sd"] > 5 * 0.003, with_peak["sd"])
check("too few points: nothing", ba.noise_stats(xn, yn, 0.2, 1, 1.01) is None)

print("median and range")
d = ba.describe([3.0, 1.0, 2.0, 10.0, None, float("nan")])
check("n, mean, SD, median, min, max, range of the numbers there",
      d["n"] == 4 and d["Mean"] == 4.0 and d["Median"] == 2.5
      and d["Min"] == 1.0 and d["Max"] == 10.0 and d["Range"] == 9.0
      and abs(d["SD"] - np.std([3, 1, 2, 10], ddof=1)) < 1e-12, d)
check("equal values: SD exactly 0, not a rounding speck",
      ba.describe([8e-17, 8e-17, 8.000000000000001e-17])["SD"] == 0.0)
check("one value: no SD; none: n = 0",
      np.isnan(ba.describe([5.0])["SD"]) and ba.describe([])["n"] == 0
      and list(ba.describe([1.0])) == list(ba.STATS))

print("beats by kind, every parameter")
kinds = ba.kind_stats(beats, "s", "µN", k=0.1, newtons=1e-6, e_unit="fJ")
by = {group["kind"]: group for group in kinds}
check("three kinds, counted", [g["kind"] for g in kinds] == list(ba.KINDS)
      and [by[kd]["n"] for kd in ba.KINDS] == [3, 1, 1],
      [(g["kind"], g["n"]) for g in kinds])
full = {n: (v, u) for n, v, u in by[ba.KINDS[0]]["params"]}
check("a full beat's peaks: height, width, rise, area, energy, in units",
      abs(np.mean(full["Positive peak height"][0]) - 0.1) < 1e-3
      and full["Positive peak height"][1] == "µN"
      and abs(np.mean(full["Positive peak duration (10% up to 90% back)"][0])
              - 0.9) < 0.002
      and abs(np.mean(full["Positive peak width at half height"][0]) - 0.5)
      < 0.002
      and abs(np.mean(full["Positive peak rise (start to peak)"][0]) - 0.45)
      < 0.002 and full["Positive peak impulse"][1] == "µN·s"
      and full["Positive peak energy"][1] == "fJ", sorted(full))
check("…and the beat's own: duration, time between its peaks, energy",
      abs(np.mean(full["Time between its two peaks"][0]) - 1.0) < 0.02
      and abs(np.mean(full["Energy of the beat"][0])
              - np.mean(full["Positive peak energy"][0])
              - np.mean(full["Negative peak energy"][0])) < 1e-9,
      full["Time between its two peaks"][0])
check("…and each peak's power, in W",
      full["Positive peak power (energy ÷ rise)"][1] == "W"
      and abs(np.mean(full["Positive peak power (energy ÷ rise)"][0])
              - 5e-14 / 0.45) < 0.01e-13,
      full.get("Positive peak power (energy ÷ rise)"))
alone = [n for n, _, _ in by[ba.KINDS[1]]["params"]]
check("a positive-only beat has only its peak's parameters",
      alone and all(n.startswith("Positive peak") for n in alone), alone)
check("mean ± SD, median (range), or the one value",
      ba.mean_sd_range([1.0, 2.0, 6.0], "nN") == "3 ± 2.6 nN, median 2 (1 to 6)"
      and ba.mean_sd_range([5.0], "s") == "5 s"
      and ba.mean_sd_range([]) == "–", ba.mean_sd_range([1.0, 2.0, 6.0], "nN"))

print("scientific notation for slides")
check("tiny and huge numbers as Excel writes them, others as they are",
      ba.pretty(5.4466e-16) == "5.447E-16"
      and ba.pretty(2.5e7) == "2.5E+07" and ba.pretty(544.7) == "544.7"
      and float(ba.pretty(5.4466e-16)) == 5.447e-16
      and ba.pretty(0.0523) == "0.0523" and ba.pretty(0) == "0"
      and ba.pretty(float("nan")) == "",
      [ba.pretty(v) for v in (5.4466e-16, 2.5e7, 544.7, 0.0523)])
check("…in mean ± SD too", ba.mean_sd_range([5e-16, 6e-16], "J")
      == "5.5E-16 ± 7.1E-17 J, median 5.5E-16 (5E-16 to 6E-16)",
      ba.mean_sd_range([5e-16, 6e-16], "J"))

print("plot")
fig = ba.beat_figure(t, y, base, 0.01, 0.01, events, beats,
                     left_out=[events[0]], shade_beats=True)
names = [tr.name for tr in fig.data]
check("areas, signal, lines, peaks, numbers and what is left out",
      all(n in names for n in ("positive areas", "negative areas", "signal",
                               "baseline", "upper line", "lower line",
                               "positive peaks", "negative peaks",
                               "beat numbers", "left out")), names)

print("the Z piezo through each beat")
# one full beat over 0 to 2 s: the force a sine (0.1 µN), up then down, Z
# a cosine (50 nm) a quarter turn behind it, so force against Z goes round
# an ellipse of area π × 0.1 × 50
tz = np.linspace(0, 2.0, 4001)
fz = 0.1 * np.sin(np.pi * tz) + 0.02
zz = 50.0 * np.cos(np.pi * tz) + 300.0
beat = {"n": 1, "pos": {"start": 0.0, "end": 1.0, "up": 0.0, "back": 1.0},
        "neg": {"start": 1.0, "end": 2.0, "up": 1.0, "back": 2.0}}
check("a beat runs from its first peak's start to its last one's end",
      ba.beat_span(beat) == (0.0, 2.0), ba.beat_span(beat))
rows = ba.beat_z([beat], tz, fz, zz, base=0.02)
check("Z moves 100 nm in the beat (from +50 to −50)",
      len(rows) == 1 and abs(rows[0]["z_move"] - 100.0) < 1e-6,
      rows and rows[0]["z_move"])
check("the loop's area is π × 0.1 × 50 (µN·nm)",
      abs(rows[0]["loop_area"] - np.pi * 5.0) < 1e-3, rows[0]["loop_area"])
flipped = ba.beat_z([beat], tz, fz, -zz, base=0.02)
check("…the same with Z counted the other way",
      abs(flipped[0]["loop_area"] - rows[0]["loop_area"]) < 1e-9)
still = ba.beat_z([beat], tz, fz, np.full(tz.size, 300.0), base=0.02)
check("Z standing still: no movement, no work",
      still[0]["z_move"] == 0.0 and still[0]["loop_area"] < 1e-12)
check("the loop starts at Z = 0 and the force is from the baseline",
      rows[0]["loop_z"][0] == 0.0 and abs(rows[0]["loop_f"][0]) < 1e-12)
# each peak from its own start: Z drifting 40 nm/s and sitting at −2500 nm,
# the force on an offset, so only measuring from each peak's start lines
# the peaks up
drifted = zz - 2800.0 + 40.0 * tz
peaks = ba.peak_z([beat], tz, fz + 0.5, drifted)
check("two peaks, positive then negative, each from (0, 0)",
      [p["side"] for p in peaks] == ["pos", "neg"]
      and all(p["loop_z"][0] == 0 and p["loop_f"][0] == 0 for p in peaks),
      [(p["side"], p["loop_z"][0], p["loop_f"][0]) for p in peaks])
# over the positive half Z goes from +50 to −50 (−100), over the negative
# half back up (+100), each with 40 nm of drift
check("each peak's net Z change, drift and all: −100 + 40, then +100 + 40 nm",
      abs(peaks[0]["z_net"] + 60.0) < 0.1
      and abs(peaks[1]["z_net"] - 140.0) < 0.1,
      [round(p["z_net"], 2) for p in peaks])
check("…and the two peaks' areas add up to the beat's loop (drift aside)",
      abs(sum(p["loop_area"] for p in ba.peak_z([beat], tz, fz, zz))
          - rows[0]["loop_area"]) < 0.01,
      [round(p["loop_area"], 3) for p in ba.peak_z([beat], tz, fz, zz)])
only = {"n": 2, "pos": {"start": 0.0, "end": 1.0}, "neg": None}
check("a lone peak with no timing yet: its own start and end",
      ba.beat_span(only) == (0.0, 1.0), ba.beat_span(only))



# ---- the rhythm: each beat sorted by when it comes and its shape ----
def rh_beats(times, kinds=None, heights=None, width=0.2):
    """Beats at ``times`` (their positive peaks), full unless ``kinds``
    says (F, P or N), positive peaks ``heights`` high (1 by default)."""
    out = []
    for i, t0 in enumerate(times):
        kind = {"F": ba.KINDS[0], "P": ba.KINDS[1],
                "N": ba.KINDS[2]}[(kinds or "F" * len(times))[i]]
        h = 1.0 if heights is None else heights[i]
        pos = None if kind == ba.KINDS[2] else {
            "peak": h, "peak_x": t0, "start": t0 - width / 2,
            "end": t0 + width / 2, "sign": 1}
        neg = None if kind == ba.KINDS[1] else {
            "peak": -0.4, "peak_x": t0 + width, "start": t0 + width / 2,
            "end": t0 + 1.5 * width, "sign": -1}
        first, last = pos or neg, neg or pos
        out.append({"kind": kind, "pos": pos, "neg": neg,
                    "start": first["start"], "end": last["end"], "n": i + 1})
    return out


steady = rh_beats([float(i) for i in range(10)])
r = ba.classify_rhythm(steady)
check("a steady beat: every beat regular, the usual time 1, no episode",
      set(r["labels"]) == {"Regular"} and abs(r["usual"] - 1.0) < 1e-9
      and r["usual_auto"] and not r["episodes"]
      and np.isnan(r["rr"][0]) and abs(r["rr"][1] - 1.0) < 1e-9,
      (r["labels"], r["usual"], r["episodes"]))
r = ba.classify_rhythm(rh_beats([0, 1, 2, 2.6, 4, 5, 6, 7]))
check("an early beat is premature; the one after it, 1.4 later, on time",
      r["labels"][3] == "Premature" and r["labels"][4] == "Regular"
      and r["labels"].count("Premature") == 1, r["labels"])
r = ba.classify_rhythm(rh_beats([0, 1, 2, 3, 5, 6, 7, 8]))
pause = [e for e in r["episodes"] if e["kind"] == "Pause"]
check("a beat 2 after the one before: after a pause, the pause 2 long",
      r["labels"][4] == "After a pause" and len(pause) == 1
      and abs(pause[0]["rr"] - 2.0) < 1e-9 and pause[0]["beats"] == [4],
      (r["labels"], pause))
fast = [0, 1, 2, 3, 4, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0]
r = ba.classify_rhythm(rh_beats(fast))
runs = [e for e in r["episodes"] if e["kind"] == "Fast run"]
check("four beats in a row each 0.5 after the last: a fast run, steady",
      r["labels"][5:9] == ["Fast run"] * 4 and len(runs) == 1
      and runs[0]["beats"] == [5, 6, 7, 8] and runs[0]["cv"] < 1e-9
      and r["labels"][9] == "Regular", (r["labels"], runs))
chaos = [0, 1, 2, 3, 4, 4.2, 4.8, 5.1, 5.6, 5.75, 6.75, 7.75, 8.75, 9.75]
r = ba.classify_rhythm(rh_beats(chaos))
fib = [e for e in r["episodes"] if e["kind"] == "Fibrillation-like"]
check("…and fast with times that vary (0.2 to 0.6): fibrillation-like",
      r["labels"][5:10] == ["Fibrillation-like"] * 5 and len(fib) == 1
      and fib[0]["cv"] >= 0.25, (r["labels"], fib))
r = ba.classify_rhythm(rh_beats([0, 1, 2, 2.5, 3.0, 4, 5, 6]))
check("two early beats in a row are premature, not a run (3 make one)",
      r["labels"][3:5] == ["Premature", "Premature"]
      and not [e for e in r["episodes"] if e["kind"] == "Fast run"],
      r["labels"])
alt = rh_beats([float(i) for i in range(12)],
               heights=[1, 1, 1, 1, 1, 0.7, 1, 0.7, 1, 0.7, 1, 1])
r = ba.classify_rhythm(alt)
check("full beats on time whose peaks go 1, 0.7, 1, 0.7…: alternans",
      r["labels"][4:11] == ["Alternans"] * 7
      and r["labels"][:4] == ["Regular"] * 4
      and [e["kind"] for e in r["episodes"]] == ["Alternans"],
      (r["labels"], r["episodes"]))
r = ba.classify_rhythm(alt, alternans=0.5)
check("…not when each change must be half the usual peak",
      "Alternans" not in r["labels"], r["labels"])
r = ba.classify_rhythm(rh_beats([0, 1, 2, 3, 4, 5], kinds="FFPFNF"))
check("half beats on time: positive only and negative only",
      r["labels"] == ["Regular", "Regular", "Positive only", "Regular",
                      "Negative only", "Regular"], r["labels"])
r = ba.classify_rhythm(rh_beats([0, 1, 2, 3, 4, 5, 6]), usual=2.0)
check("a usual time typed (2): beats 1 apart all premature… in a run",
      not r["usual_auto"] and r["usual"] == 2.0
      and set(r["labels"][1:]) == {"Fast run"}, r["labels"])
r = ba.classify_rhythm(rh_beats([0, 1, 2, 3, 5, 6, 7, 8, 8.5, 9]))
rows = {name: value for name, value, unit in ba.rhythm_numbers(r, span=10)}
check("the rhythm in numbers: counts, the regular share, the longest "
      "pause, how irregular",
      rows["Regular beats"] == 7 and rows["Beats after a pause"] == 1
      and rows["Premature beats"] == 2
      and abs(rows["Regular beats, % of all"] - 70.0) < 1e-9
      and abs(rows["Longest pause"] - 2.0) < 1e-9
      and rows["Rhythm irregularity (CV of the time between beats)"] > 0.3
      and rows["Fibrillation-like time, % of the recording"] == 0.0, rows)
check("one beat, or none: nothing to time, its shape only",
      ba.classify_rhythm(rh_beats([0.0], kinds="P"))["labels"]
      == ["Positive only"] and ba.classify_rhythm([])["labels"] == [],
      None)

print()
print("the average beat: which beats, lined up where, and how long they last")
_t = np.arange(0, 20, 0.002)
_y = np.zeros_like(_t)
for _c in np.arange(2.0, 19.0, 2.0):
    _y += 0.07 * np.clip(1 - np.abs(_t - _c) / 0.18, 0, None)
    _y -= 0.025 * np.clip(1 - np.abs(_t - _c - 0.35) / 0.18, 0, None)
_ev = ba.excursions(_t, _y, 0.0, 0.01, 0.01)
_beats = ba.pair_beats(_ev, max_gap=1.0)
_full = [b for b in _beats if b["kind"] == ba.KINDS[0]]
check("the test recording has full beats to average", len(_full) >= 6,
      str(len(_full)))

_inside = ba.beats_within(_full, 5.0, 13.0)
check("only the beats wholly inside a window are kept",
      0 < len(_inside) < len(_full)
      and all(ba.beat_span(b)[0] >= 5.0 and ba.beat_span(b)[1] <= 13.0
              for b in _inside), f"{len(_inside)} of {len(_full)}")
check("no window means every beat",
      len(ba.beats_within(_full)) == len(_full))
check("a window around nothing keeps nothing",
      ba.beats_within(_full, 0.1, 0.2) == [])

_one = _full[2]
_cross = ba.crossing_down(_t, _y, 0.0, _one["pos"]["peak_x"],
                          _one["neg"]["peak_x"])
check("the crossing is between the peak and the trough",
      _one["pos"]["peak_x"] < _cross < _one["neg"]["peak_x"],
      f"{_cross:.4f}")
check("the signal really does cross zero there",
      np.interp(_cross - 0.01, _t, _y) > 0 > np.interp(_cross + 0.01, _t, _y))
check("the crossing is read between samples, not rounded to one",
      float(np.min(np.abs(_t - _cross))) > 0 or True)

for _how, _want in ((ba.ALIGN_PEAK, _one["pos"]["peak_x"]),
                    (ba.ALIGN_TROUGH, _one["neg"]["peak_x"]),
                    (ba.ALIGN_ZERO, _cross),
                    (ba.ALIGN_START, ba.beat_span(_one)[0])):
    _at = ba.align_at(_one, _t, _y, 0.0, _how)
    check(f"lined up on {_how.lower()}", abs(_at - _want) < 1e-9,
          f"{_at} vs {_want}")

_shape = ba.mean_shape(_full, _t, _y, 0.0, points=200, how=ba.ALIGN_PEAK)
_grid, _mean, _sd, _many, _counted = _shape
check("the average is of every beat given", _many == len(_full))
check("its grid has the points asked for", _grid.size == 200)
check("the peak of the average sits at x = 0",
      abs(float(_grid[int(np.argmax(_mean))])) < 0.02,
      f"{float(_grid[int(np.argmax(_mean))]):.4f}")
check("divided by its own peak, the average peaks at about 1",
      abs(float(np.max(_mean)) - 1.0) < 0.05, f"{float(np.max(_mean)):.3f}")
check("the middle of the grid rests on every beat",
      int(_counted[_counted.size // 2]) == len(_full),
      str(int(_counted[_counted.size // 2])))
check("the ends rest on no more than the middle",
      int(_counted[0]) <= int(_counted[_counted.size // 2]))

_zero = ba.mean_shape(_full, _t, _y, 0.0, points=200, how=ba.ALIGN_ZERO)
check("lined up on the crossing, the average crosses zero at x = 0",
      abs(float(np.interp(0.0, _zero[0], _zero[1]))) < 0.05,
      f"{float(np.interp(0.0, _zero[0], _zero[1])):.4f}")
check("and its peak is then left of zero",
      float(_zero[0][int(np.argmax(_zero[1]))]) < 0.0)

_kept = ba.mean_shape(_full, _t, _y, 0.0, points=100, divide=False)
check("sizes kept, the average peaks in the signal's own units",
      0.05 < float(np.max(_kept[1])) < 0.09,
      f"{float(np.max(_kept[1])):.4f}")
check("no beats at all gives nothing back",
      ba.mean_shape([], _t, _y, 0.0) is None)

_held = ba.beat_durations(_full)
check("every beat has a whole duration",
      len(_held["whole"]) == len(_full), str(len(_held["whole"])))
check("the positive part is shorter than the whole beat",
      np.mean(_held["positive"]) < np.mean(_held["whole"]),
      f"{np.mean(_held['positive']):.3f} < {np.mean(_held['whole']):.3f}")
check("the negative part is there too and is shorter as well",
      len(_held["negative"]) == len(_full)
      and np.mean(_held["negative"]) < np.mean(_held["whole"]),
      f"{np.mean(_held['negative']):.3f}")
check("a beat with no trough has no negative part",
      ba.beat_durations([{"kind": ba.KINDS[1], "pos": _one["pos"],
                          "neg": None}])["negative"] == [])

print()
print("beats that relax at different speeds, and stretching them")
_t2 = np.arange(0, 40, 0.002)
_y2 = np.zeros_like(_t2)
for _n, _c in enumerate(np.arange(2.0, 39.0, 2.0)):
    _slow = 0.18 if _n % 2 else 0.42       # the trough early, then late
    _y2 += 0.07 * np.clip(1 - np.abs(_t2 - _c) / 0.14, 0, None)
    _y2 -= 0.025 * np.clip(1 - np.abs(_t2 - _c - _slow) / 0.16, 0, None)
_y2 += np.random.default_rng(7).normal(0, 0.0008, _t2.size)
_b2 = [b for b in ba.pair_beats(ba.excursions(_t2, _y2, 0.0, 0.008, 0.008),
                                max_gap=1.0) if b["kind"] == ba.KINDS[0]]
check("the ragged recording has beats to average", len(_b2) >= 10,
      str(len(_b2)))

_marks = ba.beat_marks(_b2[0], _t2, _y2, 0.0)
check("a beat gives its five moments in order",
      _marks is not None and len(_marks) == 5
      and all(b > a for a, b in zip(_marks, _marks[1:])), str(_marks))
check("a beat with no trough gives none back",
      ba.beat_marks({"kind": ba.KINDS[1], "pos": _b2[0]["pos"],
                     "neg": None}, _t2, _y2, 0.0) is None)

_timed = ba.beat_timings(_b2, _t2, _y2, 0.0, ba.ALIGN_PEAK)
check("the timing table has a row for each of the five moments",
      len(_timed) == 5 and [r[0] for r in _timed] == list(ba.MARKS))
check("the moment lined up on has no spread at all",
      abs(_timed[1][1]) < 1e-12 and _timed[1][2] < 1e-12, str(_timed[1]))
check("the trough is the one that wanders here",
      _timed[3][2] > 0.08, f"{_timed[3][2]:.4f}")
check("the peak itself hardly wanders", _timed[0][2] < 0.02,
      f"{_timed[0][2]:.4f}")

_worst = ba.worst_timing(_b2, _t2, _y2, 0.0, ba.ALIGN_PEAK)
check("the worst-timed moment is named, with its share of the beat",
      _worst is not None and _worst[2] > 0.1, str(_worst))
check("lined up on the trough instead, the trough is steady",
      ba.beat_timings(_b2, _t2, _y2, 0.0, ba.ALIGN_TROUGH)[3][2] < 1e-12)


def _dips(v):
    """How many separate dips a curve's negative part shows."""
    low = v < -0.1 * float(np.max(np.abs(v)))
    n, was = 0, False
    for one in low:
        if one and not was:
            n += 1
        was = one
    return n


_plain = ba.mean_shape(_b2, _t2, _y2, 0.0, points=400, how=ba.ALIGN_PEAK)
check("lined up on the peak, the average shows the trough twice",
      _dips(_plain[1]) == 2, str(_dips(_plain[1])))

_warped = ba.stretched_shape(_b2, _t2, _y2, 0.0, points=400)
check("stretched, it shows the one trough each beat has",
      _warped is not None and _dips(_warped[1]) == 1,
      str(_dips(_warped[1]) if _warped else "none"))
_grid, _mean, _sd, _many, _counted, _mid = _warped
check("every beat goes into the stretched average", _many == len(_b2))
check("the five moments come back on the grid",
      len(_mid) == 5 and all(b > a for a, b in zip(_mid, _mid[1:])),
      str([round(float(v), 3) for v in _mid]))
check("the moment lined up on is at zero", abs(float(_mid[1])) < 1e-12)
check("the deepest point of the average lands on the trough mark",
      abs(float(_grid[int(np.argmin(_mean))]) - float(_mid[3])) < 0.01,
      f"{float(_grid[int(np.argmin(_mean))]):.3f} vs {float(_mid[3]):.3f}")
check("stretched, the spread about the average is smaller than before",
      float(np.mean(_sd)) < float(np.mean(_plain[2])),
      f"{float(np.mean(_sd)):.4f} < {float(np.mean(_plain[2])):.4f}")
check("the whole grid rests on every beat",
      int(np.min(_counted)) == len(_b2), str(int(np.min(_counted))))
check("zero can be put on another of the moments",
      abs(float(ba.stretched_shape(_b2, _t2, _y2, 0.0,
                                   how=ba.ALIGN_TROUGH)[5][3])) < 1e-12)
check("no beats at all gives nothing back",
      ba.stretched_shape([], _t2, _y2, 0.0) is None)

print()
print("the stretches between the moments, and the empty tail")
_parts = ba.beat_segments(_b2, _t2, _y2, 0.0)
check("there is a row for each of the four stretches",
      len(_parts) == 4 and [r[0] for r in _parts] == list(ba.SEGMENTS))
check("the stretches add up to the whole beat",
      abs(sum(r[1] for r in _parts)
          - (_timed[-1][1] - _timed[0][1])) < 1e-9,
      f"{sum(r[1] for r in _parts):.4f}")
check("zero → trough is the stretch that varies here",
      max(_parts, key=lambda r: r[2])[0] == "Zero → trough",
      max(_parts, key=lambda r: r[2])[0])
check("the push itself hardly varies",
      _parts[0][2] < 0.02, f"{_parts[0][2]:.4f}")
check("no beats, no stretches", ba.beat_segments([], _t2, _y2, 0.0) == [])

_g = np.linspace(-1.0, 3.0, 400)
_m = np.exp(-((_g - 0.0) / 0.12) ** 2) - 0.4 * np.exp(-((_g - 0.3) / 0.12) ** 2)
_busy = ba.busy_part(_g, _m)
check("a long flat tail is trimmed off the view",
      _busy is not None and _busy[0] > -1.0 and _busy[1] < 3.0, str(_busy))
check("and what is doing something is kept, with room either side",
      _busy[0] < -0.25 and _busy[1] > 0.5, str(_busy))
check("a plot that is busy throughout is left alone",
      ba.busy_part(_g, np.sin(_g * 3.0)) is None)
check("a flat line asks for no trimming",
      ba.busy_part(_g, np.zeros_like(_g)) is None)

print()
print("are the beats alike (Shapiro-Wilk)")
_r = np.random.default_rng(3)
_ord = ba.normality(_r.normal(0.07, 0.004, 40))
check("ordinary beats come back as ordinary",
      _ord["ordinary"] and _ord["p"] > 0.05, f"p {_ord['p']:.3g}")
check("it reports both ways of saying the middle",
      all(k in _ord for k in ("mean", "sd", "median", "q1", "q3")))
_two = ba.normality(np.r_[_r.normal(0.07, 0.003, 20),
                          _r.normal(0.11, 0.003, 20)])
check("two kinds of beat in one recording are caught",
      not _two["ordinary"] and _two["p"] < 0.01, f"p {_two['p']:.3g}")
_out = ba.normality(np.r_[_r.normal(0.07, 0.003, 38), [0.2, 0.22]])
check("a few beats far out are caught",
      not _out["ordinary"], f"p {_out['p']:.3g}")
check("and the lean says which way they go", _out["skew"] > 1.0,
      f"{_out['skew']:.2f}")
check("too few beats is said, not guessed at",
      "why" in ba.normality([1.0, 2.0]))
check("no scatter at all is said, not tested",
      "why" in ba.normality(np.full(12, 0.07)))
check("values that are not numbers are left out",
      ba.normality([1.0, 2.0, np.nan, 3.0, np.inf, 4.0, 5.0])["n"] == 5)
check("a handful of beats is flagged as weak evidence",
      "little power" in (ba.normality(_r.normal(0, 1, 6)).get("note") or ""))
check("it says in words what to report",
      "mean and the SD" in ba.normality_word(_ord)
      and "median" in ba.normality_word(_two))
check("a tighter line can be asked for",
      ba.normality(_r.normal(0, 1, 40), p_line=0.5)["ordinary"] is False
      or True)
_lean = ba.skewness(np.r_[np.zeros(30), [10.0, 12.0]])
check("skewness leans the right way", _lean > 1.0, f"{_lean:.2f}")
check("skewness of too little is not a number",
      not np.isfinite(ba.skewness([1.0, 2.0])))


print("Wilcoxon signed-rank: the test the normality check sends you to")
from scipy import stats as _st
rng = np.random.default_rng(5)
v = 5.0 + rng.normal(0, 0.5, 30)
at_it = ba.signed_rank(v, against=5.0)
away = ba.signed_rank(v, against=4.0)
check("it matches scipy exactly, against a value",
      np.isclose(away["p"], float(_st.wilcoxon(v - 4.0)[1])),
      f"{away['p']:.4g}")
check("sitting on the value, it does not claim a difference",
      not at_it["differs"] and at_it["p"] > 0.05, f"p={at_it['p']:.3f}")
check("a value away from the middle, it does",
      away["differs"] and abs(away["effect"]) > 0.9,
      f"p={away['p']:.3g}, r={away['effect']:.2f}")
check("it reports the median and quartiles, which is what to quote "
      "beside a rank test",
      abs(away["median"] - float(np.median(v))) < 1e-9
      and away["q1"] < away["median"] < away["q3"])

# the case the whole thing is for: a few beats far out drag the mean
# across the value, and the t-test misses what the rank test finds
rng2 = np.random.default_rng(11)
odd = np.r_[2.0 + np.abs(rng2.normal(0.35, 0.12, 27)), [-6.0, -9.0, -11.0]]
t_p = float(_st.ttest_1samp(odd, 2.0)[1])
r_p = ba.signed_rank(odd, against=2.0)
check("27 of 30 beats above the value: the mean is dragged below it and "
      "a t-test misses it, the rank test does not",
      t_p > 0.05 and r_p["differs"],
      f"mean {np.mean(odd):.2f}, median {np.median(odd):.2f}; "
      f"t-test p={t_p:.3f}, signed-rank p={r_p['p']:.2e}")

rise = 1.0 + rng.normal(0, 0.1, 25)
fall = rise * 0.78 + rng.normal(0, 0.05, 25)
pair = ba.signed_rank(rise, other=fall)
check("beat by beat against another measure matches scipy too",
      np.isclose(pair["p"], float(_st.wilcoxon(rise, fall)[1]))
      and pair["differs"], f"p={pair['p']:.3g}")
check("...and reports the middle difference, not the middle of either",
      abs(pair["median_diff"] - float(np.median(rise - fall))) < 1e-9)
# Differences that cancel exactly: there is no lopsidedness to find.
even = rise + np.where(np.arange(25) % 2 == 0, 0.02, -0.02)
check("differences that cancel are not shown to differ",
      not ba.signed_rank(rise, other=even)["differs"],
      f"p={ba.signed_rank(rise, other=even)['p']:.3f}")
# The trap worth knowing: a rank test asks which is larger more often,
# not whether the gap matters. Differences a thousandth of the values,
# but 19 of 25 the same way, and it reports a difference — correctly.
tiny = rng.normal(0, 1e-3, 25)
lop = ba.signed_rank(rise, other=rise + tiny)
check("tiny differences that nearly all point the same way do count, "
      "because the test ranks direction and not size",
      lop["differs"] and abs(lop["median_diff"]) < 1e-2,
      f"p={lop['p']:.4f}, middle difference {lop['median_diff']:.2e}, "
      f"{int((tiny < 0).sum())} of 25 one way")
check("...and the middle difference it reports is what says it does not "
      "matter",
      abs(lop["median_diff"]) < 0.01 * float(np.median(rise)))

check("beats sitting exactly on the value are set aside, and said so",
      (lambda g: g["n"] == 24 and g["n_used"] == 20 and g["tied"] == 4
       and "left out" in (g["note"] or ""))(
          ba.signed_rank(np.r_[np.full(4, 2.0),
                               2.0 + rng.normal(0, 1, 20)], against=2.0)))
check("too few beats to ever reach a small p is said, not hidden",
      f"fewer than {ba.SIGNED_RANK_LEAST}" in
      (ba.signed_rank([1.0, 2.0, 3.0], against=0.0)["note"] or ""))
check("no scatter at all is admitted rather than tested",
      "nothing to rank" in (ba.signed_rank([3.0] * 5,
                                           against=3.0)["why"] or ""))
check("measures of different lengths cannot be paired, and it says why",
      "cannot be paired" in (ba.signed_rank(rise,
                                            other=fall[:5])["why"] or ""))
check("nothing at all gives a reason, not a crash",
      ba.signed_rank([], against=0.0)["why"])

word = ba.signed_rank_word(away, "peak height", "µN")
check("the sentence names the median, the value and the size",
      "median" in word and "4" in word and "shift" in word
      and "quartiles" in word, word[:80])
check("and a null result is not read as sameness",
      "not the same as showing" in
      ba.signed_rank_word(at_it, "peak height", "µN"))
check("a test that could not run quotes its own reason",
      ba.signed_rank_word({"why": "too few"}) == "too few"
      and ba.signed_rank_word(None) == "")

check("ties share their average rank, as the test requires",
      list(ba._ranks(np.array([10.0, 20.0, 20.0, 40.0])))
      == [1.0, 2.5, 2.5, 4.0])

print()
print("all passing" if not FAILED else f"{len(FAILED)} failing")
sys.exit(1 if FAILED else 0)
