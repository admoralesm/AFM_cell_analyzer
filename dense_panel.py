"""
The dense motion field, as a panel: seed it, run it, read it, draw it.

Four points tell you the cell moved. A few hundred tell you how: which
part of it shortened, by how much, when, and how evenly. This panel puts
a grid over the cell, hands it to dense_tracking, and shows what came
back -- a plot of the whole field over time, the field drawn on the frame
you are looking at, and both tables, with nothing sampled on the way.

It is a panel in the same sense as video_panel.py: app.py owns the video,
the frame reader and the plotting furniture and hands them over, so this
file holds the panel and nothing else.
"""
from __future__ import annotations

import pathlib
import tempfile

# The field's own colours, from the validated palette the plots use:
# one hue for a magnitude, two hues and a grey middle for a signed
# quantity. They are named here so a plot and the drawing on the frame
# cannot drift apart.
BLUE = "#257de0"
BLUE_SOFT = "rgba(37,125,224,0.18)"
ORANGE = "#f47230"
AQUA = "#00b894"
RED = "#ec4647"
INK = "#191919"
MUTED = "#666666"


class Panel:
    """What app.py owns, handed to the panel."""

    def __init__(self, **given):
        self.__dict__.update(given)

    def __getattr__(self, name):
        raise AttributeError(
            f"dense_panel was not given {name!r}. app.py passes the helpers "
            "this panel uses; add it to the dense_panel call.")


VIEWS = {
    "shortening": "Shortening of the whole field (%)",
    "speed": "Speed (median, with the middle half)",
    "strain": "Areal strain (median, with the middle half)",
    "displacement": "Displacement from the first frame",
    "rotation": "Rotation (degrees)",
    "coverage": "Points measured",
}
MODES = {"speed": "Speed", "strain": "Strain mesh", "plain": "Points only"}


def _signature(p, seeds, start, end, settings):
    return repr((p.dt.METHOD, p.motion_path, p.video_signature(),
                 int(start), int(end), len(seeds),
                 [round(float(v), 2) for v in seeds[:4].ravel()], settings))


def _theme(p, figure, y_title, title=None):
    """Every plot on this panel, dressed the same way."""
    figure.update_layout(
        height=360, margin=dict(l=70, r=20, t=36 if title else 14, b=52),
        title=title, hovermode="x unified", showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK, size=13))
    figure.update_xaxes(
        title_text="Time from the first tracked frame (s)", showline=True,
        linewidth=1, linecolor="#333", mirror=True, ticks="outside",
        gridcolor="#eeeeee", zeroline=False)
    figure.update_yaxes(
        title_text=y_title, showline=True, linewidth=1, linecolor="#333",
        mirror=True, ticks="outside", gridcolor="#eeeeee", zeroline=False)
    return figure


def _band_figure(p, t, middle, low, high, y_title, colour=BLUE,
                 fill=BLUE_SOFT, zero=False):
    """One series, with the spread across the cell behind it."""
    go, np = p.go, p.np
    figure = go.Figure()
    if low is not None and high is not None:
        keep = np.isfinite(low) & np.isfinite(high)
        if keep.any():
            figure.add_trace(go.Scatter(
                x=np.concatenate([t[keep], t[keep][::-1]]),
                y=np.concatenate([high[keep], low[keep][::-1]]),
                fill="toself", fillcolor=fill, line=dict(width=0),
                hoverinfo="skip", name="middle half of the cell"))
    kind = go.Scatter if len(t) <= 40000 else go.Scattergl
    figure.add_trace(kind(
        x=t, y=middle, mode="lines", name=y_title,
        line=dict(color=colour, width=2)))
    if zero:
        figure.add_hline(y=0, line_width=1, line_color="#bbbbbb")
    return _theme(p, figure, y_title)


# ================================================================ seeds ==
def _outline_polygon(p):
    """The cell outline the person drew, if it belongs to this video."""
    s = p.st.session_state
    outline = s.get("au_outline") or []
    video = (p.motion_path, p.video_signature())
    if len(outline) >= 3 and s.get("_afm_outline_video", video) == video:
        return p.np.asarray(outline, dtype=float), int(
            s.get("_afm_outline_frame", s.get("au_start", 0)))
    return None, None


def _seed_controls(p, frame_bgr, polygon):
    """Where the points go, and how many of them, with the picture."""
    st, np, dt = p.st, p.np, p.dt
    s = st.session_state
    c1, c2 = st.columns([1, 1])
    with c1:
        spacing = st.slider(
            "Point spacing (px)", int(dt.SPACING_MIN), int(dt.SPACING_MAX),
            key="df_spacing",
            help="How far apart the tracked points sit. Closer together is "
                 "a finer field and a longer run; the count is shown below.")
    with c2:
        margin = st.slider(
            "Keep the points inside the edge by (px)", 0, 30, key="df_margin",
            help="A point on the rim has half its window on the background, "
                 "where there is nothing of the cell to follow.")
    snap = st.checkbox(
        "Put each point on the nearest texture", key="df_snap",
        help="Optical flow needs something to hold on to. This moves each "
             "grid point to the strongest corner within a third of the "
             "spacing, and drops the ones that land on a flat patch.")
    box = None
    if polygon is None:
        x = st.slider("Field area – horizontal (%)", 0, 100, key="df_roi_x")
        y = st.slider("Field area – vertical (%)", 0, 100, key="df_roi_y")
        h, w = frame_bgr.shape[:2]
        box = (x[0] / 100 * (w - 1), y[0] / 100 * (h - 1),
               x[1] / 100 * (w - 1), y[1] / 100 * (h - 1))
    grey = dt.prepare(frame_bgr, float(s.get("df_contrast", 1.0)))
    try:
        seeds = dt.seed_grid(grey, polygon=polygon, box=box, spacing=spacing,
                             margin=margin, snap=snap)
    except ValueError as exc:
        st.warning(str(exc))
        return None
    picture = frame_bgr.copy()
    for x0, y0 in seeds:
        dt.cv2.circle(picture, (int(round(x0)), int(round(y0))), 2,
                      (224, 140, 51), -1, dt.cv2.LINE_AA)
    if polygon is not None:
        dt.cv2.polylines(
            picture, [np.round(polygon).astype(np.int32)], True,
            (148, 184, 0), 1, dt.cv2.LINE_AA)
    st.image(picture[:, :, ::-1], **p.STRETCH,
             caption=f"{len(seeds)} points at {spacing} px spacing")
    return seeds


# ================================================================ panel ==
def dense_panel(**given):
    """The whole dense-field panel."""
    p = Panel(**given)
    st, np, dt = p.st, p.np, p.dt
    s = st.session_state
    for key, value in (("df_spacing", 14), ("df_margin", 6), ("df_snap", True),
                       ("df_contrast", 1.0), ("df_window", 21),
                       ("df_levels", 3), ("df_fb", 1.0), ("df_reference", True),
                       ("df_trails", 20), ("df_arrows", True),
                       ("df_mode", "speed"), ("df_view", "shortening"),
                       ("df_roi_x", (0, 100)), ("df_roi_y", (0, 100)),
                       ("df_neighbours", 6), ("df_every", 1)):
        s.setdefault(key, value)

    st.subheader("🕸️ Dense motion field")
    st.caption(
        "Hundreds of points on the cell, every one of them followed through "
        "every frame. It measures what four points cannot: where the cell "
        "shortened, by how much, and how evenly.")

    polygon, outline_frame = _outline_polygon(p)
    start = int(p.clamp_int(outline_frame if outline_frame is not None
                            else s.get("df_start", 0), 0, p.last))
    st.markdown("**1 · Where the points go**")
    if polygon is not None:
        st.caption(f"Your cell outline on frame {start} is the area. "
                   "Draw a different one above to change it.")
    else:
        st.caption("No cell outline is selected for this video, so the "
                   "points go in a rectangle. Draw an outline above for a "
                   "field that follows the cell's shape.")
        start = int(st.number_input("Reference frame", 0, int(p.last), start,
                                    step=1, key="df_start"))
    frame_bgr = p.motion_frame(p.motion_path, p.video_signature(), start)
    if frame_bgr is None:
        st.error(f"Could not read frame {start}.")
        return
    seeds = _seed_controls(p, frame_bgr, polygon)
    if seeds is None:
        return

    st.markdown("**2 · How far to read**")
    s["df_end"] = int(p.clamp_int(s.get("df_end") or p.last, start, p.last))
    end = (int(st.slider("Read to frame", int(start), int(p.last),
                         key="df_end"))
           if p.last > start else int(start))
    span = end - start + 1
    # Measured at about 4 ms a frame for 45 points on this machine, and
    # it scales with both; a rough figure beats a progress bar that starts
    # with no idea how long it will run.
    seconds = span * (0.004 + 0.00006 * len(seeds))
    about = (f"{seconds:.0f} s" if seconds < 90
             else f"{seconds / 60:.0f} min")
    st.caption(f"{span:,} frames · {span / p.fps:.2f} s of video · "
               f"{span * len(seeds):,} point measurements, about {about} to "
               "track. Every frame is read; nothing is sampled.")

    with st.expander("⚙️ How the points are followed"):
        o1, o2 = st.columns(2)
        with o1:
            st.number_input("Tracking window (px)", 9, 61, step=2,
                            key="df_window",
                            help="How far around each point the flow looks. "
                                 "Wide enough for how far a point moves "
                                 "between frames, narrow enough not to "
                                 "swallow its neighbours.")
            st.slider("Pyramid levels", 1, 5, key="df_levels",
                      help="More levels follow larger jumps between frames.")
            st.slider("Contrast", 0.5, 3.0, step=0.1, key="df_contrast",
                      help="Applied to what the tracker sees, not to the "
                           "video.")
        with o2:
            st.slider("Round-trip tolerance (px)", 0.2, 3.0, step=0.1,
                      key="df_fb",
                      help="Every point is tracked back again. One that "
                           "misses its start by more than this is not "
                           "trusted on that frame; it is carried by its "
                           "neighbours and marked as estimated.")
            st.checkbox("Measure from the reference frame", key="df_reference",
                        help="As well as frame to frame, each point is "
                             "tracked straight from the first frame, which "
                             "cannot drift. Where that check passes it is "
                             "the one kept. Leave it on.")
            st.slider("Neighbours per point (for strain)", 4, 12,
                      key="df_neighbours",
                      help="How many neighbours each point's local stretch "
                           "is measured against. More is smoother and less "
                           "local.")

    microns = p.motion_microns() if hasattr(p, "motion_microns") else None
    settings = (int(s["df_window"]), int(s["df_levels"]), float(s["df_fb"]),
                bool(s["df_reference"]), float(s["df_contrast"]),
                int(s["df_neighbours"]))
    signature = _signature(p, seeds, start, end, settings)

    if st.button("▶️ Track the field", key="df_go", type="primary",
                 **p.STRETCH):
        bar = st.progress(0.0, text="Following the points…")

        def tick(done, total):
            bar.progress(min(done / max(total, 1), 1.0),
                         text=f"Following {len(seeds)} points… "
                              f"{done:,} of {total:,} frames")
            return False

        try:
            result = dt.track_field(
                p.motion_path, seeds, start, end,
                window=int(s["df_window"]), levels=int(s["df_levels"]),
                fb_tol=float(s["df_fb"]), reference=bool(s["df_reference"]),
                contrast=float(s["df_contrast"]), progress=tick)
        except Exception as exc:                       # a run that cannot be
            bar.empty()                                # finished says so
            st.error(f"The field could not be tracked: {exc}")
            return
        bar.empty()
        axis = None
        found = s.get("mt_found") or {}
        if found.get("line") is not None and len(found["line"]) == 2:
            (x0, y0), (x1, y1) = found["line"]
            axis = (float(x1) - float(x0), float(y1) - float(y0))
        s["df_result"] = result
        s["df_metrics"] = dt.field_metrics(
            result, um_per_px=microns, axis=axis,
            neighbours=int(s["df_neighbours"]))
        s["df_signature"] = signature
        s["df_frame"] = 0

    result = s.get("df_result")
    metrics = s.get("df_metrics")
    if not result or metrics is None:
        st.info("Set the spacing, then track the field.", icon="🕸️")
        return
    if s.get("df_signature") != signature:
        st.warning("These are the results of the previous settings. Track "
                   "again to use the ones above.", icon="⚠️")
    _results(p, result, metrics, microns)


# ============================================================== results ==
def _results(p, result, metrics, microns):
    st, np, dt = p.st, p.np, p.dt
    s = st.session_state
    unit = metrics["unit"]
    t = np.asarray(metrics["time_s"])
    frames = np.asarray(result["frames"])

    peak = (int(np.nanargmax(np.abs(metrics["shortening_pct"])))
            if np.isfinite(metrics["shortening_pct"]).any() else 0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Points", f"{result['n_points']:,}")
    m1.caption(f"{len(frames):,} frames · "
               f"{result['n_points'] * len(frames):,} measurements")
    m2.metric("Peak shortening", f"{metrics['shortening_pct'][peak]:+.2f} %")
    m2.caption(f"at {t[peak]:.3f} s, from the whole field")
    m3.metric("Peak speed (median point)",
              f"{np.nanmax(metrics['speed_median']):.3g} {unit}/s")
    m3.caption(f"90th percentile "
               f"{np.nanmax(metrics['speed_p90']):.3g} {unit}/s")
    measured = float(np.mean(np.asarray(metrics["points_measured"]))
                     / max(result["n_points"], 1)) * 100
    m4.metric("Really measured", f"{measured:.1f} %")
    m4.caption("the rest are carried by their neighbours and marked")

    view = st.radio("What to draw", list(VIEWS), key="df_view",
                    format_func=VIEWS.get, horizontal=True)
    if view == "shortening":
        figure = _band_figure(p, t, metrics["shortening_pct"], None, None,
                              "Shortening of the field (%)", zero=True)
    elif view == "speed":
        figure = _band_figure(p, t, metrics["speed_median"],
                              metrics["speed_p25"], metrics["speed_p75"],
                              f"Speed ({unit}/s)")
    elif view == "strain":
        figure = _band_figure(p, t, metrics["areal_strain_median"],
                              metrics["areal_strain_p25"],
                              metrics["areal_strain_p75"],
                              "Areal strain", zero=True)
    elif view == "displacement":
        figure = _band_figure(p, t, metrics["displacement_median"], None,
                              None, f"Displacement ({unit})")
    elif view == "rotation":
        figure = _band_figure(p, t, metrics["rotation_median"], None, None,
                              "Rotation (degrees, + counter-clockwise)",
                              zero=True)
    else:
        figure = _band_figure(p, t, np.asarray(metrics["points_measured"],
                                               dtype=float),
                              None, None, "Points measured", colour=AQUA)
    chart = getattr(p, "video_chart", None)
    if chart is not None:
        chart(figure, key=f"df_chart_{view}")
    else:
        st.plotly_chart(figure, **p.STRETCH)
    st.caption(
        "Every tracked frame is in this plot. The band is the middle half "
        "of the cell: wide where the cell moved unevenly, narrow where it "
        "moved as one.")

    _frame_view(p, result, metrics, microns)
    _exports(p, result, metrics)


def _frame_view(p, result, metrics, microns):
    """The field drawn on one frame, and the video of all of them."""
    st, np, dt = p.st, p.np, p.dt
    s = st.session_state
    frames = np.asarray(result["frames"])
    st.markdown("**The field on the frame**")
    c1, c2, c3 = st.columns([2.2, 1, 1])
    with c1:
        row = st.slider("Frame", 0, len(frames) - 1, key="df_frame",
                        format="%d",
                        help="The row of the run, not the video's own frame "
                             "number; the picture says both.")
    with c2:
        mode = st.radio("Draw", list(MODES), key="df_mode",
                        format_func=MODES.get)
    with c3:
        st.checkbox("Arrows", key="df_arrows")
        st.slider("Trail (frames)", 0, 120, key="df_trails")
    shot = p.motion_frame(p.motion_path, p.video_signature(),
                          int(frames[int(row)]))
    if shot is None:
        st.warning("That frame could not be read.")
        return
    painted = dt.overlay_frame(
        shot, result, metrics, int(row), mode=mode,
        arrows=bool(s["df_arrows"]), trails=int(s["df_trails"]),
        scale_um_per_px=microns)
    st.image(painted[:, :, ::-1], **p.STRETCH)
    st.caption(
        "Hollow grey circles are points that were carried on that frame "
        "rather than measured. The strain mesh is blue where the cell is "
        "shorter than it was on the first frame and red where it is longer.")

    if st.button("🎞️ Make the overlay video", key="df_video", **p.STRETCH):
        out = pathlib.Path(tempfile.gettempdir()) / "dense_field_overlay.mp4"
        bar = st.progress(0.0, text="Drawing…")

        def tick(done, total):
            bar.progress(min(done / max(total, 1), 1.0),
                         text=f"Drawing… {done:,} of {total:,} frames")
            return False

        try:
            made = dt.write_overlay_video(
                p.motion_path, result, metrics, out, mode=s["df_mode"],
                arrows=bool(s["df_arrows"]), trails=int(s["df_trails"]),
                scale_um_per_px=microns, progress=tick)
        except Exception as exc:
            bar.empty()
            st.error(f"The overlay video could not be written: {exc}")
            return
        bar.empty()
        s["df_made"] = made
    made = s.get("df_made")
    if made and pathlib.Path(made["path"]).is_file():
        with open(made["path"], "rb") as handle:
            st.download_button(
                f"💾 Download the overlay video ({made['frames']:,} frames)",
                data=handle.read(), file_name="dense_field_overlay.mp4",
                mime="video/mp4", key="df_video_download", **p.STRETCH)


def _exports(p, result, metrics):
    st, dt = p.st, p.dt
    frames = dt.frame_table(result, metrics)
    with st.expander(f"📋 Every frame ({len(frames):,} rows, "
                     f"{len(frames.columns)} columns)"):
        st.dataframe(frames, hide_index=True, **p.STRETCH)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "💾 The field, frame by frame (CSV)",
            data=frames.to_csv(index=False).encode("utf-8"),
            file_name="dense_field_frames.csv", mime="text/csv",
            key="df_csv_frames", **p.STRETCH)
    with c2:
        rows = len(frames) * result["n_points"]
        every = st.number_input(
            "Every nth frame in the point table", 1, 100, key="df_every",
            help=f"One row per point per frame is {rows:,} rows. Raise this "
                 "only if your spreadsheet cannot take them.")
        points = dt.point_table(result, metrics, every=int(every))
        st.download_button(
            f"💾 Every point on every frame ({len(points):,} rows, CSV)",
            data=points.to_csv(index=False).encode("utf-8"),
            file_name="dense_field_points.csv", mime="text/csv",
            key="df_csv_points", **p.STRETCH)
