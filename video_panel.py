"""
The video tab's automatic-tracking panel.

Lifted out of app.py so that changing it means uploading twenty kilobytes
instead of two and a half megabytes. Nothing here imports app.py: every
Streamlit helper the panel needs is handed in by keyword, which keeps the
seam explicit and the import one-way.

What the panel does that it did not before: it can find the four
tracking points itself. It used to need four fiducial points clicked onto
a drawing canvas, and until all four were placed the Start button stayed
disabled; when the canvas does not render there was no way to place them
at all and no way to track. ``video_analysis.cell_anchor_points`` finds
them from the cell's own outline instead, so tracking starts from the
area and the length line the rest of the video analysis already measures.
"""

from __future__ import annotations


class Panel:
    """What app.py owns, handed to the panel. Attribute access over a
    plain dict, so the body below reads the way it did in app.py."""

    def __init__(self, **given):
        self.__dict__.update(given)

    def __getattr__(self, name):          # only for genuinely absent ones
        raise AttributeError(
            f"video_panel was not given {name!r}. app.py passes the "
            "helpers this panel uses; add it to the tracking_panel call.")


def find_cell_points(p, frame_bgr, roi=None, outline=None):
    """
    Put the four tracking points on the cell, from its outline.

    Returns the message to show. The points go into ``mt_points``, which
    is where the canvas used to put them, so everything downstream (the
    marker count, the signature, the tracker itself) is unchanged.
    """
    st, va = p.st, p.va
    if va is None or not getattr(va, "available", lambda: False)():
        return ("error", "OpenCV is not available, so the cell cannot be "
                         "found automatically.")
    try:
        frame_rgb = frame_bgr[:, :, ::-1].copy()
    except Exception as exc:
        return ("error", f"Could not read the frame: {exc}")

    try:
        if outline is not None:
            found = va.anchors_from_contour(outline, inset=float(
                st.session_state.get("mt_find_inset", 0.10)))
        else:
            found = va.cell_anchor_points(
                frame_rgb, roi=roi,
                max_area_frac=0.90 if roi and tuple(roi) != (0, 0, 1, 1) else 0.60,
                inset=float(st.session_state.get("mt_find_inset", 0.10)),
                sensitivity=float(st.session_state.get("mt_find_sensitivity", 1.0)),
                strip_lines=False,
                reject_dark=bool(st.session_state.get("mt_find_reject_dark", True)))
    except Exception as exc:
        return ("error", f"Finding the cell failed: {exc}")

    if not found.get("found"):
        return ("warning",
                f"No cell found on this frame ({found.get('reason')}). "
                "Try another reference frame, or raise the sensitivity "
                "under ⚙️ How it is tracked.")

    points = [(round(float(x), 2), round(float(y), 2))
              for x, y in found["points"]]
    import math
    h, w = frame_bgr.shape[:2]
    if len(points) != 4 or len(set(points)) != 4 or not all(
        math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h
        for x, y in points
    ):
        return ("warning", "The selection did not yield four valid points inside the frame. Draw a larger contour wholly inside the image.")
    previous = p.motion_markers()
    changed = (points != previous or
               st.session_state.get("_mt_points_frame") != st.session_state.get("mt_start") or
               st.session_state.get("_mt_points_video") != (p.motion_path, p.video_signature()))
    if changed:
        st.session_state.pop("mt_corrections", None)
        st.session_state.pop("mt_cedit", None)
    st.session_state["mt_points"] = points
    st.session_state["_mt_points_frame"] = st.session_state.get("mt_start")
    st.session_state["_mt_points_video"] = (p.motion_path, p.video_signature())
    st.session_state["mt_found"] = {
        "length_px": found["length_px"], "width_px": found["width_px"],
        "area_px": found["area_px"], "angle": found["angle"],
        "center": found["center"], "line": found["line"]}
    # the points changed, so any earlier run is of something else
    if changed:
        st.session_state.pop("mt_signature", None)
    return ("success", "")


def long_axis_metrics(result, held, microns=None):
    """Fixed endpoint pair; positive shortening and positive shortening rate.

    First reference frame is L0. Translation cancels in endpoint distance.
    Missing values remain missing; derivatives do not bridge gaps.
    """
    import numpy as np
    held = np.asarray(held, dtype=float)
    if held.ndim != 3 or held.shape[1] < 2 or not len(held):
        return None
    pair = result.get("long_axis_pair")
    if pair is None:
        initial = held[0]
        candidates = [(i, j) for i in range(len(initial))
                      for j in range(i + 1, len(initial))
                      if np.isfinite(initial[[i, j]]).all()]
        if not candidates:
            return None
        pair = max(candidates, key=lambda ij: np.linalg.norm(
            initial[ij[0]] - initial[ij[1]]))
    a, b = map(int, pair)
    if not (0 <= a < held.shape[1] and 0 <= b < held.shape[1] and a != b):
        return None
    length = np.linalg.norm(held[:, a] - held[:, b], axis=1)
    baseline = float(length[0])
    fps = float(result["fps"])
    if not np.isfinite(baseline) or baseline <= 0 or not np.isfinite(fps) or fps <= 0:
        return None
    time = np.asarray(result["frames"], dtype=float) / fps
    shortening = 100 * (baseline - length) / baseline
    velocity = np.full(len(length), np.nan)
    finite = np.isfinite(length) & np.isfinite(time)
    runs = np.split(np.flatnonzero(finite), np.flatnonzero(
        np.diff(np.flatnonzero(finite)) != 1) + 1)
    for run in runs:
        if len(run) >= 2 and np.all(np.diff(time[run]) > 0):
            velocity[run] = -np.gradient(length[run], time[run])
    scale = float(microns) if microns else 1.0
    return dict(pair=(a, b), length=length*scale, shortening=shortening,
                speed=velocity*scale, rate=100*velocity/baseline,
                baseline=baseline*scale)


def _selection(p):
    """Select a contour or explicit ROI without needing the drawing canvas."""
    st = p.st
    s = st.session_state
    outline = s.get("au_outline") or []
    outline_frame = s.get("_afm_outline_frame", s.get("au_start", 0))
    video = (p.motion_path, p.video_signature())
    valid_outline = (len(outline) >= 3 and
                     s.get("_afm_outline_video", video) == video)
    options = ["Selected cell outline", "Rectangular search area",
               "Four existing markers"] if valid_outline else [
                   "Rectangular search area", "Four existing markers"]
    if s.get("mt_seed_source") not in options:
        s["mt_seed_source"] = options[0] if valid_outline else (
            options[-1] if len(p.motion_markers()) == 4 else options[0])
    source = st.radio("Tracking region", options, key="mt_seed_source",
                      help="Use your cell contour directly, or restrict automatic detection to a rectangle.")
    if source == "Selected cell outline":
        start = int(p.clamp_int(outline_frame, 0, p.last))
        s["mt_start"] = start
        st.caption(f"Using your selected outline on frame {start}. No four manual points are needed.")
    else:
        start = int(p.clamp_int(s.get("mt_start", 0), 0, p.last))
        s["mt_start"] = start
        start = int(st.number_input("Tracking reference frame (choose a relaxed frame)",
                                   min_value=0, max_value=int(p.last), step=1, key="mt_start"))
    frame = p.motion_frame(p.motion_path, p.video_signature(), start)
    if frame is None:
        st.error(f"Could not read frame {start}.")
        return None
    roi = None
    if source == "Rectangular search area":
        # Fractional sliders avoid canvas/Streamlit version incompatibilities.
        x = st.slider("Cell area – horizontal (%)", 0, 100, (0, 100), key="mt_roi_x")
        y = st.slider("Cell area – vertical (%)", 0, 100, (0, 100), key="mt_roi_y")
        roi = (x[0]/100, y[0]/100, x[1]/100, y[1]/100)
        rgb = frame[:, :, ::-1].copy()
        h, w = frame.shape[:2]
        p.ct.cv2.rectangle(rgb, (int(roi[0]*(w-1)), int(roi[1]*(h-1))),
                          (int(roi[2]*(w-1)), int(roi[3]*(h-1))), (0, 220, 90), 2)
        st.image(rgb, caption="Green rectangle: search only inside the selected area", **p.STRETCH)
        # A tight crop can reject the cell as too large; leave a narrow margin.
        st.caption("Leave a little space around the entire cell. Select a narrower area to exclude neighbouring cells and the probe.")
    elif source == "Four existing markers":
        st.caption("Use Cell definition → Four points above or enable typed coordinates here.")
        if st.checkbox("Enter marker coordinates manually", key="mt_manual_coordinates"):
            p.motion_typed_panel(frame, microns=p.motion_microns(), reason="Manual entry selected.")
            s["_mt_points_frame"] = start
            s["_mt_points_video"] = video
    return source, start, frame, roi, outline if source == "Selected cell outline" else None



def tracking_panel(**given):
    """
    The whole automatic-tracking panel: the reference frame and its four
    points, how far to read, the tracker's settings, the run, and what it
    read. Moved out of app.py unchanged except for the finder above.
    """
    p = Panel(**given)
    st, np, ct = p.st, p.np, p.ct
    motion_path, fps, last = p.motion_path, p.fps, p.last

    tracking_launch = st.container()

    for key, value in (("mt_find_inset", 0.10), ("mt_find_sensitivity", 1.0),
                       ("mt_find_reject_dark", True)):
        st.session_state.setdefault(key, value)
    selection = _selection(p)
    if selection is None:
        return
    source, start_frame, frame_bgr, roi, outline = selection
    markers = p.motion_markers()
    area_anchored = st.session_state.get("mt_method", "").startswith("Area")

    # ---- 2 · how far to read ------------------------------------------
    st.markdown("**2 · How far to read**")
    stored_end = st.session_state.get("mt_end", 0)
    st.session_state["mt_end"] = int(p.clamp_int(
        last if not stored_end else stored_end, int(start_frame), last))
    end_frame = (st.slider(
        "Read to frame", int(start_frame), last, key="mt_end",
        help="Nothing past this frame is tracked. Stop before the cell leaves the field.")
        if last > start_frame else start_frame)
    span = int(end_frame) - int(start_frame) + 1
    st.caption(
        f"{span:,} frames · {span / fps:.2f} s of video. "
        + ("Long runs take a while: tracking reads every frame."
           if span > 1500 else
           "Tracking reads every frame in this range."))

    # ---- 5 · how it is tracked ----------------------------------------
    with st.expander("⚙️ How it is tracked, and in what units"):
        st.radio(
            "Tracker", ("Area-anchored (v1.7)", "Patch of features (v1.6)"),
            key="mt_method", horizontal=True,
            help="Area-anchored: each marker is found on every frame by "
                 "matching its own circle against the first frame, "
                 "sub-pixel and independent of brightness, so errors "
                 "cannot add up. Patch of features: the older tracker, a "
                 "dozen optical-flow features per marker, kept for "
                 "comparison.")
        area_anchored = st.session_state.get("mt_method", "").startswith("Area")
        if area_anchored:
            st.slider(
                "Tracking area radius (px)", int(ct.TRACK_AREA_RADIUS_MIN),
                int(ct.TRACK_AREA_RADIUS_MAX), key="mt_radius",
                help="The ring drawn on each marker. Its pixels are what "
                     "the marker is found from. Bigger is steadier, "
                     "smaller follows the cell's own deformation more "
                     "closely. Keep the rings off the probe and off each "
                     "other.")
        o1, o2 = st.columns(2)
        with o1:
            st.number_input(
                "µm per pixel (0 = report in pixels)", 0.0, 100.0,
                step=0.001, format="%.4f", key="mt_um_per_px",
                help="Everything is reported in pixels unless this is set. "
                     "A sphere of known diameter is the usual way to get "
                     "it: diameter in µm divided by its diameter in "
                     "pixels. Left at 0, the sphere marked with ⚪ Sphere "
                     "on the picture is used if there is one.")
            if (float(st.session_state.get("mt_um_per_px", 0) or 0) <= 0
                    and p.sphere_scale()):
                st.caption(f"Using the probe sphere's "
                           f"{p.sphere_scale():.4f} µm/px.")
            st.number_input(
                "Tracking window (px)", 7, 101, step=2, key="mt_window",
                disabled=area_anchored,
                help="How far around each marker the tracker looks. Wide "
                     "enough to cover how far a marker moves between "
                     "frames, narrow enough not to swallow its "
                     "neighbours. 41 suits 10x video of a beating cell.")
            st.slider(
                "Contrast", 0.5, 3.0, step=0.1, key="mt_contrast",
                help="Applied to the frames the tracker sees, not to the "
                     "video. Raise it on a flat, dim field; it changes "
                     "what is trackable, not what is measured.")
            st.slider(
                "How hard to look for the cell", 0.5, 2.0, step=0.1,
                key="mt_find_sensitivity",
                help="Used by 🔍 Find the cell. Raise it for a faint cell "
                     "on a flat field, lower it when it latches onto "
                     "debris instead.")
            st.slider(
                "Keep the points inside the membrane by", 0.0, 0.4,
                step=0.02, key="mt_find_inset",
                help="Used by 🔍 Find the cell. How far in from the "
                     "outline each point sits, as a fraction of the "
                     "cell's half-width. 0 puts them on the rim, where "
                     "half the tracking window sees background.")
        with o2:
            st.checkbox(
                "Gentle tracking", key="mt_gentle", disabled=area_anchored,
                help="Softer corrections and wider smoothing: a calmer "
                     "trace, a little slower to follow a sharp move.")
            st.checkbox(
                "Keep tracking under the probe", key="mt_follow",
                help="A marker that goes out of sight is moved by the "
                     "motion of the three still tracked, so its "
                     "displacement goes on counting as cell motion. Off, "
                     "it freezes where it was last seen, which reads as "
                     "the cell stopping.")
            st.checkbox(
                "Let go of the probe", key="mt_unstick",
                value=st.session_state.get("mt_unstick", True),
                help="The probe is a hard, high-contrast edge that sits "
                     "perfectly still, so a marker can lock onto it with "
                     "a better match than it ever had on the cell, and "
                     "then stop moving while the cell goes on beating. "
                     "Nothing else calls that lost, because it is being "
                     "found. This spots a marker that has stopped moving "
                     "with the others while they are plainly moving, and "
                     "carries it by their motion instead — so the length "
                     "is still measured from where the marker would have "
                     "been, not from where the probe is.")
            st.checkbox(
                "Snap the picks onto corners", key="mt_subpix",
                help="Moves each pick to the nearest corner to sub-pixel "
                     "accuracy before tracking. A click is worth about "
                     "two pixels; everything here is measured in tenths "
                     "of one.")
            st.checkbox(
                "Anchor against the first frame", key="mt_anchor",
                disabled=area_anchored,
                help="Each frame, check the tracker against a template of "
                     "the marker as it was on the first frame. This is "
                     "what stops slow drift over a few hundred frames, "
                     "and what recovers a marker that is lost outright.")
            st.checkbox(
                "Ignore anything very dark", key="mt_find_reject_dark",
                value=st.session_state.get("mt_find_reject_dark", True),
                help="Used by 🔍 Find the cell. The cantilever is nearly "
                     "black; this stops it being taken for the cell. Turn "
                     "it off only for a genuinely dark cell.")

    # ---- 6 · track ---------------------------------------------------
    s = st.session_state
    automatic = source != "Four existing markers"
    h, w = frame_bgr.shape[:2]
    roi_valid = roi is None or ((roi[2] - roi[0])*w >= 11 and (roi[3] - roi[1])*h >= 11)
    manual_valid = (len(markers) == 4 and len(set(map(tuple, markers))) == 4
        and s.get("_mt_points_frame", start_frame) == start_frame
        and s.get("_mt_points_video", (motion_path, p.video_signature())) == (motion_path, p.video_signature()))
    ready = (automatic and roi_valid) or (not automatic and manual_valid)
    if not ready:
        st.info("Select a cell area at least 11 pixels wide and high, or place all four markers on the tracking reference frame.")
    def signature_for(points, corrections):
        return repr((motion_path, p.video_signature(), start_frame, end_frame,
            [tuple(np.round(pt, 2)) for pt in points],
            int(s.get("mt_window", 41)), float(s.get("mt_contrast", 1.0)),
            bool(s.get("mt_gentle", True)), bool(s.get("mt_subpix", True)),
            bool(s.get("mt_anchor", True)), str(s.get("mt_method", "")),
            int(s.get("mt_radius", 15)), source, roi, outline,
            float(s.get("mt_find_inset", 0.10)),
            float(s.get("mt_find_sensitivity", 1.0)),
            bool(s.get("mt_find_reject_dark", True)),
            sorted((f, tuple(np.round(np.ravel(pt), 2))) for f, pt in corrections.items())))
    def get_corrections():
        return {f: pt for f, pt in p.motion_corrections().items()
                if int(start_frame) < f <= int(end_frame)}
    # A separate preview is useful but not a prerequisite for starting.
    if automatic and st.button("Find / preview tracking points", key="mtb_find", disabled=not ready):
        kind, message = find_cell_points(p, frame_bgr, roi=roi, outline=outline)
        if kind != "success":
            getattr(st, kind)(message)
        else:
            markers = p.motion_markers()
            st.success("Four tracking points found. Start tracking when ready.")
    markers = p.motion_markers()
    if len(markers) == 4 and s.get("_mt_points_video", (motion_path, p.video_signature())) == (motion_path, p.video_signature()) and s.get("_mt_points_frame", start_frame) == start_frame:
        st.image(p.motion_preview(frame_bgr, markers, microns=p.motion_microns()),
                 caption="Current tracking points on the reference frame", **p.STRETCH)
    corrections = get_corrections()
    signature = signature_for(markers, corrections)
    active_job = s.get("_background_tracking_job") is not None or s.get("_background_auto_job") is not None
    if tracking_launch.button("▶️ Start Automatic Tracking", key="mt_go",
                              disabled=not ready or span < 2 or active_job,
                              type="primary", **p.STRETCH):
        kind = "success"
        if automatic:
            kind, message = find_cell_points(p, frame_bgr, roi=roi, outline=outline)
            if kind != "success":
                getattr(st, kind)(message)
        if kind == "success":
            markers = p.motion_markers()
            corrections = get_corrections()
            signature = signature_for(markers, corrections)
            p.motion_track(motion_path, frame_bgr, markers, start_frame,
                           end_frame, area_anchored, corrections, signature)

    # ---- 7 · the readings ---------------------------------------------
    collect = getattr(p, "collect_tracking_job", None)
    if collect is not None:
        collect(signature)
    result = st.session_state.get("mt_result")
    if result is None:
        return
    # Settled here rather than at tracking time: whether a lost marker
    # follows the group is a reading of the same track, so the switch
    # takes effect at once instead of asking for the whole video again.
    held, _fixed = ct.settle(
        result,
        follow_under_probe=bool(st.session_state.get("mt_follow", True)),
        free_stuck=bool(st.session_state.get("mt_unstick", True)))
    st.markdown("**5 · What the corners did**")
    if st.session_state.get("mt_signature") != signature:
        st.warning(
            "Something has changed since this was tracked — the corners, "
            "the range or a setting. What is below is the previous "
            "reading; press **▶️ Start Automatic Tracking** to redo it.",
            icon="⚠️")
    microns = p.motion_microns() or 0.0
    p.motion_results_panel(result, held, microns if microns > 0 else None)

    # ---- 8 · corrections -----------------------------------------------
    st.markdown("**6 · Trajectory correction**")
    st.caption(
        "Where a fiducial drifted off its feature: display that frame "
        "above, choose **✏️ Trajectory correction**, select the fiducial, "
        "click its true position and save it as a **✅ Keyframe**. "
        "Re-tracking distributes each offset linearly over the preceding "
        "interval.")
    if corrections and ready and not active_job and len(markers) == 4 and st.button(
            f"🔁 Re-track with {len(corrections)} "
            f"correction{'' if len(corrections) == 1 else 's'}",
            key="mt_retrack", type="primary", **p.STRETCH):
        kind = "success"
        if automatic:
            kind, message = find_cell_points(p, frame_bgr, roi=roi, outline=outline)
            if kind != "success":
                getattr(st, kind)(message)
        if kind == "success":
            markers = p.motion_markers()
            corrections = get_corrections()
            if p.motion_track(motion_path, frame_bgr, markers, start_frame,
                              end_frame, area_anchored, corrections,
                              signature_for(markers, corrections)):
                p.rerun_keeping_settings()


def stage_image_click(rgb, box, frame_no, mode, video_id):
    """A small native Streamlit component, independent of drawable-canvas.

    The click is normalized to the rendered image, including browser resizing,
    then mapped back to the exact native-pixel crop. Reject repeated or stale
    events on reruns, frame changes and mode changes.
    """
    import base64
    import io
    from pathlib import Path
    import streamlit as st
    import streamlit.components.v1 as components
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    context = repr((video_id, int(frame_no), mode, tuple(box)))
    component = components.declare_component("afm_stage_point",
        path=str(Path(__file__).parent / "cell_roi"))
    value = component(image=image, context=context, key="afm_stage_point", default=None)
    if not isinstance(value, dict) or value.get("context") != context:
        return None
    token = value.get("token")
    if not token or token == st.session_state.get("_afm_stage_click"):
        return None
    st.session_state["_afm_stage_click"] = token
    return map_stage_point(value, box)


def map_stage_point(value, box):
    import math
    try:
        x, y = float(value["x"]), float(value["y"])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
            return None
        return (box[0] + x * max(0, box[2] - box[0] - 1),
                box[1] + y * max(0, box[3] - box[1] - 1))
    except (KeyError, ValueError, TypeError):
        return None
