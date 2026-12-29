"""Website-only, read-only Cell Tracking inspection and run labels.

Nothing in here changes the tracking, calibration, or scientific arrays.
Older v8 run records are supported. Flat index summaries require no OneDrive
file reads while a cell is being browsed.
"""
from __future__ import annotations

import math
import re
import numpy as np

REVIEW_LEVELS = ("Not reviewed", "Spot-checked", "Detailed visual review", "Needs reanalysis")
CELL_MATCH_THRESHOLD = 0.45  # the unchanged November 25 engine threshold


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def clean_text(value):
    if value is None:
        return ""
    s = str(value).strip()
    return "" if s.casefold() in {"nan", "none", "<na>", "nat"} else s


def custom_tags(text):
    """Compact, deduplicated, plain-text labels, never HTML or file paths."""
    values = text if isinstance(text, (tuple, list)) else re.split(r"[,;\n]+", clean_text(text))
    result = []
    for value in values:
        # Remove control chars and the separator used in the display column.
        tag = "".join(c if c.isprintable() else " " for c in clean_text(value))
        tag = " ".join(tag.replace("·", " ").split())[:48].strip()
        if tag and tag.casefold() not in {x.casefold() for x in result}:
            result.append(tag)
        if len(result) == 8:
            break
    return result


def _count_finite_pair(a, b, n):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (n,) or b.shape != (n,):
        return None
    return int(np.count_nonzero(np.isfinite(a) & np.isfinite(b)))


def _percent(valid, total):
    a, b = number(valid), number(total)
    if a is None or b is None or b <= 0 or not 0 <= a <= b:
        return None
    return 100.0 * a / b


def index_tags(row):
    """Automatic labels derived solely from trusted scalar run facts.

    For v8 saved runs, some new facts (source video total, probe-frame coverage)
    were not indexed. Do not guess them or call older runs "full video".
    """
    if number(row.get("video_run_schema")) != 1:
        generic = clean_text(row.get("tag"))
        if generic:
            return generic.split(" · ")
        if clean_text(row.get("name")).lower().startswith("video analysis"):
            return ["Legacy / CSV-only"]
        return []
    saved = clean_text(row.get("video_analysis_tags"))
    if saved:
        return saved.split(" · ")
    tags = []
    start = number(row.get("video_requested_start"))
    end = number(row.get("video_requested_end"))
    actual_start = number(row.get("video_start_frame"))
    actual_end = number(row.get("video_end_frame"))
    total = number(row.get("video_source_frames"))
    read_short = number(row.get("video_read_short"))
    short = read_short == 1
    end_differs = actual_end is not None and end is not None and actual_end < end
    uncertain = actual_end is None or actual_start != start or (read_short is None and end_differs)
    if total is not None and total > 0 and start == 0 and end == total - 1:
        tags.append("Full video requested" if short or uncertain else "Full video range")
    elif total is not None and start is not None and end is not None:
        tags.append("Selected range")
    elif start is not None and end is not None:
        tags.append(f"Frames {int(start):,}–{int(end):,}")
    if short:
        tags.append("Read ended early")
    elif read_short is None and end_differs:
        tags.append("Earlier last frame")
    tags.append("Native-frame tracking")
    if clean_text(row.get("video_end_method")):tags.append(clean_text(row["video_end_method"]))
    if clean_text(row.get("video_tracker"))=="Adaptive appearance":
        tags.append("Adaptive appearance")
        tags.append("Experimental tracking")
        r=number(row.get("video_sphere_recovery_frames"))
        if r is not None:tags.append(f"{int(r):,} sphere recovery frames")
    n = number(row.get("video_total_frames"))
    if n is not None and n > 0:
        tags.append(f"{int(n):,} analyzed frames")
    valid_pct = _percent(row.get("video_valid_frames"), n)
    if valid_pct is not None:
        tags.append(f"{valid_pct:.1f}% valid length")
    repeats = number(row.get("video_duplicate_frames"))
    unread = number(row.get("video_unread_frames"))
    if repeats is not None and repeats > 0:
        tags.append(f"{int(repeats):,} repeats omitted")
    if unread is not None and unread > 0:
        tags.append(f"{int(unread):,} unread")
    if actual_start is not None and start is not None and actual_start != start:
        tags.append("Start differs")
    if (number(row.get("video_outline_vertices")) or 0) >= 3:
        tags.append("Drawn outline")
    else:
        tags.append("Automatic outline")
    unit = clean_text(row.get("video_length_unit"))
    if unit == "µm":
        tags.append("Calibrated")
    elif unit == "px":
        tags.append("Pixels only")
    p = _percent(row.get("video_probe_frames"), n)
    if p is not None:
        tags.append(f"{p:.1f}% sphere tracked")
    if number(row.get("video_sarcomere_median")) is not None:
        tags.append("Sarcomeres measured")
    elif clean_text(row.get("video_sarcomere_status")) == "Unavailable":
        tags.append("Sarcomeres unavailable")
    if number(row.get("video_peak_speed")) is not None:
        tags.append("Speed measured")
    if (number(row.get("video_edits_count")) or 0) > 0:
        tags.append("Edited events")
    review = clean_text(row.get("video_review_level"))
    if review in REVIEW_LEVELS:
        tags.append(review)
    mode = clean_text(row.get("video_mode"))
    if mode and mode.lower() != "unknown":
        tags.append(f"{mode.title()} compute")
    tags.extend(custom_tags(row.get("video_custom_tags")))
    return list(dict.fromkeys(tags))


def tag_text(row):
    return " · ".join(index_tags(row))


def add_review_metadata(record, result, review_level, tags_text):
    """Persist compact index tags and review metadata, leaving science intact."""
    if review_level not in REVIEW_LEVELS:
        review_level = REVIEW_LEVELS[0]
    data = record["results"]
    frames_total = number(result.get("frames_total"))
    n = len(np.asarray(result["length_pct"]))
    tags = custom_tags(tags_text)
    data.update({
        "video_review_level": review_level,
        "video_custom_tags": ", ".join(tags),
        "video_source_frames": int(frames_total) if frames_total is not None and frames_total > 0 else None,
        "video_probe_frames": _count_finite_pair(result.get("probe_x", []), result.get("probe_y", []), n),
        "video_read_short": int(bool(result["read_short"])) if "read_short" in result else None,
        "video_duplicate_frames": int(number(result.get("n_repeats")) or 0),
        "video_unread_frames": int(number(result.get("n_unread")) or 0),
        "video_sarcomere_status": "Measured" if number(data.get("video_sarcomere_median")) is not None else "Unavailable",
    })
    # Derive labels from the new metadata, not from any previous tag string.
    data.pop("video_analysis_tags", None)
    labels = index_tags(data)
    data["video_analysis_tags"] = " · ".join(labels)
    record["video_run"]["review"] = {"level": review_level, "custom_tags": tags, "automatic_tags": labels,
                                      "description": "Self-reported visual review; not an independent validation or change in tracking precision."}
    return labels


def row_at_frame(result, frame):
    """Only the exact frame: never borrow a neighbouring frame's position."""
    frames = np.asarray(result["frames"])
    i = int(np.searchsorted(frames, int(frame)))
    return i if 0 <= i < len(frames) and int(frames[i]) == int(frame) else None


def frame_value(result, key, row):
    if row is None:
        return None
    try:
        return number(result[key][row])
    except (KeyError, IndexError, TypeError):
        return None


def unread_frame(result, frame):
    return any(int(a) <= int(frame) <= int(b) for a, b in (result.get("unread_ranges") or []))


def frame_status(result, frame, shape=None):
    """Frame-specific confidence and independently observed probe presence."""
    row = row_at_frame(result, frame)
    score = frame_value(result, "cell_score", row)
    dx, dy = (frame_value(result, k, row) for k in ("cell_dx", "cell_dy"))
    unread = unread_frame(result, frame)
    cell_ok = (not unread and row is not None and score is not None and score >= CELL_MATCH_THRESHOLD
               and dx is not None and dy is not None)
    length = frame_value(result, "length_pct", row) if cell_ok else None
    end = frame_value(result, "end_score", row) if cell_ok else None
    probe = result.get("probe") or {}
    radius = number(probe.get("radius"))
    px, py = (frame_value(result, k, row) for k in ("probe_x", "probe_y"))
    sphere_ok = (not unread and row is not None and radius is not None and radius > 0
                 and px is not None and py is not None)
    if sphere_ok and shape is not None:
        h, w = shape[:2]
        sphere_ok = radius <= px <= w - 1 - radius and radius <= py <= h - 1 - radius
    shift = None
    if sphere_ok:
        try:
            x0, y0 = map(float, probe["center"])
            shift = math.hypot(px - x0, py - y0)
            if not math.isfinite(shift): shift = None
        except (KeyError, TypeError, ValueError):
            pass
    return {"row": row, "unread": unread, "cell_ok": cell_ok, "length_pct": length,
            "cell_score": score, "end_score": end, "cell_shift": (dx, dy) if cell_ok else None,
            "sphere_ok": sphere_ok, "sphere_position": (px, py, radius) if sphere_ok else None,
            "sphere_radius": radius, "sphere_shift": shift, "time_s": frame_value(result, "t", row),
            "cell_tracking_state":frame_value(result,"cell_tracking_state",row),
            "sphere_tracking_state":frame_value(result,"sphere_tracking_state",row),
            "sphere_tracking_score":frame_value(result,"sphere_tracking_score",row)}


def sampling_geometry(result, state):
    """Exact translated longitudinal strip and its two reference end windows.

    End positions use measured axial displacement; the orthogonal component
    comes from the cell's measured translation. The outline remains a
    translated reference, not a fabricated per-frame shape.
    """
    if not state["cell_ok"]:
        return None
    cell = result["cell"]
    center = np.asarray(cell["center"], float)
    axis = np.asarray(cell["axis"], float)
    shift = np.asarray(state["cell_shift"], float)
    L = number(cell.get("length_px"))
    if center.shape != (2,) or axis.shape != (2,) or L is None or L <= 0 or not np.isfinite(center).all() or not np.isfinite(axis).all():
        return None
    if not np.isclose(np.linalg.norm(axis), 1., atol=1e-3):
        return None
    original_axis=axis.copy()
    paired="paired_axes" in result
    if paired:
        axis=np.asarray(result["paired_axes"][state["row"]],float)
        if not np.isfinite(axis).all():return None
    across = np.array([-axis[1], axis[0]])
    moved = center + shift
    contour = np.asarray(cell["contour"], float) + shift
    if paired:
        from paired_tracking import transform
        ratio=float(result["paired_lengths_px"][state["row"]])/L
        contour=transform(cell["contour"],center,original_axis,shift,axis,ratio)
    geo = result.get("strip") or {}
    H, W, hw, maxs = (number(geo.get(k)) for k in ("H","W","hw","maxs"))
    strip = None
    windows = []
    if all(x is not None and x > 0 for x in (H,W,hw,maxs)):
        def box(a, b):
            along = np.array([a,a,b,b]) - .5*(H-1)
            cross = np.array([-.5*(W-1),.5*(W-1),.5*(W-1),-.5*(W-1)])
            return moved + along[:,None]*axis + cross[:,None]*across
        strip = box(0,H-1)
        for c in (hw+maxs, H-1-hw-maxs):
            windows.append(box(max(0,c-hw), min(H-1,c+hw)))
    endpoints = None
    da = frame_value(result,"end_a_px",state["row"])
    db = frame_value(result,"end_b_px",state["row"])
    if state["length_pct"] is not None and da is not None and db is not None:
        lateral = shift - np.dot(shift,axis)*axis
        endpoints = np.array([center + lateral + (-.5*L+da)*axis,
                              center + lateral + (.5*L+db)*axis])
    if paired:
        endpoints=moved+np.array([[-.5],[.5]])*axis*L*ratio
        windows=[]
        r=int(np.clip(round(.105*L),7,26))
        for sign in (-1,1):
            c=moved+sign*(.5*L*ratio-.28*r)*axis
            windows.append(c+np.array([[-r,-r],[r,-r],[r,r],[-r,r]]))
    return {"contour":contour,"shift":shift,"strip":strip,"end_windows":windows,"endpoints":endpoints}


def flag_indices(result):
    """Compact navigation indices; computed only when opening the inspector."""
    frames = np.asarray(result.get("frames", []), dtype=np.int64)
    n = len(frames)
    if not n:
        return {}
    def arr(key):
        a = np.asarray(result.get(key, []),float)
        return a if a.shape == (n,) else np.full(n,np.nan)
    length = arr("length_pct")
    score = arr("cell_score")
    flags = {"Length unavailable": frames[~np.isfinite(length)],
             "Cell match below threshold": frames[~np.isfinite(score) | (score < CELL_MATCH_THRESHOLD)]}
    if result.get("tracking_method")=="adaptive_reference_v1":
        dx,dy=arr("cell_dx"),arr("cell_dy")
        travel=np.hypot(np.diff(dx,prepend=np.nan),np.diff(dy,prepend=np.nan))
        size=float((result.get("cell") or {}).get("length_px") or 0)
        flags["Large cell shift"] = frames[travel>max(5.,.04*size)]
        flags["Cell recovered"] = frames[arr("cell_tracking_state")==2]
        flags["Partially visible endpoint"] = frames[arr("cell_tracking_state")==4]
        flags["Single visible cell piece"] = frames[arr("cell_tracking_state")==3]
        if result.get("probe"):
            flags["Sphere recovered"] = frames[arr("sphere_tracking_state")==2]
    if result.get("probe"):
        flags["Sphere unavailable"] = frames[~(np.isfinite(arr("probe_x")) & np.isfinite(arr("probe_y")))]
    return flags


def seek_flag(frames, current, direction):
    flags = np.asarray(frames)
    if not len(flags):
        return None
    if direction > 0:
        i = int(np.searchsorted(flags, current, side="right"))
        return int(flags[i]) if i < len(flags) else None
    i = int(np.searchsorted(flags, current, side="left")) - 1
    return int(flags[i]) if i >= 0 else None


def read_checked_frame(path, index, cv):
    """Read one frame, rejecting a failed or explicitly inconsistent seek.

    Some video codecs report inaccurate position. When the decoder cannot
    report a consistent frame index, do not draw a tracking overlay on it.
    """
    from cell_tracking import indexed_capture
    cap = indexed_capture(path,cv)
    try:
        if not cap.isOpened():
            return None, "Could not open the original video."
        if not cap.set(cv.CAP_PROP_POS_FRAMES, int(index)):
            return None, "Video decoder could not seek to this frame."
        before = number(cap.get(cv.CAP_PROP_POS_FRAMES))
        ok, frame = cap.read()
        after = number(cap.get(cv.CAP_PROP_POS_FRAMES))
        if not ok or frame is None:
            return None, "This frame could not be decoded."
        if before is None or after is None or abs(before - index) > .51 or abs(after - (index + 1)) > .51:
            return frame, "Decoder did not confirm the requested frame. Overlay withheld."
        return frame, None
    finally:
        cap.release()


def inspection_images(frame, result, state, hidden=(), *, show_area=True, show_reference=True,
                      zoom=False, max_size=1000):
    """Return raw/annotated RGB previews from the same frame and crop.

    Drawing uses a single isotropic scale. The yellow circle's source-pixel
    radius never changes as the probe center moves. Missing/low-confidence
    measurements are omitted, not extrapolated.
    """
    from PIL import Image, ImageDraw
    frame = np.asarray(frame)
    if frame.ndim == 2:
        rgb = np.repeat(frame[:,:,None], 3, axis=2)
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        rgb = frame[:,:,:3][:,:,::-1]  # OpenCV BGR
    else:
        raise ValueError("Unexpected decoded frame shape.")
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    w,h = image.size
    geometry = sampling_geometry(result,state) if state["cell_ok"] else None
    # Prefer the tracked region; if unavailable, show the fixed reference ROI
    # rather than pretending the held geometry is still tracked.
    if zoom:
        pts = []
        if geometry is not None:
            pts.append(geometry["contour"])
            if geometry["strip"] is not None and show_area:
                pts.append(geometry["strip"])
        else:
            contour = np.asarray((result.get("cell") or {}).get("contour",[]),float)
            if contour.ndim == 2 and contour.shape[1] == 2:
                pts.append(contour)
        if state["sphere_ok"]:
            x,y,r = state["sphere_position"]
            pts.append(np.array([[x-r,y-r],[x+r,y+r]]))
        if pts:
            p = np.concatenate(pts)
            p = p[np.isfinite(p).all(axis=1)]
            if len(p):
                a,b = p.min(axis=0),p.max(axis=0)
                pad = max(16., .30*float(max(b-a)))
                crop = (max(0,int(math.floor(a[0]-pad))),max(0,int(math.floor(a[1]-pad))),
                        min(w,int(math.ceil(b[0]+pad))),min(h,int(math.ceil(b[1]+pad))))
                if crop[2]>crop[0] and crop[3]>crop[1]:
                    image = image.crop(crop)
                else:
                    crop=(0,0,w,h)
            else:crop=(0,0,w,h)
        else:crop=(0,0,w,h)
    else:crop=(0,0,w,h)
    scale = min(1.,max_size/max(image.size))
    # Zoom can enlarge a small cropped region for the viewer, never the data.
    if zoom:
        scale = min(3.,max_size/max(image.size))
    size=(max(1,round(image.width*scale)),max(1,round(image.height*scale)))
    if size != image.size:
        image=image.resize(size,getattr(Image,"Resampling",Image).BILINEAR)
    raw=image.copy()
    overlay=image.copy()
    draw=ImageDraw.Draw(overlay)
    origin=np.array(crop[:2],float)
    def points(arr):
        a=(np.asarray(arr,float)-origin)*scale
        return [tuple(map(float,p)) for p in a]
    def line(arr, color, width=2, closed=False, dashed=False):
        if arr is None:
            return
        a=np.asarray(arr,float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all():
            return
        xy=points(a)
        if closed:xy.append(xy[0])
        if dashed:
            # Dash each segment in display coordinates.
            for p,q in zip(xy,xy[1:]):
                d=math.hypot(q[0]-p[0],q[1]-p[1])
                if d<=0:continue
                for z in range(0,int(math.ceil(d)),10):
                    u,v=z/d,min(1.,(z+5)/d)
                    draw.line([(p[0]+u*(q[0]-p[0]),p[1]+u*(q[1]-p[1])),
                               (p[0]+v*(q[0]-p[0]),p[1]+v*(q[1]-p[1]))],fill=color,width=width)
        else:
            draw.line(xy,fill="#141414",width=width+2)
            draw.line(xy,fill=color,width=width)
    def circle(x,y,r,color,dashed=False):
        x,y=points([[x,y]])[0];r*=scale
        if not all(math.isfinite(i) for i in (x,y,r)) or r<=0:return
        box=(x-r,y-r,x+r,y+r)
        if dashed:
            for a in range(0,360,24):
                draw.arc(box,a,a+12,fill=color,width=2)
        else:
            draw.ellipse(box,outline="#111111",width=4)
            draw.ellipse(box,outline=color,width=2)
            draw.line([(x-5,y),(x+5,y)],fill=color,width=2)
            draw.line([(x,y-5),(x,y+5)],fill=color,width=2)
    if geometry is not None:
        line(geometry["contour"],"#63ed6e",closed=True)
        if result.get("tracking_method")!="adaptive_reference_v1":
            for piece in hidden:
                line(np.asarray(piece)+geometry["shift"],"#ff9f38",closed=True,dashed=True)
        if show_area:
            line(geometry["strip"],"#76caff",closed=True,dashed=True)
            for box in geometry["end_windows"]:
                line(box,"#c88cff",closed=True)
        ends=geometry["endpoints"]
        if ends is not None:
            line(ends,"#76eaff")
            for x,y in points(ends):
                draw.ellipse((x-4,y-4,x+4,y+4),fill="#76eaff",outline="#151515",width=1)
    if show_reference and state["sphere_radius"] is not None:
        ref=(result.get("probe") or {}).get("center")
        if ref is not None and len(ref)==2:
            circle(float(ref[0]),float(ref[1]),state["sphere_radius"],"#dedede",dashed=True)
    if state["sphere_ok"]:
        circle(*state["sphere_position"],"#ffdc43")
    return np.asarray(raw),np.asarray(overlay)
