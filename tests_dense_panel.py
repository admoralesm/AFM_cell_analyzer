"""
Drive dense_panel.py without Streamlit.

The panel is the part a traceback reaches the user through, so it is worth
running even where Streamlit is not installed. This stands in for the
widgets: every control returns what is in session state, every button is
pressed only when the check says so, and everything drawn is recorded so
the checks can look at it.

    python3 tests_dense_panel.py
"""
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                                         # noqa: E402
import pandas as pd                                # noqa: E402

import dense_tracking as dt                        # noqa: E402
import dense_panel                                 # noqa: E402
import tests_dense_tracking as T                   # noqa: E402

FAILED = []


class FakeFigure:
    """Enough of a plotly figure to be built and looked at."""

    def __init__(self):
        self.traces = []
        self.layout = {}
        self.lines = []

    def add_trace(self, trace):
        self.traces.append(trace)

    def add_hline(self, **k):
        self.lines.append(k)

    def update_layout(self, **k):
        self.layout.update(k)

    def update_xaxes(self, **k):
        self.layout.setdefault("x", {}).update(k)

    def update_yaxes(self, **k):
        self.layout.setdefault("y", {}).update(k)


class FakeGo:
    Figure = FakeFigure

    @staticmethod
    def Scatter(**k):
        return k

    Scattergl = Scatter


go = FakeGo()


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


class Box:
    """A column or container: in Streamlit it carries every widget too."""

    def __init__(self, parent=None):
        self._parent = parent

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        if self._parent is None:
            raise AttributeError(name)
        return getattr(self._parent, name)


class Bar:
    def progress(self, *a, **k):
        return None

    def empty(self):
        return None


class FakeStreamlit:
    """Only what the panel asks for, and it records what it drew."""

    def __init__(self, press=()):
        self.session_state = {}
        self.press = set(press)
        self.log = []
        self.images = []
        self.charts = []
        self.downloads = []

    # --- layout ----------------------------------------------------------
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Box(self) for _ in range(n)]

    def container(self, *a, **k):
        return Box(self)

    def expander(self, *a, **k):
        return Box(self)

    # --- text ------------------------------------------------------------
    def _say(self, kind, text=""):
        self.log.append((kind, str(text)))

    def markdown(self, text="", **k):
        self._say("markdown", text)

    def caption(self, text="", **k):
        self._say("caption", text)

    def subheader(self, text="", **k):
        self._say("subheader", text)

    def info(self, text="", **k):
        self._say("info", text)

    def warning(self, text="", **k):
        self._say("warning", text)

    def error(self, text="", **k):
        self._say("error", text)

    def metric(self, label, value, **k):
        self._say("metric", f"{label}: {value}")

    # --- widgets ---------------------------------------------------------
    def _value(self, key, default):
        if key is None:
            return default
        return self.session_state.setdefault(key, default)

    def slider(self, label, low=None, high=None, value=None, key=None, **k):
        return self._value(key, value if value is not None else low)

    def number_input(self, label, low=None, high=None, value=None, key=None,
                     **k):
        return self._value(key, value if value is not None else low)

    def checkbox(self, label, value=False, key=None, **k):
        return self._value(key, value)

    def radio(self, label, options, index=0, key=None, **k):
        options = list(options)
        current = self._value(key, options[index])
        return current if current in options else options[index]

    def selectbox(self, label, options, index=0, key=None, **k):
        return self.radio(label, options, index, key, **k)

    def button(self, label, key=None, **k):
        return key in self.press

    def download_button(self, label, data=None, key=None, **k):
        self.downloads.append((key, label, len(data or b"")))
        return False

    def progress(self, *a, **k):
        return Bar()

    def image(self, image, caption=None, **k):
        self.images.append(np.asarray(image))
        if caption:
            self._say("caption", caption)

    def plotly_chart(self, figure, **k):
        self.charts.append(figure)

    def dataframe(self, frame, **k):
        self.log.append(("dataframe", f"{len(frame)} rows"))


def said(st, needle):
    return any(needle in text for _kind, text in st.log)


def build(video, polygon, press=(), state=None):
    st = FakeStreamlit(press)
    st.session_state.update({
        "au_outline": [tuple(map(float, point)) for point in polygon],
        "_afm_outline_frame": 0,
        "_afm_outline_video": (str(video), "sig"),
    })
    st.session_state.update(state or {})
    given = dict(
        st=st, np=np, pd=pd, go=go, dt=dt,
        motion_path=str(video), fps=30.0, last=39,
        STRETCH={"use_container_width": True},
        clamp_int=lambda v, lo, hi: int(min(max(int(v), lo), hi)),
        motion_frame=lambda path, sig, index: read_frame(path, index),
        video_signature=lambda: "sig",
        motion_microns=lambda: 0.25,
        video_chart=lambda figure, **k: st.plotly_chart(figure),
    )
    return st, given


def read_frame(path, index):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="dense_panel_"))
    video = tmp / "cell.mp4"
    truth, (cx, cy, a, b) = T.make_cell(video, n=40, amplitude=0.08)
    polygon = T.ellipse_polygon(cx, cy, a * 0.92, b * 0.88)

    print("before anything is tracked:")
    st, given = build(video, polygon, state={"df_spacing": 12})
    dense_panel.dense_panel(**given)
    check("it draws the seeds on the frame", len(st.images) == 1,
          f"{len(st.images)} pictures")
    check("and says how many points and measurements",
          said(st, "points at 12 px spacing") and said(st, "measurements"))
    check("it asks to be run rather than showing nothing",
          said(st, "Set the spacing, then track the field."))
    check("nothing was downloaded yet", not st.downloads)

    print("\nthe run:")
    st, given = build(video, polygon, press=("df_go",),
                      state={"df_spacing": 12})
    dense_panel.dense_panel(**given)
    result = st.session_state.get("df_result")
    metrics = st.session_state.get("df_metrics")
    check("the field was tracked", bool(result),
          f"{result['n_points']} points × {len(result['frames'])} frames"
          if result else "")
    check("every frame of the range is in it",
          result is not None and len(result["frames"]) == 40)
    check("the metrics came with it",
          metrics is not None and "shortening_pct" in metrics)
    check("a plot was drawn", len(st.charts) == 1)
    drawn = st.charts[0].traces[-1] if st.charts else {}
    check("with every tracked frame in it, not a sample",
          len(drawn.get("x", [])) == 40, f"{len(drawn.get('x', []))} points")
    check("the field is drawn on the chosen frame", len(st.images) == 2)
    check("both tables are offered",
          {"df_csv_frames", "df_csv_points"} <= {k for k, _l, _n in st.downloads},
          str([k for k, _l, _n in st.downloads]))
    rows = [n for k, _l, n in st.downloads if k == "df_csv_points"][0]
    check("the point table is the big one", rows > 100_000,
          f"{rows:,} bytes")
    peak = float(np.nanmax(np.abs(metrics["shortening_pct"])))
    check("it measured the cell's shortening",
          abs(peak - (1 - truth.min()) * 100) < 1.5,
          f"{peak:.2f} % against {(1 - truth.min()) * 100:.2f} %")

    print("\nevery view draws:")
    for view in dense_panel.VIEWS:
        st2, given2 = build(video, polygon, state={
            "df_spacing": 12, "df_view": view,
            "df_result": result, "df_metrics": metrics,
            "df_signature": st.session_state.get("df_signature")})
        dense_panel.dense_panel(**given2)
        ok = len(st2.charts) == 1 and not any(
            kind == "error" for kind, _t in st2.log)
        check(f"  {view}", ok)

    print("\nevery overlay mode draws:")
    for mode in dense_panel.MODES:
        st3, given3 = build(video, polygon, state={
            "df_spacing": 12, "df_mode": mode, "df_frame": 20,
            "df_result": result, "df_metrics": metrics,
            "df_signature": st.session_state.get("df_signature")})
        dense_panel.dense_panel(**given3)
        check(f"  {mode}", len(st3.images) == 2 and not any(
            kind == "error" for kind, _t in st3.log))

    print("\nthe overlay video:")
    st4, given4 = build(video, polygon, press=("df_video",), state={
        "df_spacing": 12, "df_result": result, "df_metrics": metrics,
        "df_signature": st.session_state.get("df_signature")})
    dense_panel.dense_panel(**given4)
    made = st4.session_state.get("df_made")
    check("it was written", bool(made) and pathlib.Path(made["path"]).is_file(),
          f"{made['frames']} frames" if made else "")
    check("and offered for download",
          any(k == "df_video_download" for k, _l, _n in st4.downloads))

    print("\nsettings that have changed since the run are noticed:")
    st5, given5 = build(video, polygon, state={
        "df_spacing": 20, "df_result": result, "df_metrics": metrics,
        "df_signature": "something else"})
    dense_panel.dense_panel(**given5)
    check("it says the results are the previous settings'",
          said(st5, "previous settings"))

    print("\nwithout an outline it falls back to a rectangle:")
    st6 = FakeStreamlit(())
    st6.session_state.update({"df_spacing": 14, "df_roi_x": (10, 90),
                              "df_roi_y": (20, 80)})
    given6 = dict(
        st=st6, np=np, pd=pd, go=go, dt=dt, motion_path=str(video),
        fps=30.0, last=39, STRETCH={"use_container_width": True},
        clamp_int=lambda v, lo, hi: int(min(max(int(v), lo), hi)),
        motion_frame=lambda path, sig, index: read_frame(path, index),
        video_signature=lambda: "sig", motion_microns=lambda: None,
        video_chart=None)
    dense_panel.dense_panel(**given6)
    check("it says so and still seeds", said(st6, "rectangle")
          and len(st6.images) == 1)

    print("\na spacing nothing fits at is refused, not crashed on:")
    st7, given7 = build(video, polygon, state={"df_spacing": 60,
                                               "df_margin": 30})
    dense_panel.dense_panel(**given7)
    check("it explains instead of failing",
          any(kind == "warning" for kind, _t in st7.log)
          or len(st7.images) == 1)

    print("\ndense panel failures:", len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
