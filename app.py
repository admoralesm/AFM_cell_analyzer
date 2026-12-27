"""Lightweight entry point. Only compiled code is shared between sessions."""
from pathlib import Path as _AFMPath
import time as _afm_clock
import streamlit as st

st.set_page_config(page_title="Single cell compression tools",page_icon="🔬",
                   layout="wide",initial_sidebar_state="expanded")
_afm_startup=st.empty()
_afm_src=_AFMPath(__file__).resolve().with_name("afm_ui.py")
if not _afm_src.is_file():
    st.error("Missing afm_ui.py. Upload it beside app.py from the same startup update.")
    st.stop()

if st.query_params.get("recovery")=="1" and not st.session_state.get("_afm_recovery_started"):
    st.title("AFM Cell Analyzer")
    st.success("Streamlit is responding. Analysis tools and OneDrive have not started in this window.")
    if st.button("Open tools with OneDrive paused",type="primary"):
        st.session_state["_afm_pause_cloud"]=True
        st.session_state["_afm_recovery_started"]=True
    elif st.button("Start normally"):
        st.session_state["_afm_recovery_started"]=True
    else:
        st.stop()

@st.cache_resource(max_entries=1, show_spinner=False)
def _afm_compile_ui(filename,mtime_ns,size):
    return compile(_AFMPath(filename).read_bytes(),filename,"exec",dont_inherit=True)

_afm_first=not st.session_state.get("_afm_page_ready")
_afm_start_time=_afm_clock.monotonic()
if _afm_first:
    print("[AFM] Starting interface",flush=True)
    _afm_startup.info("Opening AFM Cell Analyzer…")
try:
    _afm_stat=_afm_src.stat()
    _afm_code=_afm_compile_ui(str(_afm_src),_afm_stat.st_mtime_ns,_afm_stat.st_size)
    if _afm_first:
        _afm_startup.info("Loading analysis tools…")
    exec(_afm_code,globals())
except Exception as _afm_exc:
    _afm_startup.error(f"Analyzer stopped ({type(_afm_exc).__name__}). Check the Streamlit logs or open this address with ?recovery=1.")
    raise
else:
    if _afm_first:
        print(f"[AFM] Interface ready in {_afm_clock.monotonic()-_afm_start_time:.2f}s",flush=True)
        st.session_state["_afm_page_ready"]=True
