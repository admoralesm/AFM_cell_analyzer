"""Register from an imported module so Streamlit can resolve the caller."""
import hashlib
from pathlib import Path
import tempfile

import streamlit as st
import streamlit.components.v1 as components


@st.cache_resource(show_spinner=False)
def _directory(name, html):
    folder = Path(tempfile.mkdtemp(prefix=name))
    (folder / "index.html").write_text(html, encoding="utf-8")
    return str(folder)


def register(html):
    name = "afm_drag_" + hashlib.sha256(html.encode()).hexdigest()[:14]
    return components.declare_component(name, path=_directory(name, html))
