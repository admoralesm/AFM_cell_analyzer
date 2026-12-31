"""Register from an imported module so Streamlit can resolve the caller.

Each piece of interactive HTML is served to the browser as a Streamlit
component, which means it has to exist as index.html in a folder on disk
that Streamlit can hand out.

That folder is kept in a fixed place and checked every time, rather than
made once in a throwaway temp folder and remembered. Remembering it is
what broke the force-and-motion panel: the folder was made under /tmp
and the path cached for the life of the process, and when the file
underneath went away the app still handed Streamlit the old path. The
browser then asked for a page the server could not find and showed
"having trouble loading the afm_drag_... component", with nothing in the
app's own logs, because from Python's side everything had worked.

Writing it where the app itself lives, under one folder per component,
costs one look at the disk per draw and heals by itself: the name is the
same every time, so if the file is ever missing the next draw puts it
back and the panel that was already on screen recovers on its own.
"""
import hashlib
from pathlib import Path
import tempfile

import streamlit.components.v1 as components

# A dot folder on purpose: Streamlit ignores hidden folders when it
# watches for edits, so writing the page cannot set off a rerun.
FOLDER = ".afm_drag"


def _roots():
    """Where to keep the component folders, best place first."""
    yield Path(__file__).resolve().parent / FOLDER
    yield Path(tempfile.gettempdir()) / FOLDER


def _directory(name, html):
    """The folder holding this component's index.html, written if absent.

    The name already carries a hash of the html, so a folder that exists
    under that name holds this exact page and never a stale one.
    """
    trouble = None
    for root in _roots():
        page = root / name / "index.html"
        try:
            if not page.is_file() or page.stat().st_size == 0:
                page.parent.mkdir(parents=True, exist_ok=True)
                # Written beside the real name and moved into place, so a
                # second session drawing the same panel at the same moment
                # cannot serve a half-written page.
                part = page.with_suffix(".part")
                part.write_text(html, encoding="utf-8")
                part.replace(page)
            return str(page.parent)
        except OSError as exc:  # read-only checkout, full disk, no space
            trouble = exc
    raise RuntimeError(f"Nowhere to keep the component page: {trouble}")


def register(html):
    name = "afm_drag_" + hashlib.sha256(html.encode()).hexdigest()[:14]
    return components.declare_component(name, path=_directory(name, html))
