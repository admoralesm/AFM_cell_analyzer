"""Register from an imported module so Streamlit can resolve the caller.

Each piece of interactive HTML is served to the browser as a Streamlit
component, which means it has to exist as index.html in a folder on disk
that Streamlit can hand out, under a name the browser asks for.

Two things here were learned the hard way.

The folder is kept in a fixed place and checked every time, rather than
made once in a throwaway temp folder and remembered. Remembering it is
what broke the force-and-motion panel first: the folder was made under
/tmp and the path cached for the life of the process, and when the file
underneath went away the app still handed Streamlit the old path. The
browser then asked for a page the server could not find and showed
"having trouble loading the afm_drag_... component", with nothing in the
app's own logs, because from Python's side everything had worked.

The name is fixed per panel and no longer carries a hash of the page.
Hashing the page meant every edit to the HTML minted a brand new
component, so each deploy orphaned every page already open, and a panel
that remounts mid-session, which the force-and-motion canvas does
whenever its time axis changes, had to go and fetch a name the server
had never served before. A page under a fixed name is safe to replace
because Streamlit sends index.html with Cache-Control: no-cache, so the
browser asks again every time and always gets the current page.
"""
import hashlib
import os
from pathlib import Path
import tempfile
import threading

import streamlit.components.v1 as components

# A dot folder on purpose: Streamlit ignores hidden folders when it
# watches for edits, so writing the page cannot set off a rerun.
FOLDER = ".afm_drag"


def _roots():
    """Where to keep the component folders, best place first."""
    yield Path(__file__).resolve().parent / FOLDER
    yield Path(tempfile.gettempdir()) / FOLDER


def _directory(name, html):
    """The folder holding this component's index.html, written if absent
    or out of date."""
    trouble = None
    for root in _roots():
        page = root / name / "index.html"
        try:
            if not page.is_file() or page.read_text(encoding="utf-8") != html:
                page.parent.mkdir(parents=True, exist_ok=True)
                # Written under a name of this thread's own and moved into
                # place. Two sessions drawing the same panel at the same
                # moment would otherwise write the same half-finished file,
                # and one of them would move the other's half into place.
                part = page.with_name(f"index.{os.getpid()}.{threading.get_ident()}.part")
                part.write_text(html, encoding="utf-8")
                part.replace(page)          # atomic: a reader sees one or the other
            return str(page.parent)
        except OSError as exc:  # read-only checkout, full disk, no space
            trouble = exc
    raise RuntimeError(f"Nowhere to keep the component page: {trouble}")


def register(html, name=None):
    """A Streamlit component serving ``html``.

    ``name`` names the panel, and stays the same as the page is edited.
    Without one the name falls back to a hash of the page, which works
    but mints a new component whenever the page changes.
    """
    name = "afm_drag_" + (name or hashlib.sha256(html.encode()).hexdigest()[:14])
    return components.declare_component(name, path=_directory(name, html))
