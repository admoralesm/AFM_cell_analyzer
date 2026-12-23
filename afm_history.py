"""
A way back from a change to the cells.

Renaming a cell, merging two, or typing over a column in the list all
rewrite cards, and until now nothing kept what they said before. A typo
in an ID, the wrong pair merged, a column overwritten in the grid: the
old values were gone and the only way back was whatever the person could
remember.

Before each of those, the app asks for a snapshot: the cards about to be
touched, exactly as they stand, written as one small JSON file under
``<root>/history/``. Restoring writes those cards back.

What this does and does not cover, said plainly because it matters:

- Card fields — the ID, name, date, cantilever, tags, notes, condition,
  the lot — are restored exactly.
- Files are not moved by this. A merge moves a cell's analyses and
  pictures into the other cell and recycles the emptied folder; this
  puts the cards back, and OneDrive's own recycle bin has the folder.
  The restore says so rather than implying the files came back.

One upload per change and nothing read until the history is opened, so
nothing here costs anything on an ordinary page view.
"""

from __future__ import annotations

import json
import time

FOLDER = "history"
KEEP = 60                 # entries kept; the oldest go first
WHAT = {
    "edit": "typed in the list",
    "card": "the cell's card saved",
    "rename": "a cell renamed",
    "merge": "two cells merged",
}


def _root(store):
    return "/".join(part for part in (
        str(getattr(store, "root_folder", "") or "").strip("/"), FOLDER)
        if part)


def _cards_of(store, cells):
    """Each cell's card as it stands. A cell with no card is recorded as
    absent, so restoring a rename can tell 'this one did not exist' from
    'this one was empty' and does not invent a card for it."""
    out = []
    for cell in dict.fromkeys(str(c).strip() for c in cells if str(c).strip()):
        try:
            card = store.load_cell_info(cell)
        except Exception:
            card = None
        out.append({"cell": cell, "card": card, "existed": card is not None})
    return out


def snapshot(store, what, cells, note=""):
    """
    Keep the cards of ``cells`` as they are now. -> the entry's id, or
    "" if it could not be kept.

    Never raises: a change must not be stopped by the history failing.
    The caller is told by the empty id, and says so where it matters.
    """
    try:
        entry = {
            "id": time.strftime("%Y%m%d-%H%M%S") + f"-{what}",
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "what": str(what),
            "note": str(note or ""),
            "cards": _cards_of(store, cells),
        }
        if not entry["cards"]:
            return ""
        store.upload(store.ensure_folder(_root(store)),
                     entry["id"] + ".json",
                     json.dumps(entry, indent=2, ensure_ascii=False))
        _trim(store)
        return entry["id"]
    except Exception:
        return ""


def _trim(store):
    """Keep the newest KEEP entries. Names sort by time, so the oldest
    are the first names."""
    try:
        names = sorted(f.get("name", "") for f in store._children(_root(store))
                       if str(f.get("name", "")).endswith(".json"))
        extra = names[:-KEEP]
        if not extra:
            return
        import onedrive_store as ods
        for name in extra:
            try:
                ods._request("DELETE",
                             store._by_path(f"{_root(store)}/{name}"),
                             token=store.token())
            except Exception:
                return          # cannot delete here: leave them be
    except Exception:
        pass


def entries(store, limit=20):
    """The most recent changes, newest first. Read only when the history
    is opened, so it costs nothing otherwise."""
    try:
        names = sorted((f.get("name", "") for f in
                        store._children(_root(store))
                        if str(f.get("name", "")).endswith(".json")),
                       reverse=True)[:int(limit)]
    except Exception:
        return []
    out = []
    for name in names:
        try:
            entry = json.loads(
                store._download(f"{_root(store)}/{name}").decode("utf-8"))
        except Exception:
            continue
        entry["cells"] = [c["cell"] for c in entry.get("cards", [])]
        entry["said"] = WHAT.get(entry.get("what", ""), entry.get("what", ""))
        out.append(entry)
    return out


def restore(store, entry_id):
    """
    Write the cards of one entry back as they were.

    -> (how many written, what to tell the person). Cards are restored;
    files are not moved, and the message says so after a merge rather
    than letting it look as though everything came back.
    """
    try:
        entry = json.loads(
            store._download(f"{_root(store)}/{entry_id}.json").decode("utf-8"))
    except Exception as exc:
        return 0, f"That change could not be read back: {exc}"

    cards = [c for c in entry.get("cards", []) if c.get("existed")]
    if not cards:
        return 0, "Nothing to put back: no cell in that change had a card."

    # keep what is there now, so a restore can itself be undone
    snapshot(store, "restore", [c["cell"] for c in entry.get("cards", [])],
             note=f"before putting back {entry_id}")

    written, failed = 0, []
    for one in cards:
        try:
            store.save_cell_info(dict(one["card"], cell=one["cell"]))
            written += 1
        except Exception as exc:
            failed.append(f"{one['cell']} ({exc})")

    said = [f"{written} card(s) put back as they were on "
            f"{entry.get('when', 'that day')}"]
    if failed:
        said.append("could not put back " + ", ".join(failed))
    if entry.get("what") == "merge":
        said.append(
            "the cards are back, but the files are not moved by this: the "
            "analyses and pictures are still in the cell they were moved "
            "into, and the emptied cell's folder is in OneDrive's recycle "
            "bin")
    if entry.get("what") == "rename":
        said.append(
            "the card is back under its old ID; the folder itself keeps "
            "the new name until it is renamed again")
    return written, ". ".join(said) + "."
