"""
Checking a merge, and finishing one that stopped half way.

A merge touches five things: the folder in OneDrive, the list of cells,
the list of analyses, the fitted moduli, and the card kept. When it
looks as though "nothing happened", any one of them may be the one that
did not, and from the screen there is no way to tell which. Guessing
from the outside is how several rounds of this went.

``inspect`` asks OneDrive what is actually there and reports each of the
five separately, so the answer is a fact rather than an impression.
``finish`` does whichever of them are still outstanding.

Nothing here writes anything unless ``finish`` is called.
"""

from __future__ import annotations


def _safe(store, name):
    try:
        import onedrive_store

        return str(onedrive_store.safe_name(str(name)))
    except Exception:
        return str(name).strip()


def _folder_state(store, cell):
    """Whether a cell's folder is there, and what is in it.
    -> (present, how many things inside, why not)"""
    root = "/".join(part for part in (
        str(getattr(store, "root_folder", "") or "").strip("/"), "cells")
        if part)
    path = f"{root}/{_safe(store, cell)}"
    try:
        inside = store._children(path)
    except Exception as exc:
        if "404" in str(exc) or "not found" in str(exc).lower():
            return False, 0, ""
        return None, 0, str(exc)
    return True, len(inside), ""


def _rows(frame, column, value):
    try:
        if frame is None or getattr(frame, "empty", True) \
                or column not in frame:
            return 0
        return int((frame[column].astype(str) == str(value)).sum())
    except Exception:
        return 0


def inspect(store, source, target):
    """
    What a merge of ``source`` into ``target`` has and has not done.

    -> a dict: ``done`` (nothing outstanding), ``lines`` (what to show,
    each (ok, text)), and ``left`` (the names of the steps still to do,
    for finish()).
    """
    source, target = str(source).strip(), str(target).strip()
    lines, left = [], []

    present, inside, why = _folder_state(store, source)
    if why:
        lines.append((None, f"Could not look at {source}'s folder: {why}"))
    elif present is False:
        lines.append((True, f"{source}'s folder is gone from OneDrive "
                            "(it is in the recycle bin)."))
    elif inside == 0:
        # an empty folder left behind is not work outstanding: nothing
        # of the cell's is in it, and OneDrive clears it in its own time
        lines.append((True, f"{source}'s folder is empty: nothing of its "
                            "is left in OneDrive."))
    else:
        lines.append((False, f"{source}'s folder is still in OneDrive "
                             f"with {inside} thing(s) in it."))
        left.append("move")

    there, t_inside, t_why = _folder_state(store, target)
    if there:
        lines.append((True, f"{target}'s folder holds {t_inside} thing(s)."))
    elif t_why:
        lines.append((None, f"Could not look at {target}'s folder: {t_why}"))
    else:
        lines.append((False, f"{target} has no folder in OneDrive at all."))
        left.append("move")

    try:
        cells = store.load_cells_index()
    except Exception as exc:
        cells = None
        lines.append((None, f"Could not read the list of cells: {exc}"))
    if cells is not None:
        same = _safe(store, source)
        try:
            still = int((cells["cell"].astype(str).map(
                lambda c: _safe(store, c)) == same).sum()) \
                if "cell" in cells else 0
        except Exception:
            still = _rows(cells, "cell", source)
        if still:
            lines.append((False, f"{source} is still in the list of cells "
                                 f"({still} row(s))."))
            left.append("cells")
        else:
            lines.append((True, f"{source} is out of the list of cells."))
        if _rows(cells, "cell", target):
            lines.append((True, f"{target} is in the list of cells."))
        else:
            lines.append((False, f"{target} is missing from the list of "
                                 "cells."))
            left.append("card")

    try:
        items = store.load_items_index()
        stuck = _rows(items, "cell", source)
        kept = _rows(items, "cell", target)
        if stuck:
            lines.append((False, f"{stuck} analysis/analyses are still "
                                 f"listed under {source}."))
            left.append("items")
        else:
            lines.append((True, f"No analysis is listed under {source} "
                                f"any more; {target} has {kept}."))
    except Exception as exc:
        lines.append((None, f"Could not read the list of analyses: {exc}"))

    try:
        fitted = store.load_index()
        stuck = _rows(fitted, "cell_id", source)
        if stuck:
            lines.append((False, f"{stuck} fitted modulus/moduli still "
                                 f"name {source}."))
            left.append("moduli")
        else:
            lines.append((True, f"No fitted modulus names {source}."))
    except Exception:
        pass                       # no moduli index yet: nothing to say

    return {"done": not left, "lines": lines, "left": sorted(set(left))}


def finish(store, source, target):
    """
    Do whatever a merge of ``source`` into ``target`` has left over.
    -> (how many steps were done, what to tell the person).

    Safe to run on a merge that is already complete: it looks first and
    does only what is outstanding.
    """
    source, target = str(source).strip(), str(target).strip()
    if _safe(store, source) == _safe(store, target):
        return 0, "Those are the same cell."
    report = inspect(store, source, target)
    left, did = report["left"], []

    if "move" in left:
        if not hasattr(store, "merge_cells"):
            return 0, ("This onedrive_store.py cannot move folders in "
                       "OneDrive; upload the latest one.")
        got = store.merge_cells(source, target) or {}
        did.append(f"moved {int(got.get('moved', 0) or 0)} folder(s) and "
                   f"file(s) over and recycled {source}'s folder")
        left = inspect(store, source, target)["left"]

    if "items" in left and hasattr(store, "move_item_rows"):
        n = store.move_item_rows(source, target)
        if n:
            did.append(f"listed {n} analysis/analyses under {target}")
    if "cells" in left and hasattr(store, "drop_cell_row"):
        if store.drop_cell_row(source):
            did.append(f"took {source} out of the list of cells")
    if "moduli" in left:
        try:
            frame = store.load_index()
            if frame is not None and not frame.empty \
                    and "cell_id" in frame:
                hit = frame["cell_id"].astype(str) == source
                if hit.any():
                    frame = frame.copy()
                    frame.loc[hit, "cell_id"] = target
                    store.upload(store.ensure_folder(store.root_folder),
                                 store.INDEX_NAME, frame.to_csv(index=False))
                    did.append(f"pointed {int(hit.sum())} fitted "
                               f"modulus/moduli at {target}")
        except Exception as exc:
            did.append(f"could not move the fitted moduli: {exc}")

    if not did:
        return 0, "Nothing was left to do: that merge is complete."
    return len(did), "Finished the merge: " + "; ".join(did) + "."
