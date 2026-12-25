"""Immutable video-run metadata and explicit catalog publication.

The November analysis arrays remain the source of truth. Index rows contain
only small scalar summaries; the original full result is saved separately.
"""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np

SCHEMA = 1
METHOD = "Cell Tracking · outline-based November 25, 2026 engine"
METRICS = {
    "length": ("Reference contour length", "reference_length"),
    "relaxed": ("Mean local baseline length at contraction peaks", "relaxed_length"),
    "contracted": ("Mean contracted length at contraction peaks", "contracted_length"),
    "shortening": ("Mean contraction shortening (length)", "shortening_length"),
    "shortening_pct": ("Mean contraction amplitude (% of reference length)", "shortening_pct"),
}

def finite(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (ValueError,TypeError,OverflowError):
        return None

def _stats(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return None,None
    return float(a.mean()),float(a.std(ddof=1)) if len(a)>1 else None

def run_metrics(res,allow_invalid=False):
    scale=finite(res.get("um_per_px"))
    if scale is None or scale<=0:scale=None
    ref=finite(res.get("cell",{}).get("length_px"))
    pct=np.asarray(res["length_pct"],float)
    base=np.asarray(res["baseline_pct"],float)
    valid=np.isfinite(pct)
    if ref is None or ref<=0 or pct.ndim!=1 or base.shape!=pct.shape:
        raise ValueError("Invalid cell length arrays.")
    if not valid.any():
        if not allow_invalid:
            raise ValueError("No valid cell length measurements to save.")
        return {"length_unit":"µm" if scale else "px","reference_length":None,
                "scale_um_per_px":scale,"valid_frames":0,"total_frames":int(len(pct)),
                "contractions":0,"measured_contractions":0,
                **{k:None for k in ("relaxed_length","contracted_length","shortening_length","shortening_pct")}}
    L=ref*(scale or 1.)
    out={"length_unit":"µm" if scale else "px","reference_length":L,
         "scale_um_per_px":scale,"valid_frames":int(valid.sum()),
         "total_frames":int(len(pct)),"contractions":0}
    before=[];after=[];delta=[];amps=[]
    for e in res.get("events") or []:
        try:i=int(e["index"])
        except (KeyError,ValueError,TypeError):continue
        if not 0<=i<len(pct) or not valid[i] or not np.isfinite(base[i]):continue
        r=L*(1+float(base[i])/100.)
        c=L*(1+float(pct[i])/100.)
        a=finite(e.get("amp_pct"))
        if r<=0 or c<=0 or a is None or a<0:continue
        before.append(r);after.append(c);delta.append(r-c);amps.append(a)
    out["contractions"]=len(res.get("events") or [])
    out["measured_contractions"]=len(amps)
    for key,values in (("relaxed_length",before),("contracted_length",after),
                       ("shortening_length",delta),("shortening_pct",amps)):
        out[key],out[key+"_sd"]=_stats(values)
    return out

def settings_digest(settings):
    return hashlib.sha256(json.dumps(settings,sort_keys=True,ensure_ascii=False,
                                     separators=(",",":"),allow_nan=False).encode()).hexdigest()

def make_record(res,source,settings,engine,edits,smoothing,mode=None,allow_invalid=False):
    import remote_processing as rp
    rp._source_valid(source)
    settings=rp._plain(settings or {})
    edits=rp._plain(edits)
    adaptive=res.get("tracking_method")=="adaptive_reference_v1"
    method=("Cell Tracking · adaptive reference appearance recovery · November 25 length and sarcomere estimators"
            if adaptive else METHOD)
    if "paired_axes" in res:
        method="Cell Tracking · paired end displacement relative to initial median, normalized by reference contour length"
    meta={"schema":SCHEMA,"source":{k:source[k] for k in ("cell","name","folder","sha256","size")},
          "settings":settings,"engine":str(engine or "unknown"),"edits":edits,
          "speed_smoothing_frames":int(smoothing),"mode":mode or "unknown","method":method,
          "classic_csv_note":"Original desktop CSV/report retains its original default speed smoothing; timeseries.csv uses this run’s selected smoothing."}
    metrics=run_metrics(res,allow_invalid=allow_invalid)
    actual_start=int(res["start_frame"]);actual_end=int(res["end_frame"])
    digest=settings_digest({"settings":settings,"edits":edits,"smoothing":int(smoothing)})
    results={"video_run_schema":SCHEMA,"video_source_name":source["name"],
             "video_source_hash":source["sha256"],"video_source_folder":source["folder"],
             "video_start_frame":actual_start,"video_end_frame":actual_end,
             "video_requested_start":settings.get("start_frame",actual_start),
             "video_requested_end":settings.get("end_frame",actual_end),
             "video_settings_hash":digest,"video_engine":str(engine or "unknown"),
             "video_mode":mode or "unknown","video_outline_vertices":len(settings.get("cell_outline") or []),
             "video_reference_outline_vertices":len(res.get("cell",{}).get("contour",[])),
             "video_probe_diameter_um":finite(settings.get("probe_diameter_um")),
             "video_smoothing_frames":int(smoothing),
             "video_edits_count":sum(len(x) for x in edits.values()),
             **{"video_"+k:v for k,v in metrics.items()}}
    if settings.get("standard_tracking"):
        results["video_end_method"]="Paired ends" if "paired_axes" in res else "Profile fallback"
    if adaptive:
        states=np.asarray(res.get("cell_tracking_state",[])); sphere=np.asarray(res.get("sphere_tracking_state",[]))
        results.update(video_tracker="Adaptive appearance",
                       video_cell_recovery_frames=int(np.sum(states==2)),
                       video_sphere_recovery_frames=int(np.sum(sphere==2)),
                       video_cell_located_frames=int(np.sum(states>0)),
                       video_cell_appearance_updates=int(res.get("cell_appearance_updates",0)),
                       video_sphere_appearance_updates=int(res.get("sphere_appearance_updates",0)))
        meta["tracking_method"]="adaptive_reference_v1"
    return {"method":method,"video_run":meta,"results":results,"what":"Cell Tracking saved run",
            "source":source["name"]}

def add_output_metrics(record,res,speed):
    """Reuse the established engine’s speed and sarcomere outputs, not a new detector."""
    data=record["results"]
    avg,sd=_stats(speed.get("ev_vshort",[]))
    data["video_peak_speed"]=avg
    data["video_peak_speed_sd"]=sd
    sl=np.asarray(speed.get("sl_u",[]),float)
    sl=sl[np.isfinite(sl)]
    data["video_sarcomere_median"]=float(np.median(sl)) if res.get("sl_found") and len(sl) else None
    return record

def catalog_measurements(record,cell):
    if str(record.get("cell"))!=str(cell) or record.get("kind")!="data":
        raise ValueError("Selected run does not belong to this cell.")
    data=record.get("results") or {}
    if data.get("video_run_schema")!=SCHEMA or not isinstance(record.get("video_run"),dict):
        raise ValueError("This older analysis has no versioned measurements.")
    unit=data.get("video_length_unit")
    if unit not in ("µm","px"):
        raise ValueError("Unknown cell-length unit.")
    out={}
    for key,(_,field) in METRICS.items():
        value=finite(data.get("video_"+field))
        if value is None:continue
        out["value_"+key]=value
        out["unit_"+key]="%" if key=="shortening_pct" else unit
        sd=finite(data.get("video_"+field+"_sd"))
        if sd is not None:out["sd_"+key]=sd
    if "value_length" not in out or out["value_length"]<=0:
        raise ValueError("No valid reference length in this run.")
    return out
