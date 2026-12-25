"""Worker-side immutable Cell Tracking archives and restart-safe checkpoint."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone
import numpy as np

def item_id(ident):
    import remote_processing as rp
    if not rp.ID_RE.fullmatch(str(ident)):
        raise ValueError("Invalid job ID.")
    return "video_auto_" + ident

def checkpoint(directory, ident, result, request, engine, capacity):
    import remote_processing as rp
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / (item_id(ident)+".zip")
    raw = {k:v for k,v in result.items() if k not in ("video_path","_afm_run_provenance")}
    try:
        payload = rp.pack_result({"raw":raw,"source":request["source"],"settings":request["settings"],"engine":engine,"capacity":capacity})
    except ValueError:
        if "_afm_speed_cache" not in raw:
            raise
        raw.pop("_afm_speed_cache")
        payload = rp.pack_result({"raw":raw,"source":request["source"],"settings":request["settings"],"engine":engine,"capacity":capacity})
    # Never evict a pending scientific result to make space.
    if sum(p.stat().st_size for p in directory.glob("video_auto_*.zip") if p != path)+len(payload)>512*1024**2:
        raise RuntimeError("Mac result spool is full. Resolve pending saves before running more videos.")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temporary,path)
        finally:
            temporary.unlink(missing_ok=True)
    return path

def read_checkpoint(path,request):
    import remote_processing as rp
    if path.stat().st_size>rp.MAX_RESULT:
        raise ValueError("Invalid local result archive.")
    bundle=rp.unpack_result(path.read_bytes())
    if bundle.get("source")!=request["source"] or bundle.get("settings")!=request["settings"]:
        raise ValueError("Local checkpoint does not match the original request.")
    return bundle["raw"],bundle["engine"],bundle["capacity"]

def build_archive(request, raw, engine, capacity):
    import pandas as pd
    import remote_processing as rp
    import video_run_history as history
    from video_review import add_review_metadata
    from classic_auto_analysis import AutoCellAnalysis as A, make_shortening_preview
    source=request["source"]
    rp._source_valid(source)
    result=dict(raw,video_path=source["name"])
    smooth=5
    record=history.make_record(result,source,request["settings"],engine,
                               {"removed":[],"added":[]},smooth,capacity.get("mode"),allow_invalid=True)
    record["video_run"]["capacity"]={k:v for k,v in capacity.items() if k in
                  ("fft_threads_per_job","frame_buffer_mib","config_revision","mode")}
    record["video_run"]["job_id"]=request["id"]
    submitted=rp.format_submission_time(request.get("created"),"UTC")
    record["video_run"]["submitted_at"]=submitted
    record["results"]["video_submitted_at"]=submitted
    record["results"]["video_job_id"]=request["id"]
    record["run_notes"]="Automatically saved by the Mac worker. Original event detection; not visually reviewed."
    speed=A.speed_series(result,smooth)
    history.add_output_metrics(record,result,speed)
    invalid=record["results"]["video_valid_frames"]==0
    add_review_metadata(record,result,"Needs reanalysis" if invalid else "Not reviewed","Auto-saved")
    if invalid:
        record["run_notes"]+=" No valid length measurements: diagnostic only; not for catalog publication."
    record.update(cell=source["cell"],kind="data",item_id=item_id(request["id"]),
                  name="Video analysis · Cell Tracking · "+source["name"][:100],
                  notes=record["run_notes"],tab="📎 Data",
                  analysed_by=str(request.get("analyst",""))[:160],
                  saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  job_id=request["id"])
    try:
        archive=rp.pack_result({"raw":raw,"meta":record["video_run"]})
    except ValueError:
        raw=dict(raw)
        if "_afm_speed_cache" not in raw:raise
        raw.pop("_afm_speed_cache")
        archive=rp.pack_result({"raw":raw,"meta":record["video_run"]})
    pct=np.asarray(result["length_pct"],float)
    trace=pd.DataFrame({"t_s":result["t"],"length_pct":pct,"shortening_pct":-pct,
             "measurable":np.isfinite(pct).astype(int),
             "length_px":float(result["cell"]["length_px"])*(1+pct/100.),
             "shortening_rate_pct_s":-np.asarray(speed["rate_pct"],float),
             "shortening_speed":-np.asarray(speed["rate_u"],float),
             "sarcomere_length":speed["sl_u"]})
    for key in ("frames","suspected_repeat","paired_lengths_px","cell_dx","cell_dy","cell_score","cell_tracking_state","cell_matching_parts",
                "probe_x","probe_y","sphere_tracking_state","sphere_tracking_score"):
        if key in result and np.asarray(result[key]).shape==(len(trace),):
            trace[key]=result[key]
    if record["results"]["video_length_unit"]=="µm":
        trace["length_um"]=trace["length_px"]*float(result["um_per_px"])
    files={"full_result.zip":archive,"shortening_preview.json":rp._json_bytes(make_shortening_preview(result["t"],pct)),
           "settings.json":rp._json_bytes(record["video_run"]),"timeseries.csv":trace.to_csv(index=False),
           "test.json":json.dumps(record,indent=2,default=str),"test.txt":record["run_notes"]}
    try:
        with tempfile.TemporaryDirectory(prefix="afm_auto_export_") as folder:
            for path in A.save_csvs(result,str(Path(folder)/"run")):
                path=Path(path)
                suffix=path.name.rsplit("_",1)[-1]
                files["classic_timeseries.csv" if suffix=="timeseries.csv" else suffix]=path.read_bytes()
    except Exception as exc:
        # Full result and primary trace are still saved. Do not fabricate an
        # original desktop report if the optional export could not be built.
        record["results"]["video_export_warning"]=str(exc)[:240]
        files["test.txt"]+=" Optional original CSV/report export failed: "+str(exc)[:240]
        files["test.json"]=json.dumps(record,indent=2,default=str)
    files["table.csv"]=pd.DataFrame([{"Measurement":label,"Value":record["results"].get("video_"+field),
        "Unit":"%" if key=="shortening_pct" else record["results"]["video_length_unit"]}
        for key,(label,field) in history.METRICS.items()]).to_csv(index=False)
    return record,files

def save_archive(store, request, raw, engine, capacity):
    """One immutable data item per request; repair index if item.json already exists."""
    from afm_permissions import analysis_write
    import remote_processing as rp
    source=request["source"]
    rp._source_valid(source)
    if request.get("kind")!="classic_automatic" or request.get("auto_save") is not True:
        raise ValueError("Not an authorized automatic data save.")
    cell=source["cell"]
    ident=item_id(request["id"])
    if cell not in store.cell_folders():
        raise RuntimeError("Original cell no longer exists. Restore its original folder before retrying the save.")
    existing=store.load_item(cell,"data",ident)
    if existing is not None:
        if existing.get("cell")!=cell or existing.get("kind")!="data" or existing.get("job_id")!=request["id"] or (existing.get("video_run") or {}).get("source")!=source:
            raise RuntimeError("Saved analysis ID conflict. Existing data was not changed.")
        with analysis_write():
            store.append_to_items_index(existing)
        return {"cell":cell,"kind":"data","item_id":ident}
    record,files=build_archive(request,raw,engine,capacity)
    # Fixed IDs and file names only. No cell creation or catalog publication.
    with analysis_write():
        store._save_item_impl(record,files)
    return {"cell":cell,"kind":"data","item_id":ident}
