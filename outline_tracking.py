"""Whole-cell silhouette tracking for AFM bright-field video.

This is a separate measurement method: no four-fiducial conversion, no
changes to the established automatic-analysis / force-calculation algorithms.
Image-supported and model-reconstructed measurements are kept separate.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import numpy as np
from scipy import ndimage as ndi, signal

METHOD = "whole_cell_outline_v1"
QUICK_METHOD = "whole_cell_outline_quick_v1"
MISSING, MEASURED, ESTIMATED = 0, 1, 2
# How much of the silhouette is kept for drawing. Every frame is measured
# whatever these are; they decide only how finely the outline can be drawn
# back over the video, and how many frames get one. 128 points around a
# cell is a visible polygon rather than a cell, and one overlay per twenty
# frames of a long run is a slideshow -- so both are higher than they were,
# at a cost of a few megabytes in the stored result.
PREVIEW_LIMIT = 4000
PREVIEW_POINTS = 256


def _box(mask):
    # Same extrema without building a coordinate array for every cell pixel.
    x = np.flatnonzero(np.any(mask, axis=0))
    y = np.flatnonzero(np.any(mask, axis=1))
    if not len(x):
        raise ValueError("The cell outline is empty.")
    return int(x[0]), int(y[0]), int(x[-1])+1, int(y[-1])+1


def _grow(mask, radius):
    if radius <= 0:
        return mask.copy()
    # The distance to a true pixel outside this bounding box plus radius is
    # strictly greater than radius. Crop only the EDT workspace, never the
    # actual segmentation region. Identical Euclidean dilation.
    if not mask.any():
        return mask.copy()
    x0,y0,x1,y1=_box(mask)
    pad=int(math.ceil(float(radius)))
    h,w=mask.shape
    a,b,c,d=max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)
    if (a,b,c,d)==(0,0,w,h):
        return ndi.distance_transform_edt(~mask) <= float(radius)
    out=np.zeros_like(mask)
    out[b:d,a:c]=ndi.distance_transform_edt(~mask[b:d,a:c]) <= float(radius)
    return out


def _fill_holes(mask):
    """Exact binary_fill_holes with its default 4-neighbour connectivity.
    Background connected to any image edge is exterior; all others are holes.
    Connected-component labelling avoids repeated morphological propagation."""
    labels,n=ndi.label(~mask)
    exterior=np.zeros(n+1,dtype=bool)
    exterior[labels[0,:]]=True
    exterior[labels[-1,:]]=True
    exterior[labels[:,0]]=True
    exterior[labels[:,-1]]=True
    exterior[0]=False  # foreground already present
    return ~exterior[labels]


def _close3(mask):
    """Exact 3x3 square closing, preserving the zero boundary convention."""
    return ndi.minimum_filter(ndi.maximum_filter(mask,size=3,mode="constant",cval=0),
                              size=3,mode="constant",cval=0)


def _shift(mask, dy, dx):
    # Unlike np.roll, a cell or probe leaving the image cannot wrap around.
    if int(dy)==0 and int(dx)==0:
        return mask
    dy,dx=int(dy),int(dx)
    h,w=mask.shape
    out=np.zeros_like(mask,dtype=bool)
    if abs(dy)>=h or abs(dx)>=w:
        return out
    sy,sx=max(0,-dy),max(0,-dx)
    ey,ex=min(h,h-dy),min(w,w-dx)
    out[sy+dy:ey+dy,sx+dx:ex+dx]=mask[sy:ey,sx:ex]
    return out


def _mad(x):
    med = np.median(x)
    return float(med), float(1.4826 * np.median(np.abs(x - med)))


def _features(image, blocked, background, intensity_only=False):
    x = np.asarray(image, dtype=np.float32).copy()
    x[blocked] = background
    g = ndi.gaussian_filter(x, .65)
    if intensity_only:
        return (g,)
    m = ndi.gaussian_filter(g, 2.)
    v = np.maximum(0., ndi.gaussian_filter(g*g, 2.) - m*m)
    return g, np.sqrt(v)


def _axis(mask):
    y, x = np.nonzero(mask)
    xy = np.column_stack((x, y)).astype(float)
    if len(xy) < 8:
        raise ValueError("Insufficient cell pixels.")
    center = xy.mean(axis=0)
    cov = (xy-center).T @ (xy-center) / len(xy)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    axis = eigenvectors[:, -1]
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
        axis = -axis
    return center, axis, float(eigenvalues[-1] / max(.01, eigenvalues[0]))


def _edge_points(mask, level=None, observed=None):
    """Pixel-face boundary, with linear subpixel intensity crossings where
    the selected feature changes sign between two visible pixels."""
    if observed is None:
        observed = np.ones_like(mask, bool)
    points = []
    # Compare neighbour pairs, not four arbitrary points.
    for dy, dx in ((0, 1), (1, 0)):
        a = mask[:mask.shape[0]-dy, :mask.shape[1]-dx]
        b = mask[dy:, dx:]
        y, x = np.nonzero(a != b)
        if not len(x):
            continue
        frac = np.full(len(x), .5)
        if level is not None:
            va, vb = level[y, x], level[y+dy, x+dx]
            ok = (observed[y, x] & observed[y+dy, x+dx] &
                  np.isfinite(va) & np.isfinite(vb) & (va*vb <= 0) &
                  (np.abs(va-vb)>1e-9))
            frac[ok] = np.clip(va[ok]/(va[ok]-vb[ok]), 0., 1.)
        points.append(np.column_stack((x+dx*frac, y+dy*frac)))
    if not points:
        raise ValueError("No visible boundary.")
    return np.concatenate(points, axis=0)


def geometry(mask, level=None, observed=None):
    """Longitudinal projected contour span, not image x-width, hence
    invariant to translation and responsive to rotation."""
    c, axis, elongation = _axis(mask)
    edge = _edge_points(mask, level, observed)
    s = (edge-c)@axis
    q = (edge-c)@np.array([-axis[1], axis[0]])
    lo, hi = float(s.min()), float(s.max())
    return dict(center=c, axis=axis, length=hi-lo, width=float(q.max()-q.min()),
                area=float(mask.sum()), ends=np.stack((c+lo*axis,c+hi*axis)),
                elongation=elongation)


def _end_covered(mask, blocked, g):
    y,x = np.nonzero(mask)
    pos = (np.column_stack((x,y))-g["center"])@g["axis"]
    band = max(2., .12*max(g["length"], 1.))
    hit = blocked[y,x]
    return any(np.mean(hit[sel]) > .20 for sel in
               (pos <= pos.min()+band, pos >= pos.max()-band) if sel.any())


def _deform_hidden(prior, visible, blocked, g):
    """Only when both ends can be seen: fit the hidden piece to their
    measured longitudinal extent. Visible pixels are NEVER overwritten."""
    if not (prior & blocked).any() or not visible.any():
        return prior & blocked
    y,x = np.nonzero(visible)
    s = (np.column_stack((x,y))-g["center"])@g["axis"]
    p0,p1 = (g["ends"]-g["center"])@g["axis"]
    scale = (s.max()-s.min()+1.)/max(p1-p0, 1.)
    if not .70 < scale < 1.35:
        return prior & blocked
    yy,xx = np.nonzero(blocked)
    new = np.zeros_like(prior)
    coords = np.column_stack((xx,yy)).astype(float)-g["center"]
    a = coords@g["axis"]
    new_mid=(s.max()+s.min())/2.
    prev_mid=(p0+p1)/2.
    orig = coords + (((a-new_mid)/scale + prev_mid - a)[:,None]*g["axis"])
    orig += g["center"]
    ox,oy=np.rint(orig[:,0]).astype(int),np.rint(orig[:,1]).astype(int)
    valid=(ox>=0)&(ox<prior.shape[1])&(oy>=0)&(oy<prior.shape[0])
    new[yy[valid],xx[valid]]=prior[oy[valid],ox[valid]]
    return new


class OutlineTracker:
    """Per-frame image segmentation + masked silhouette registration.

    Uses an editable user mask as object identity. The probe is excluded from
    both the registration score and visible-cell segmentation. The previous
    silhouette is used only in the region that is actually occluded.
    """
    def __init__(self, image, mask, blocked):
        self.mask = np.asarray(mask, bool).copy()
        if self.mask.shape != image.shape or self.mask.sum() < 50:
            raise ValueError("Draw an outline around the entire cell (at least 50 pixels).")
        blocked = np.asarray(blocked, bool)
        self.initial = geometry(self.mask)
        self.lost = 0
        inside = ndi.binary_erosion(self.mask, iterations=1) & ~blocked
        outside = _grow(self.mask, max(6, .3*self.initial["width"])) & ~_grow(self.mask, 2) & ~blocked
        if inside.sum() < 20 or outside.sum() < 20:
            raise ValueError("Choose a reference frame where enough cell and surrounding background are visible.")
        bg = float(np.median(image[outside]))
        feats = _features(image, blocked, bg)
        options = []
        for i, f in enumerate(feats):
            b, noise = _mad(f[outside])
            v = float(np.median(f[inside]))
            delta = v-b
            # Texture variance can identify a striated cell that is not
            # appreciably darker/brighter than the dish.
            if i == 1 and delta <= 0:
                continue
            options.append((abs(delta)/max(noise, .002), i,
                            1. if delta >= 0 else -1., abs(delta),
                            b, noise))
        strength, self.feature, self.sign, self.contrast, self.bg_feature, noise = max(options)
        if strength < 2.2 or self.contrast < .003:
            raise ValueError("Cell edge contrast is too low on the reference frame. Choose a sharper relaxed frame or edit the outline.")
        self.threshold = max(.42*self.contrast, 2.0*noise, .0015)
        self.width = self.initial["width"]
        self.last_geometry = self.initial
        self.quality = float(strength)

    def missing(self):
        self.lost += 1
        return {"status": MISSING, "confidence": 0., "occluded_fraction": np.nan,
                "geometry": None, "mask": None, "hidden": None}

    def step(self, image, blocked, probe_reliable=True):
        image = np.asarray(image, np.float32)
        blocked = np.asarray(blocked, bool)
        if image.shape != self.mask.shape or blocked.shape != image.shape:
            return self.missing()
        x0,y0,x1,y1 = _box(self.mask)
        h,w=image.shape
        # Bounded local search; widen after a missing frame for reacquisition.
        pad = int(max(8, min(180, max(12.,.28*self.initial["length"])*(1+min(self.lost,4)*.5))))
        xa,ya,xb,yb=max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)
        sl=np.s_[ya:yb,xa:xb]
        prior=self.mask[sl]
        occ=blocked[sl]
        im=image[sl]
        outside=~_grow(prior,max(3,.18*self.width)) & ~occ
        if outside.sum()<20:
            return self.missing()
        bg=float(np.median(im[outside]))
        feat=_features(im,occ,bg,intensity_only=(self.feature==0))[self.feature]
        b,_noise=_mad(feat[outside])
        level=self.sign*(feat-b)-self.threshold
        fg=(level>=0)&~occ
        fg=_close3(fg) & ~occ
        fg=_fill_holes(fg)&~occ
        templ=self.mask[y0:y1,x0:x1].astype(np.float32)
        a=float(templ.sum())
        if min(fg.shape[i]-templ.shape[i] for i in (0,1))<0:
            return self.missing()
        # Compare the whole previous shape at each candidate position. The
        # denominator excludes hidden pixels, avoiding a lock onto the ball.
        # All three FFTs are independent. Keep the same arrays, correlation
        # algorithm and result order; the tracker itself is still sequential.
        fg32=fg.astype(np.float32)
        pairs=((fg32,templ),((~occ).astype(np.float32),templ),(fg32,np.ones_like(templ)))
        def correlate(pair):
            return signal.correlate(*pair,mode="valid",method="fft")
        executor=getattr(self,"correlation_executor",None)
        if executor is None:
            match,avail,extras=map(correlate,pairs)
        else:
            match,avail,extras=executor.map(correlate,pairs)
        match=np.clip(match,0,a); avail=np.clip(avail,0,a)
        dice=(2*match/np.maximum(avail+extras,1.))*np.sqrt(avail/max(a,1.))
        yy,xx=np.indices(dice.shape)
        # Smooth motion prior resolves equal scores without inventing motion.
        dist=np.hypot(xx-(x0-xa),yy-(y0-ya))
        score=dice-.035*dist/max(pad,1)
        allowed=(avail>=.17*a)&(match>=.12*a)&(match>=.35*avail)
        score[~allowed]=-np.inf
        if not np.isfinite(score).any():
            return self.missing()
        iy,ix=np.unravel_index(np.argmax(score),score.shape)
        quality=float(dice[iy,ix])
        if quality < .30:
            return self.missing()
        pred=np.zeros_like(prior)
        pred[iy:iy+templ.shape[0],ix:ix+templ.shape[1]]=templ>0
        # Permit actual shape changes around the translated object, but
        # exclude separate objects and the sphere itself.
        allowance=max(4., .25*self.width, .12*self.initial["length"])
        zone=_grow(pred,allowance)
        candidate=fg & zone
        labels,n=ndi.label(candidate,np.ones((3,3),int))
        counts=np.bincount(labels.ravel(),minlength=n+1)
        overlaps=np.bincount(labels[pred],minlength=n+1)
        keep=(counts>=max(5,.015*a))&(overlaps>=np.maximum(3.,.12*counts))
        keep[0]=False
        visible=keep[labels]
        vp=int(visible.sum())
        expected=int((pred&~occ).sum())
        if vp<max(12,.12*a) or vp<.45*max(expected,1) or vp>1.7*a:
            return self.missing()
        try:
            pred_g=geometry(pred)
            end_hidden=_end_covered(pred,occ,pred_g)
            hidden=(pred&occ) if end_hidden else _deform_hidden(pred,visible,occ,pred_g)
            combined=visible|hidden
            # Interior holes can be filled in the reconstructed region,
            # but not invented in visible background.
            combined |= _fill_holes(combined)&occ&zone
            hidden=combined&occ
            g=geometry(combined,level,~occ)
        except ValueError:
            return self.missing()
        # Match plausible shape (protect against switching to neighbouring
        # cells). Permit contraction/elongation relative to reference.
        if not .45*self.initial["length"] <= g["length"] <= 1.65*self.initial["length"]:
            return self.missing()
        if not .35*self.initial["area"] <= g["area"] <= 2.2*self.initial["area"]:
            return self.missing()
        end_hidden=end_hidden or _end_covered(combined,occ,g)
        full=np.zeros_like(self.mask);full[sl]=combined
        hid=np.zeros_like(self.mask);hid[sl]=hidden
        # A clipped object is not a measurable length.
        border=(full[0].any() or full[-1].any() or full[:,0].any() or full[:,-1].any())
        g["center"]+=np.array([xa,ya]);g["ends"]+=np.array([xa,ya])
        fraction=float(hidden.sum()/max(combined.sum(),1))
        # Central/side occlusion does not invalidate longitudinal length
        # when both ends remain visible. A hidden end is only an estimate.
        status=ESTIMATED if (end_hidden or border or fraction>.65 or
                             (not probe_reliable and fraction>.02) or quality<.48) else MEASURED
        self.mask=full
        self.last_geometry=g
        self.lost=0
        return dict(status=status, confidence=quality, occluded_fraction=fraction,
                    geometry=g, mask=full, hidden=hid)


def shortening_metrics(t, status, lengths, microns):
    """Positive = shortening. Normalise to the first directly measured
    reference. No derivative across missing or estimated observations."""
    t=np.asarray(t,float);status=np.asarray(status);lengths=np.asarray(lengths,float)
    ok=(status==MEASURED)&np.isfinite(lengths)&(lengths>0)
    ref=int(np.flatnonzero(ok)[0]) if ok.any() else -1
    baseline=float(lengths[ref]) if ref>=0 else np.nan
    normalized=100*(baseline-lengths)/baseline if ref>=0 else np.full_like(lengths,np.nan)
    measured=np.where(ok,normalized,np.nan)
    estimated=np.where(status==ESTIMATED,normalized,np.nan)
    speed=np.full_like(lengths,np.nan);rate=speed.copy()
    runs=np.split(np.flatnonzero(ok),np.where(np.diff(np.flatnonzero(ok))!=1)[0]+1)
    for run in runs:
        if len(run)>=2 and np.all(np.diff(t[run])>0):
            d=-np.gradient(lengths[run],t[run])
            speed[run]=d*microns
            rate[run]=100*d/baseline
    return dict(reference_index=ref,reference_length_px=baseline,
                shortening_pct=measured,estimated_shortening_pct=estimated,
                shortening_speed_um_s=speed,shortening_rate_pct_s=rate)


def speed_with_window(t,status,lengths,microns,baseline,window=1):
    """Optional smoothing for visualisation only; never crosses gaps."""
    t=np.asarray(t,float);status=np.asarray(status);lengths=np.asarray(lengths,float)
    good=(status==MEASURED)&np.isfinite(lengths)
    speed=np.full_like(lengths,np.nan);rate=speed.copy()
    idx=np.flatnonzero(good)
    for run in np.split(idx,np.where(np.diff(idx)!=1)[0]+1):
        if len(run)<2 or not np.all(np.diff(t[run])>0):
            continue
        y=lengths[run]
        width=min(int(window),len(run) if len(run)%2 else len(run)-1)
        if width>=3:
            y=signal.savgol_filter(y,width,min(2,width-1),mode="interp")
        d=-np.gradient(y,t[run])
        speed[run]=d*microns
        if np.isfinite(baseline) and baseline>0:
            rate[run]=100*d/baseline
    return speed,rate


def _sample_outline(mask,hidden,cv2):
    """Bounded overlay samples. All frames are measured; only previews are
    subsampled. Use one fixed-size numeric array for the private relay."""
    pts=np.full((PREVIEW_POINTS,2),np.nan,np.float32)
    flags=np.zeros(PREVIEW_POINTS,bool)
    if mask is None:
        return pts,flags
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        return pts,flags
    curves=[]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
        c=c.reshape(-1,2).astype(float)
        if len(c)<3:
            continue
        c=np.vstack((c,c[0]))
        d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        if d[-1]>0:
            curves.append((c,d))
    if not curves:
        return pts,flags
    # NaN separators preserve separate visible pieces without drawing a
    # spurious connecting line across missing image evidence.
    room=PREVIEW_POINTS-len(curves)+1
    total=sum(d[-1] for c,d in curves)
    counts=[max(4,int(room*d[-1]/total)) for c,d in curves]
    while sum(counts)>room:
        counts[int(np.argmax(counts))]-=1
    near=_grow(hidden,1.5)
    pos=0
    for (c,d),count in zip(curves,counts):
        q=np.linspace(0,d[-1],count,endpoint=False)
        pts[pos:pos+count,0]=np.interp(q,d,c[:,0])
        pts[pos:pos+count,1]=np.interp(q,d,c[:,1])
        xy=np.rint(pts[pos:pos+count]).astype(int)
        flags[pos:pos+count]=near[np.clip(xy[:,1],0,mask.shape[0]-1),np.clip(xy[:,0],0,mask.shape[1]-1)]
        pos+=count+1
    return pts,flags


def analyze(video_path,start_frame,end_frame,cell_outline,probe_circle,
            probe_diameter_um=40.,progress_callback=None,preview_callback=None,quick_fps=None,
            parallelism=1):
    """Video adapter: reuse the existing decoder/probe localisation; all
    measurements use the whole-outline tracker above."""
    import cv2
    from auto_analysis import AutoCellAnalysis as A, RobustCapture
    contour=np.asarray(cell_outline,dtype=float)
    circle=np.asarray(probe_circle,dtype=float)
    if contour.ndim!=2 or contour.shape[1]!=2 or not 3<=len(contour)<=10000 or not np.isfinite(contour).all():
        raise ValueError("Select a valid whole-cell outline.")
    if circle.shape!=(3,) or not np.isfinite(circle).all() or circle[2]<2:
        raise ValueError("Mark the probe sphere on the reference frame.")
    if not np.isfinite(probe_diameter_um) or not 0<float(probe_diameter_um)<=1000:
        raise ValueError("Enter the sphere's known diameter.")
    start,end=int(start_frame),int(end_frame)
    cap=RobustCapture(video_path)
    workers=ExitStack()
    try:
        if not cap.isOpened():
            raise ValueError("The video could not be opened.")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps<=0 or not 0<=start<end<total:
            raise ValueError("Invalid video frame range or frame rate.")
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        ok,frame=cap.read()
        if not ok or frame is None or getattr(cap,"last_was_bad",False):
            raise ValueError("Reference frame is unreadable.")
        ref,_=A.norm_gray(frame)
        h,w=ref.shape
        if (np.any(contour<0) or np.any(contour[:,0]>=w) or np.any(contour[:,1]>=h)
            or not (0<=circle[0]<w and 0<=circle[1]<h and circle[2]<max(h,w))):
            raise ValueError("Outline or sphere is outside the video frame.")
        mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,[np.rint(contour).astype(np.int32)],1)
        cx,cy,r=map(float,circle)
        # Use the researcher-marked diameter and center, including the
        # detected cantilever body only if the old probe detector agrees.
        try:
            detected=A.find_probe(ref)
        except Exception:
            detected=None
        probe=A.probe_from_hint(ref,detected,cx,cy,r)
        yy,xx=np.ogrid[:h,:w]
        disk=(xx-cx)**2+(yy-cy)**2<=r*r
        base=np.asarray(probe["mask"],bool)|disk
        base=_grow(base,max(2.,min(6.,.035*r))) # blurred rim is not cell
        tracker=OutlineTracker(ref,mask.astype(bool),base)
        parallelism=max(1,min(3,int(parallelism)))
        # Bound prefetch to one decoded sample and one normalised sample.
        # Large images avoid the extra buffer; nothing is kept per source frame.
        if parallelism>1:
            tracker.correlation_executor=workers.enter_context(ThreadPoolExecutor(
                max_workers=parallelism,thread_name_prefix="afm-fft"))
        decoder=(workers.enter_context(ThreadPoolExecutor(max_workers=1,
                   thread_name_prefix="afm-decode")) if parallelism>1 and frame.nbytes+ref.nbytes<=32*1024**2 else None)
        quick=quick_fps is not None
        if quick and (not np.isfinite(quick_fps) or not 5<=float(quick_fps)<=60):
            raise ValueError("Quick analysis rate must be between 5 and 60 frames/s.")
        frame_step=max(1,int(math.ceil(fps/float(quick_fps)))) if quick else 1
        frames=np.arange(start,end+1,frame_step,dtype=np.int64)
        if quick and frames[-1]!=end:
            frames=np.append(frames,np.int64(end))
        n=len(frames)
        if progress_callback is not None and progress_callback(0,n):
            return None
        status=np.zeros(n,np.uint8);lengths=np.full(n,np.nan);widths=lengths.copy()
        areas=lengths.copy();occluded=lengths.copy();confidence=lengths.copy()
        centers=np.full((n,2),np.nan);axes=centers.copy();ends=np.full((n,2,2),np.nan)
        probe_xy=centers.copy();probe_ok=np.zeros(n,bool);times=lengths.copy()
        stride=max(1,math.ceil(n/PREVIEW_LIMIT))
        saved_frames=[];saved_points=[];saved_hidden=[]
        prev_x,prev_y=cx,cy
        live_reference=None
        def read_sample(i):
            # Only this function accesses the decoder after the reference.
            # No random seeks, no synthesized frames and no skipped damage checks.
            for _ in range(int(frames[i]-frames[i-1])):
                good,picture=cap.read()
                if not good or picture is None:
                    return None
            stamp=float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000.
            bad=bool(getattr(cap,"last_was_bad",False))
            norm=None if bad else A.norm_gray(picture)[0]
            return picture,stamp,bad,norm
        stamp=float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000.
        pending=decoder.submit(read_sample,1) if decoder and n>1 else None
        processed=0
        for i in range(n):
            if i:
                sample=pending.result() if decoder else read_sample(i)
                if sample is None:
                    # Do not silently advertise an unreadable suffix as a
                    # successful full-range scientific measurement.
                    break
                frame,stamp,bad,norm=sample
                pending=decoder.submit(read_sample,i+1) if decoder and i+1<n else None
            else:
                bad=False;norm=ref
            times[i]=stamp
            if bad:
                got=tracker.missing()
            else:
                reliable=True
                if i:
                    try:
                        m=A._measure_probe(norm,probe,prev_x,prev_y)
                    except Exception:
                        m=None
                    reliable=(m is not None and np.isfinite(m[:2]).all() and
                              0<=m[0]<w and 0<=m[1]<h and
                              math.hypot(m[0]-prev_x,m[1]-prev_y)<=max(8.,.65*r))
                    if reliable:
                        prev_x,prev_y=float(m[0]),float(m[1])
                occ=_shift(base,round(prev_y-cy),round(prev_x-cx))
                got=tracker.step(norm,occ,reliable)
                probe_xy[i]=(prev_x,prev_y);probe_ok[i]=reliable
            status[i]=got["status"];confidence[i]=got["confidence"]
            occluded[i]=got["occluded_fraction"]
            g=got["geometry"]
            if g is not None:
                lengths[i]=g["length"];widths[i]=g["width"];areas[i]=g["area"]
                centers[i]=g["center"];axes[i]=g["axis"];ends[i]=g["ends"]
            if i%stride==0 or i==n-1:
                p,hid=_sample_outline(got["mask"],got["hidden"],cv2)
                saved_frames.append(frames[i]);saved_points.append(p);saved_hidden.append(hid)
            # Preview is an optional read-only observer of the measurements.
            # The baseline is identical to shortening_metrics, even if the
            # first directly observed frame is outside the recent window.
            if preview_callback is not None and live_reference is None and status[i]==MEASURED and np.isfinite(lengths[i]) and lengths[i]>0:
                live_reference=float(lengths[i])
            processed=i+1
            if i%10==0 or i==n-1:
                if preview_callback is not None:
                    try:
                        lo=max(0,i+1-240)
                        preview_callback(frame, got, frames[lo:i+1], status[lo:i+1],
                                         lengths[lo:i+1], live_reference, fps,
                                         (prev_x,prev_y,r), bool(probe_ok[i]), float(probe_diameter_um)/(2*r))
                    except Exception:
                        # A lossy preview is never a scientific measurement or
                        # a reason to fail/cancel the actual analysis.
                        pass
                if progress_callback is not None and progress_callback(i+1,n):
                    return None
        if processed<n:
            raise ValueError(f"Video decoding stopped at frame {int(frames[processed]):,}; "
                             f"{processed:,} of {n:,} selected frames were processed. "
                             "Try a shorter range or a repaired copy of the video.")
        # Camera timestamps when usable (retain frame indices for fusion);
        # nominal frame time otherwise. Missing images remain missing.
        nominal=frames/fps
        valid=np.isfinite(times)
        ts=times[valid]
        src="frame / fps"
        if len(ts)>2 and np.all(np.diff(ts)>0):
            dt=np.median(np.diff(ts)/np.diff(frames[valid]))
            if .00005<dt<2.:
                if abs(ts[0]-nominal[valid][0])>max(1.,2./fps):
                    times[valid]+=nominal[valid][0]-ts[0]
                t=np.interp(frames,frames[valid],times[valid])
                # Extrapolate only the time axis, never cell measurements.
                last=np.flatnonzero(valid)[-1]
                if last<n-1:
                    t[last+1:]=t[last]+(frames[last+1:]-frames[last])*dt
                src="video timestamps"
            else: t=nominal
        else: t=nominal
        um=float(probe_diameter_um)/(2*r)
        if not np.isfinite(lengths).any():
            raise ValueError("The cell could not be followed. Choose a sharper relaxed frame and check the cell outline and sphere.")
        metrics=shortening_metrics(t,status,lengths,um)
        result=dict(method=QUICK_METHOD if quick else METHOD,video_path=video_path,frames=frames,t=t,fps=fps,
                    start_frame=start,end_frame=end,time_source=src,status=status,
                    length_px=lengths,width_px=widths,area_px=areas,center_xy=centers,
                    axis_xy=axes,ends_xy=ends,occluded_fraction=occluded,
                    confidence=confidence,probe_xy=probe_xy,probe_reliable=probe_ok,
                    um_per_px=um,probe_diameter_um=float(probe_diameter_um),sphere_radius_px=r,
                    preview_frames=np.asarray(saved_frames),preview_xy=np.asarray(saved_points,dtype=np.float32),
                    preview_hidden=np.asarray(saved_hidden,bool),reference_outline=contour,
                    **metrics)
        if quick:
            result.update(preliminary=True,frame_step=frame_step,requested_quick_fps=float(quick_fps),
                          effective_sample_fps=float(fps/frame_step),source_frame_count=end-start+1)
        return result
    finally:
        try:
            workers.close()  # the decoder must stop before its capture is released
        finally:
            cap.release()
