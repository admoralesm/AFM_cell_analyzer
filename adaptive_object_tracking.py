"""Reference-anchored online appearance learning for AFM object localization.

No pretrained network, extra dependency, training service or invented positions.
Each model learns a slowly updated template only from confidently observed frames.
Original templates and reference circle radius remain immutable. Search is bounded;
global recovery is attempted on loss, then at most every 8 frames.
"""
from __future__ import annotations
import math
import numpy as np

MISSING, LOCAL, RECOVERED, PARTIAL = 0, 1, 2, 3


def _crop(image, x, y, width, height):
    """Integer sample patch without extrapolating outside the field."""
    x, y = int(round(x)), int(round(y))
    if x < 0 or y < 0 or x+width > image.shape[1] or y+height > image.shape[0]:
        return None
    return np.ascontiguousarray(image[y:y+height, x:x+width], dtype=np.float32)


def _similarity(a, b):
    a=np.asarray(a,dtype=np.float32); b=np.asarray(b,dtype=np.float32)
    if a.shape!=b.shape or a.size<4: return -1.
    a=a-a.mean(); b=b-b.mean()
    norm=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.clip(np.sum(a*b)/norm,-1,1)) if norm>1e-8 else -1.


def _peak_candidates(cv, image, templ, top_left, pad, count=2):
    """Return separate template peaks and subpixel refinement. No zero padding."""
    th,tw=templ.shape[:2]; h,w=image.shape[:2]
    if min(th,tw)<3 or float(np.std(templ))<.012: return []
    x,y=top_left
    l=max(0,int(math.floor(x-pad))); t=max(0,int(math.floor(y-pad)))
    r=min(w,int(math.ceil(x+tw+pad))); b=min(h,int(math.ceil(y+th+pad)))
    if r-l<tw or b-t<th: return []
    corr=np.asarray(cv.matchTemplate(image[t:b,l:r],templ,cv.TM_CCOEFF_NORMED),dtype=np.float32)
    corr=np.where(np.isfinite(corr),corr,-2.)
    out=[]
    for _ in range(count):
        j,i=np.unravel_index(int(np.argmax(corr)),corr.shape); score=float(corr[j,i])
        if score<=-1:break
        def sub(a,c,d):
            den=a-2*c+d
            return float(np.clip(.5*(a-d)/den,-.5,.5)) if den< -1e-8 else 0.
        dx=sub(corr[j,i-1],score,corr[j,i+1]) if 0<i<corr.shape[1]-1 else 0.
        dy=sub(corr[j-1,i],score,corr[j+1,i]) if 0<j<corr.shape[0]-1 else 0.
        out.append((l+i+dx,t+j+dy,score))
        # Suppress the same object's neighborhood, not other candidates.
        rx=max(3,tw//3); ry=max(3,th//3)
        corr[max(0,j-ry):j+ry+1,max(0,i-rx):i+rx+1]=-2.
    return out


def _sample(image,x,y):
    """Bilinear observations with explicit visibility, no border replication."""
    h,w=image.shape[:2]; x=np.asarray(x,float);y=np.asarray(y,float)
    valid=(x>=0)&(y>=0)&(x<=w-1)&(y<=h-1)
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
    jx=np.minimum(ix+1,w-1);jy=np.minimum(iy+1,h-1)
    dx=x-ix;dy=y-iy
    v=(1-dy)*((1-dx)*image[iy,ix]+dx*image[iy,jx])+dy*((1-dx)*image[jy,ix]+dx*image[jy,jx])
    return v,valid


class SphereTracker:
    """Circle-edge appearance plus local geometry and periodic wider search.

    Ring contrast is trained on visible reference sectors, ignoring the rod's
    rear direction and occluded sectors. The stored score is an agreement
    fraction, NOT a probability. An actually absent sphere stays absent.
    """
    def __init__(self,cv,reference,probe,measure,visible,detect,recovery_candidate):
        self.cv=cv;self.radius=float(probe["radius"]);self.probe=dict(probe)
        self.measure=measure;self.visible=visible;self.detect=detect
        self.recovery_candidate=recovery_candidate
        self.pos=np.asarray(probe["center"],float);self.vel=np.zeros(2)
        self.misses=0;self.last_global=-100;self.frame=-1
        self.accepted=0;self.updates=0
        theta=np.arange(48)*2*np.pi/48
        self.directions=np.column_stack((np.cos(theta),np.sin(theta)))
        contrast,valid=self._contrast(reference,self.pos)
        if probe.get("kind")=="rod":
            axis=np.asarray(probe.get("axis",(0,0)),float)
            valid=valid & ((self.directions@axis)>-.35)
        self.sectors=valid & (contrast>.055)
        self.ref_contrast=np.maximum(contrast,.055)
        self.learned=self.ref_contrast.copy()
        self.model_ready=int(self.sectors.sum())>=8
        self.half=max(3,int(math.ceil(1.25*self.radius)))
        n=2*self.half+1
        self.anchor=_crop(reference,*(self.pos-self.half),n,n)
        self.template=self.anchor.copy() if self.anchor is not None else None
        self.fixed_tip=bool(probe.get("fixed_tip_reference") and self.anchor is not None)
        self.fraction=self.pos-np.rint(self.pos)

    def _contrast(self,image,pos):
        a=self.directions
        inner=pos[None,:]+.72*self.radius*a
        outer=pos[None,:]+1.18*self.radius*a
        dark,v1=_sample(image,inner[:,0],inner[:,1])
        bright,v2=_sample(image,outer[:,0],outer[:,1])
        # The inside should be genuinely darker, not merely a bright cell edge.
        return bright-dark,v1&v2&(dark<.72)

    def score(self,image,pos):
        x,y=pos;h,w=image.shape[:2];r=self.radius
        if not np.isfinite([x,y]).all() or not (r<=x<=w-1-r and r<=y<=h-1-r):
            return 0.
        contrast,valid=self._contrast(image,np.asarray(pos,float))
        if not self.model_ready:
            # Weak initialization: require a real circular dark-edge signature,
            # not a blind geometry guess. Partial/ambiguous circles stay missing.
            eligible=valid & (contrast>.075)
            return float(eligible.sum()/len(valid))
        expected=np.maximum(.035,.32*np.minimum(self.ref_contrast,self.learned))
        observed=self.sectors & valid
        if observed.sum()<max(8,int(.55*self.sectors.sum())):
            return 0.
        good=observed & (contrast>=expected)
        return float(good.sum()/self.sectors.sum())

    def _geometry(self,image,seed,probe):
        m=self.measure(image,probe,*map(float,seed))
        if not self.visible(m,self.radius,image.shape):return None
        pos=np.asarray(m[:2],float)
        # Geometry must be tied to the candidate, not to a distant dark object.
        if np.linalg.norm(pos-seed)>max(4.,.85*self.radius):return None
        score=self.score(image,pos)
        if score<(.64 if self.model_ready else .55):return None
        return pos,float(m[2]),score

    def _appearance(self,image,seed,pad,global_search):
        if self.anchor is None:return None
        # Immutable reference is mandatory for re-identification; the learned
        # template may help locally but can never redefine object identity.
        peaks=_peak_candidates(self.cv,image,self.anchor,seed-self.half,pad,3)
        acceptable=[]
        for x,y,ncc in peaks:
            if ncc<(.65 if global_search else .57):continue
            pos=np.array([x+self.half,y+self.half])
            if self.fixed_tip:
                pos+=self.fraction
                if not global_search and np.max(np.abs(pos-seed)) >= pad-1:continue
                if ncc < (.90 if pad <= self.radius else .78):continue
            edge=self.score(image,pos)
            if edge<.70:continue
            acceptable.append((.65*ncc+.35*edge,pos,ncc,edge))
        if not acceptable:return None
        acceptable.sort(key=lambda q:q[0],reverse=True)
        best=acceptable[0]
        if global_search and len(acceptable)>1 and best[0]-acceptable[1][0]<.07:
            return None  # two convincing circles; don't silently switch objects
        pos=best[1]
        if self.fixed_tip:
            # A shaft can drag a darkness centroid far off a correctly
            # matched tip. Measure sharpness without recentering it.
            if len(acceptable)>1 and best[0]-acceptable[1][0]<.035:return None
            sharp=float("nan")
            if hasattr(self.cv,"Sobel"):
                tile=_crop(image,*(pos-self.half),*self.anchor.shape[::-1])
                if tile is not None:
                    q=self.cv.GaussianBlur(tile,(0,0),1.5)
                    edge=(q>.35)&(q<.65)
                    if edge.any():
                        dx=self.cv.Sobel(q,self.cv.CV_32F,1,0,ksize=3)
                        dy=self.cv.Sobel(q,self.cv.CV_32F,0,1,ksize=3)
                        sharp=float(np.hypot(dx[edge],dy[edge]).mean()/8)
            return pos,sharp,best[3]
        measured=self._geometry(image,pos,self.probe)
        if measured is not None:return measured
        # Appearance-matched centre is an image observation, but not the
        # original geometric edge-sharpness measure. Leave that measure NaN.
        return pos,float("nan"),best[3]

    def _learn(self,image,pos,score):
        self.accepted+=1
        if not self.model_ready or score<.85 or self.anchor is None or self.accepted%20:
            return
        patch=_crop(image,*(pos-self.half),*self.anchor.shape[::-1])
        if patch is None or _similarity(patch,self.anchor)<.80:return
        contrast,valid=self._contrast(image,pos)
        keep=self.sectors&valid&(contrast>.055)
        self.learned[keep]=.96*self.learned[keep]+.04*contrast[keep]
        self.template=.96*self.template+.04*patch
        self.updates+=1

    def step(self,image):
        self.frame+=1
        predict=self.pos+np.clip(self.vel,-self.radius,self.radius)
        candidate=None;state=LOCAL
        # After a gap, require a reference appearance match rather than
        # accepting the nearest dark object. During continuous motion,
        # geometry is corroborated by the learned ring contrast.
        if self.fixed_tip and not self.misses:
            candidate=self._appearance(image,predict,max(6,int(.5*self.radius)),False)
        elif not self.misses:
            candidate=self._geometry(image,predict,self.probe)
            if candidate is not None and self.anchor is not None:
                patch=_crop(image,*(candidate[0]-self.half),*self.anchor.shape[::-1])
                if patch is None or max(_similarity(patch,self.anchor),_similarity(patch,self.template))<.42:
                    candidate=None
        if candidate is None:
            state=RECOVERED
            candidate=self._appearance(image,predict,max(12,int(2.5*self.radius)),False)
        if candidate is None and self.frame-self.last_global>=8:
            self.last_global=self.frame
            candidate=self._appearance(image,self.pos,max(image.shape[:2]),True)
            # If the initial patch was unavailable, a fresh geometric
            # detection still must agree with radius, kind and ring evidence.
            if candidate is None and self.anchor is None:
                alt=self.detect(image)
                if self.recovery_candidate(alt,self.radius) and alt.get("kind")==self.probe.get("kind"):
                    candidate=self._geometry(image,np.asarray(alt["center"],float),dict(alt,radius=self.radius))
        if candidate is None:
            self.misses+=1;self.vel*=.5
            return None,MISSING,0.
        pos,sharp,score=candidate
        if self.misses:state=RECOVERED
        self.vel=.65*self.vel+.35*(pos-self.pos) if not self.misses else np.zeros(2)
        self.pos=pos;self.misses=0
        self._learn(image,pos,score)
        return (float(pos[0]),float(pos[1]),sharp),state,score


class CellTracker:
    """Reference-part consensus with online, high-confidence appearance updates.

    Parts span the reference outline. We track translation, NOT a newly
    segmented contour each frame; the existing end-profile length estimator
    remains responsible for contraction measurements.
    """
    def __init__(self,cv,reference,parts,cell,dark=.5):
        self.cv=cv;self.parts=parts;self.dark=dark
        self.bbox=tuple(cell["bbox"]);self.length=float(cell["length_px"])
        self.anchor=[];self.learned=[]
        for x,y,r,b in parts:
            t=_crop(reference,x,y,r-x,b-y)
            if t is not None and (min(t.shape)<3 or np.std(t)<.018 or np.mean(t<dark)>.65):t=None
            self.anchor.append(t);self.learned.append(None if t is None else t.copy())
        self.pos=np.zeros(2);self.vel=np.zeros(2);self.misses=0
        self.frame=-1;self.last_global=-100;self.accepted=0;self.updates=0

    def _visible(self,image,shift):
        x,y,r,b=self.bbox;dx,dy=shift;h,w=image.shape[:2]
        return 0<=x+dx and 0<=y+dy and r+dx<=w and b+dy<=h

    def _search(self,image,seed,pad,global_search=False,reference=False):
        candidates=[]
        for k,(x,y,r,b) in enumerate(self.parts):
            templ=self.anchor[k] if reference or global_search else self.learned[k]
            if templ is None:continue
            peaks=_peak_candidates(self.cv,image,templ,np.array([x,y])+seed,pad,2 if global_search else 1)
            if not peaks:continue
            for px,py,sc in peaks:
                if sc<(.67 if global_search else .53):continue
                patch=_crop(image,px,py,r-x,b-y)
                if patch is None or np.mean(patch<self.dark)>.65:continue
                original=_similarity(patch,self.anchor[k])
                # Adapted patches must retain their original identity.
                if original<(.62 if global_search else .40):continue
                candidates.append((k,np.array([px-x,py-y]),sc,original))
        if not candidates:return None
        tolerance=max(4.,min(13.,.10*self.length))
        groups=[]
        for k,p,sc,original in candidates:
            group={}
            for row in candidates:
                if np.linalg.norm(row[1]-p)<=tolerance:
                    if row[0] not in group or row[2]>group[row[0]][2]:group[row[0]]=row
            rows=list(group.values())
            weight=np.array([r[2] for r in rows])
            pos=np.average(np.array([r[1] for r in rows]),axis=0,weights=weight)
            if not self._visible(image,pos):continue
            fit=float(np.mean(weight))
            # Multiple independently matched pieces are preferable to one
            # overly strong patch. A single visible piece may continue a
            # known close track, never initialize/reacquire a distant one.
            if len(rows)==1 and (global_search or self.misses or fit<.78
                                  or np.linalg.norm(pos-seed)>max(5.,.12*self.length)):
                continue
            groups.append((len(rows),fit,pos,rows))
        if not groups:return None
        groups.sort(key=lambda row:(row[0],row[1]),reverse=True)
        best=groups[0]
        if global_search and any(row[0]==best[0] and best[1]-row[1]<.07 and
                      np.linalg.norm(row[2]-best[2])>2*tolerance for row in groups[1:]):
            return None
        return best

    def _learn(self,image,rows):
        self.accepted+=1
        if len(rows)<2 or self.accepted%20:return
        for k,pos,sc,original in rows:
            if min(sc,original)<.84:continue
            x,y,r,b=self.parts[k];patch=_crop(image,x+pos[0],y+pos[1],r-x,b-y)
            if patch is None or np.mean(patch<self.dark)>.25:continue
            # Tiny learning rate and immutable reference prevent progressive
            # substitution of sphere/background for the cell.
            self.learned[k]=.97*self.learned[k]+.03*patch
            self.updates+=1

    def step(self,image):
        self.frame+=1
        seed=self.pos+np.clip(self.vel,-12.,12.)
        hit=self._search(image,seed,12,reference=bool(self.misses))
        state=LOCAL
        if hit is None:
            hit=self._search(image,self.pos,45,reference=True)
            state=RECOVERED
        if hit is None and self.frame-self.last_global>=8:
            self.last_global=self.frame
            hit=self._search(image,self.pos,max(image.shape[:2]),True,True)
            state=RECOVERED
        if hit is None:
            self.misses+=1;self.vel*=.5
            return self.pos[0],self.pos[1],0.,MISSING,0
        count,score,pos,rows=hit
        if self.misses:state=RECOVERED
        elif count==1:state=PARTIAL
        self.vel=.7*self.vel+.3*(pos-self.pos) if not self.misses else np.zeros(2)
        self.pos=pos;self.misses=0
        self._learn(image,rows)
        return float(pos[0]),float(pos[1]),score,state,count
