"""Localize both ends independently to avoid locking the cell to a crossing probe."""
import numpy as np
from adaptive_object_tracking import _peak_candidates,_crop,_similarity

class EndPair:
    def __init__(self,cv,ref,cell):
        self.cv=cv
        self.L=float(cell["length_px"])
        self.axis=np.array(cell["axis"],float)
        self.center=np.array(cell["center"],float)
        self.r=int(np.clip(round(.105*self.L),7,26))
        self.origin=np.round(self.center+np.array([[-1],[1]])*(.5*self.L-.28*self.r)*self.axis)-self.r
        self.templates=[_crop(ref,*p,2*self.r+1,2*self.r+1) for p in self.origin]
        self.ready=all(t is not None and t.std()>.022 and np.mean(t<.47)<.18 for t in self.templates)
        self.masks=None
        if cell.get("box_params") is not None:
            self.masks=[]
            self.ready=True
            for t,origin in zip(self.templates,self.origin):
                if t is None:
                    self.ready=False
                    break
                mask=_crop(cell["mask"],*origin,*t.shape).astype("uint8")
                self.masks.append(mask)
                pixels=t[mask>0]
                if len(pixels)<36 or pixels.std()<.022 or np.mean(pixels<.47)>.18:
                    self.ready=False
        self.shift=np.zeros((2,2)); self.lost=0

        self.partial=False
        self.anchor=0
        self.settle=0

        self.edges=[]
        if self.ready:
            for t in self.templates:
                gx=cv.Sobel(t,cv.CV_32F,1,0)
                gy=cv.Sobel(t,cv.CV_32F,0,1)
                weight=gx*gx+gy*gy
                self.edges.append(weight/max(float(weight.sum()),1e-8))

        # Keep a narrow band on both sides of each reference tip for
        # validation only. Interior striations may repeat along the cell.
        self.last_search=None
        self.support_masks=[]
        self.rims=[]
        if self.ready and self.masks is not None:
            radius=max(2,round(self.r*.35))
            kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
            for t,m in zip(self.templates,self.masks):
                band=cv.dilate(m,kernel)!=cv.erode(m,kernel)
                self.rims.append(band & (t>.40))
                # Mask the cell interior once. Recompute visible pixels at
                # each offset so the beam cannot define the hidden tip.
                self.support_masks.append(m.astype("float32"))

    def _rim_score(self,img,k,shift):
        t=self.templates[k]
        patch=_crop(img,*(self.origin[k]+shift),*t.shape)
        if patch is None:return -1.
        band=self.rims[k]
        visible=band & (patch>.40)
        if visible.sum()<max(16,.48*band.sum()):return -1.
        inside=self.masks[k][visible]>0
        if min(inside.sum(),(~inside).sum())<6:return -1.
        ref=t[visible]; obs=patch[visible]
        # An internal patch can match the texture yet lack the transition
        # to the background that defines a cell end.
        outside=~inside
        contrast=float(ref[outside].mean()-ref[inside].mean())
        if abs(contrast)>.035:
            observed=float(obs[outside].mean()-obs[inside].mean())
            if observed*np.sign(contrast)<.28*abs(contrast):return -1.
        return _similarity(ref,obs)

    def _check_outline(self,img,a,b,partial=False):
        if not self.rims:return True
        movement=np.array([a,b])-self.shift
        change=np.linalg.norm(movement[1]-movement[0])
        travel=np.linalg.norm(movement.mean(axis=0))
        distortion=abs(np.linalg.norm(self.axis*self.L+b-a)-self.L)
        if not (self.lost or self.settle or change>.055*self.L or
                travel>max(3,.03*self.L) or distortion>.115*self.L):
            return True
        scores=[self._rim_score(img,k,d) for k,d in enumerate((a,b))]
        if partial:
            # A weak or hidden rim cannot establish a large length change.
            return max(scores)>.58 and (min(scores)>.34 or
                    (not self.lost and change<.035*self.L and distortion<.09*self.L))
        return min(scores)>.40 and sum(scores)>1.03

    def _relocate(self,img):
        """Find both tips across the field after the cell leaves local search."""
        if not self.rims:return None
        matches=[]
        for k,t in enumerate(self.templates):
            hits=[]
            for x,y,q in _peak_candidates(self.cv,img,t,self.origin[k],max(img.shape),6):
                if q<.65:break
                d=np.array([x,y])-self.origin[k]
                if self._rim_score(img,k,d)<.55:continue
                tile=_crop(img,x,y,*t.shape)
                m=self.masks[k]>0
                if tile is None or np.mean(tile[m]<.47)>.12:continue
                score=_similarity(t[m],tile[m])
                if score>.63:hits.append((d,min(score,q)))
            if not hits:return None
            matches.append(hits)
        pairs=[]
        for a,x in matches[0]:
            for b,y in matches[1]:
                v=self.axis*self.L+b-a
                length=np.linalg.norm(v)
                if not .68*self.L<length<1.22*self.L or v@self.axis<.93*length:continue
                pairs.append((x+y,a,b,v/length,length,min(x,y)))
        pairs.sort(key=lambda hit:hit[0],reverse=True)
        if not pairs or (len(pairs)>1 and pairs[0][0]-pairs[1][0]<.09):return None
        _,a,b,direction,length,q=pairs[0]
        self._commit(a,b)
        self.lost=0
        self.partial=False
        return (a+b)/2,direction,length,q,2

    def _supported(self,img,k,offset):
        # Evaluate visibility before optimizing: a hidden end must not slide
        # onto the rim of the sphere just because the rim has high contrast.
        tile=_crop(img,*(self.origin[k]+offset),*self.templates[k].shape)
        if tile is None:return False
        clear=self.cv.erode(tile,np.ones((3,3),np.uint8))>.32
        return float(self.edges[k][clear].sum())>=.16

    def _consistent(self,a,b,confidence):
        # Separate common translation from relative endpoint motion. Large
        # disagreements need stronger image evidence while the stage moves.
        delta=b-a
        # Cell shortening can move the centroid without moving the stage.
        # Gate only after substantial co-directional displacement, never
        # on centroid motion alone, and only commit state for accepted pairs.
        da,db=a-self.shift[0],b-self.shift[1]
        common=bool(da@db>0 and min(np.linalg.norm(da),np.linalg.norm(db))>max(4.,.032*self.L))
        transient=common or self.settle>0
        change=np.linalg.norm(delta-self.shift[1]+self.shift[0])/self.L
        distortion=abs(np.linalg.norm(self.axis*self.L+delta)/self.L-1)
        if transient and distortion>.09 and confidence<.80:return False
        if transient and confidence<.78 and (distortion>.032 or change>.032):return False
        return True

    def _partial(self,img,k,anchor):
        """Correlate the observable part of an endpoint, excluding the dark probe.

        Recompute both means and variances for the visible pixels at each
        translation. The other end only seeds the search, never the length.
        """
        cv=self.cv
        t=self.templates[k]
        h,w=t.shape
        pad=max(10,int(self.L*.21))
        center=self.origin[k]+anchor
        lt=np.maximum(0,np.rint(center-pad).astype(int))
        x,y=lt
        roi=img[y:int(center[1]+h+pad),x:int(center[0]+w+pad)]
        if roi.shape[0]<h or roi.shape[1]<w or roi.min()>.35:return None
        m=np.ones_like(t) if self.masks is None else self.support_masks[k]
        v=(roi>.34).astype('float32')
        z=roi*v
        def dot(a,b):
            return cv.matchTemplate(a,b,cv.TM_CCORR)
        n=np.maximum(dot(v,m),1)
        a=dot(z,m); b=dot(v,m*t)
        var=np.maximum(0,dot(z*z,m)-a*a/n)
        refvar=np.maximum(0,dot(v,m*t*t)-b*b/n)
        score=(dot(z,m*t)-a*b/n)/np.sqrt(np.maximum(1e-9,var*refvar))
        # Require structure in both views and a meaningful visible fraction.
        ok=(n>=max(60,.22*m.sum()))&(n<.93*m.sum())&(refvar>.025**2*n)&(var>.02**2*n)
        yy,xx=np.indices(n.shape)
        dx=xx+x-center[0];dy=yy+y-center[1]
        ok&=np.abs(dx*self.axis[1]-dy*self.axis[0])<max(5,.055*self.L)
        # Compare differential endpoint motion, cancelling rigid stage travel.
        prior=self.shift[k]-self.shift[1-k] if self.lost<4 else np.zeros(2)
        change=np.hypot(dx-prior[0],dy-prior[1])
        near=change<=max(4.,.05*self.L)
        ok &= ((score>.54)|((score>.49)&near&(self.lost<4)))
        ok &= ((np.hypot(dx,dy)<.11*self.L)|(score>.72))
        ok &= ((change<max(9.,.09*self.L))|(score>.72))
        quality=np.where(ok,score-.009*change-.002*np.hypot(dx,dy),-2.)
        j,i=np.unravel_index(quality.argmax(),quality.shape)
        if not (0<i<n.shape[1]-1 and 0<j<n.shape[0]-1 and .49<score[j,i]<=1.001):return None
        def sub(l,c,r):
            d=l+r-2*c
            return float(np.clip(.5*(l-r)/d,-.5,.5)) if d<-1e-6 else 0.
        u=sub(*score[j,i-1:i+2]);v1=sub(*score[j-1:j+2,i])
        shift=lt+[i+u,j+v1]-self.origin[k]
        return shift,float(score[j,i])

    def _commit(self,a,b):
        da,db=a-self.shift[0],b-self.shift[1]
        if da@db>0 and min(np.linalg.norm(da),np.linalg.norm(db))>max(4.,.032*self.L):
            self.settle=6
        self.shift=np.array([a,b])
        self.last_search=None

    def _recover(self,img,wide):
        cv=self.cv
        for k in (self.anchor,1-self.anchor):
            t=self.templates[k]
            pad=int(max(60,1.25*self.L)) if wide else max(14,self.r)
            for x,y,confidence in _peak_candidates(cv,img,t,self.origin[k]+self.shift[k],pad,2):
                if confidence<(.78 if wide else .70):continue
                tile=_crop(img,x,y,*t.shape)
                if tile is None or np.mean(tile<.47)>.1:continue
                anchor=np.array([x,y])-self.origin[k]
                # Before a contraction the two ends need not share a shift.
                # Check the covered end at its own match, not the anchor.
                if not self.rims and not self._supported(img,1-k,anchor):continue
                found=self._partial(img,1-k,anchor)
                if found is None:continue
                other,score=found
                if not self._supported(img,1-k,other) and (not self.rims or score<.62):continue
                a,b=(anchor,other) if k==0 else (other,anchor)
                vector=self.axis*self.L+b-a
                length=np.linalg.norm(vector)
                if not .77*self.L<length<1.10*self.L:continue
                if not self._consistent(a,b,min(score,confidence)):continue
                if self.rims:
                    # Test the unoccluded tip independently. A partly covered tip
                    # cannot be required to show the entire perimeter.
                    if confidence<.80 and self._rim_score(img,k,anchor)<.33:continue
                    if abs(length/self.L-1)>.105:
                        if score<.73 or not self._check_outline(img,a,b,True):continue
                self.anchor=k
                self._commit(a,b)
                self.lost=0
                self.partial=True
                return (a+b)/2,vector/length,length,min(score,confidence),4
        return None

    def _visible_pair(self,img):
        """Match two clear caps independently, including their outer edges.

        A narrow box can exclude nearly all texture at a tapered tip.
        Require support from the reference boundary and cell interior
        in addition to the larger patch. Never infer one end from the other.
        """
        if not self.rims:return None
        from adaptive_object_tracking import _similarity
        offsets=[]
        scores=[]
        pad=max(16,round(.19*self.L))
        for k,t in enumerate(self.templates):
            origin=self.origin[k]+self.shift[k]
            hits=_peak_candidates(self.cv,img,t,origin,pad,2)
            if not hits:return None
            x,y,q=hits[0]
            if q<.66 or (len(hits)>1 and hits[1][2]>q-.055):return None
            offset=np.array([x,y])-self.origin[k]
            if np.max(np.abs(offset-self.shift[k]))>=pad-1:return None
            tile=_crop(img,x,y,*t.shape)
            if tile is None or np.mean(tile<.45)>.035:return None
            rim=self._rim_score(img,k,offset)
            if rim<.44:return None
            m=self.masks[k]>0
            inside=_similarity(t[m],tile[m])
            if inside<.40 and (inside<.24 or rim<.64 or q<.69):return None
            offsets.append(offset)
            scores.append(q)
        a,b=offsets
        v=self.axis*self.L+b-a
        length=np.linalg.norm(v)
        if not .68*self.L<length<1.22*self.L or v@self.axis<.93*length:return None
        if abs(length/self.L-1)>.13 and min(scores)<.82:return None
        if not self._consistent(a,b,min(scores)):return None
        state=2 if self.lost else 1
        self._commit(a,b)
        self.lost=0
        self.partial=False
        return (a+b)/2,v/length,length,min(scores),state

    def step(self,img):
        self.settle=max(0,self.settle-1)
        if self.partial:
            hit=self._recover(img,False)
            if hit is not None:return hit

        clear=self._visible_pair(img)
        if clear is not None:return clear
        pads=[max(45,3*self.r)]
        if not self.lost:
            pads.insert(0,max(8,int(.7*self.r)))
        if self.lost and self.lost%8==1:
            pads.append(int(1.25*self.L))
        for pad in pads:
            choices=[]
            for k,t in enumerate(self.templates):
                origin=self.origin[k]+self.shift[k]
                peaks=(_peak_candidates(self.cv,img,t,origin,pad,2) if self.masks is None else
                       masked_candidates(self.cv,img,t,self.masks[k],origin,pad))
                candidates=[]
                for x,y,s in peaks:
                    if pad>max(45,3*self.r) and s<.78:continue
                    if s<((.63 if pad<40 else .65) if self.masks is not None else (.53 if pad<40 else .60)):continue
                    tile=_crop(img,x,y,*t.shape)
                    if tile is None:continue
                    sample=tile if self.masks is None else tile[self.masks[k]>0]
                    if np.mean(sample<.47)>.20 or (self.masks is not None and sample.std()<.016):continue
                    if s<.76 and np.mean(sample<.47)>.04:continue
                    candidates.append((np.array([x,y])-self.origin[k],s))
                choices.append(candidates)
            best=None
            for a,sa in choices[0]:
                for b,sb in choices[1]:
                    vector=self.axis*self.L+b-a
                    length=np.linalg.norm(vector)
                    if not .68*self.L<length<1.22*self.L or vector@self.axis<.93*length:continue
                    change=np.linalg.norm(b-a-self.shift[1]+self.shift[0])
                    if self.masks is not None:
                        # A fast contraction may move both ends between frames.
                        # Reject inconsistent transverse motion and weak recoveries.
                        d=b-a-self.shift[1]+self.shift[0]
                        if abs(d@[-self.axis[1],self.axis[0]])>max(5,.065*self.L):continue
                        if change>max(8,.09*self.L) and min(sa,sb)<.68:continue
                    elif not self.lost and change>max(8,.09*self.L):continue
                    if not self._consistent(a,b,min(sa,sb)):continue
                    if not self._check_outline(img,a,b):continue
                    # A large differential shift needs independent evidence
                    # at both caps rather than a repeated interior feature.
                    if self.rims and abs(length/self.L-1)>.13:
                        if min(self._rim_score(img,0,a),self._rim_score(img,1,b))<.67:continue
                    score=sa+sb-.012*change
                    if best is None or score>best[0]:best=(score,a,b,min(sa,sb),vector/length,length)
            if best is not None:
                _,a,b,conf,axis,length=best
                self._commit(a,b)
                self.partial=False
                state=2 if self.lost or pad>=40 else 1
                self.lost=0
                return (a+b)/2,axis,length,conf,state
        if self.rims:
            # Retry promptly when the field changes after an occlusion,
            # while bounding full-image searches on long stationary gaps.
            small=self.cv.resize(img,(80,60),interpolation=self.cv.INTER_AREA)
            changed=self.last_search is None or np.mean(np.abs(small-self.last_search)>.055)>.002
            if self.lost%8==0 or (changed and self.lost%2==0):
                self.last_search=small
                wide=self._relocate(img)
                if wide is not None:return wide
        hit=self._recover(img,self.lost%8==0)
        if hit is not None:return hit
        self.lost+=1
        return None

def transform(points,center,axis,offset,direction,ratio=1.):
    """Rotate a reference ROI with the observed axis and adjust axial extent."""
    u=np.asarray(axis,float); v=np.asarray(direction,float)
    p=np.asarray(points,float)-center
    return (center+np.asarray(offset)+np.outer(p@u*ratio,v)+
            np.outer(p@np.array([-u[1],u[0]]),[-v[1],v[0]]))

def rounded_box(params,shape):
    """Generate a rotated reference polygon in video pixels, clockwise from +x."""
    v=np.asarray(params,float)
    if v.shape!=(6,) or not np.isfinite(v).all():
        raise ValueError("Expected center x/y, length, width, angle and corner radius.")
    x,y,L,W,degrees,r=v
    h,w=shape[:2]
    if not (16<=L<=np.hypot(w,h) and 6<=W<=L and 0<=r<=W/2 and 0<=degrees<=180):
        raise ValueError("Check the long and short axes and corner radius.")
    arcs=[]
    for j,(i,k) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        phi=np.linspace(j*np.pi/2,(j+1)*np.pi/2,13 if r else 1)
        arcs.append(np.column_stack((i*(L/2-r)+r*np.cos(phi),k*(W/2-r)+r*np.sin(phi))))
    a=np.deg2rad(degrees)
    pts=np.vstack(arcs)@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])+[x,y]
    if (pts<0).any() or (pts>[w-1,h-1]).any():
        raise ValueError("Move or shrink the rectangle to keep it inside the frame.")
    return pts.tolist()


def fit_box(points,shape):
    """Fit initial controls to the selected contour. Allow user correction."""
    h,w=shape[:2]
    p=np.asarray(points,float).reshape(-1,2)
    if len(p)<3:
        return [w/2,h/2,max(16.,min(w,h)*.32),max(6.,min(w,h)*.07),90.,min(w,h)*.02]
    center=p.mean(axis=0)
    axis=np.linalg.eigh(np.cov((p-center).T))[1][:,-1]
    angle=float(np.degrees(np.arctan2(axis[1],axis[0]))%180)
    rot=np.array([axis,[-axis[1],axis[0]]])
    uv=(p-center)@rot.T
    low,high=uv.min(axis=0),uv.max(axis=0)
    x,y=center+(low+high)/2@rot
    L,W=high-low
    if W>L:L,W,angle=W,L,(angle+90)%180
    return [float(x),float(y),max(16.,float(L)),max(6.,float(W)),angle,float(W*.30)]


def masked_candidates(cv,img,t,mask,origin,pad):
    """Correlate only the part of each endpoint template inside the cell."""
    x,y=origin
    h,w=t.shape
    l,b=max(0,int(np.floor(x-pad))),max(0,int(np.floor(y-pad)))
    right=min(img.shape[1],int(np.ceil(x+pad+w)))
    end=min(img.shape[0],int(np.ceil(y+pad+h)))
    if right-l<w or end-b<h:return []
    result=cv.matchTemplate(img[b:end,l:right],t,cv.TM_CCOEFF_NORMED,mask=mask)
    result=np.where(np.isfinite(result)&(result<=1.001),result,-2.)
    peaks=[]
    def sub(a,c,d):
        den=a-2*c+d
        return float(np.clip(.5*(a-d)/den,-.5,.5)) if den< -1e-8 else 0.
    for _ in range(2):
        j,i=np.unravel_index(result.argmax(),result.shape)
        score=float(result[j,i])
        if score<.5:break
        if 0<i<result.shape[1]-1 and 0<j<result.shape[0]-1:
            dx=sub(result[j,i-1],score,result[j,i+1])
            dy=sub(result[j-1,i],score,result[j+1,i])
            peaks.append((l+i+dx,b+j+dy,score))
        result[max(0,j-h//3):j+h//3+1,max(0,i-w//3):i+w//3+1]=-2
    return peaks
