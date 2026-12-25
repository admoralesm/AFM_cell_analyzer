"""Localize both ends independently to avoid locking the cell to a crossing probe."""
import numpy as np
from adaptive_object_tracking import _peak_candidates,_crop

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
        self.shift=np.zeros((2,2)); self.lost=0

    def step(self,img):
        for pad in ([max(8,int(.7*self.r)),max(45,3*self.r)] if not self.lost else [max(45,3*self.r)]):
            choices=[]
            for k,t in enumerate(self.templates):
                peaks=_peak_candidates(self.cv,img,t,self.origin[k]+self.shift[k],pad,2)
                candidates=[]
                for x,y,s in peaks:
                    if s<(.53 if pad<40 else .60):continue
                    tile=_crop(img,x,y,*t.shape)
                    if tile is None or np.mean(tile<.47)>.20:continue
                    candidates.append((np.array([x,y])-self.origin[k],s))
                choices.append(candidates)
            best=None
            for a,sa in choices[0]:
                for b,sb in choices[1]:
                    vector=self.axis*self.L+b-a
                    length=np.linalg.norm(vector)
                    if not .68*self.L<length<1.22*self.L or vector@self.axis<.93*length:continue
                    change=np.linalg.norm(b-a-self.shift[1]+self.shift[0])
                    if not self.lost and change>max(8,.09*self.L):continue
                    score=sa+sb-.012*change
                    if best is None or score>best[0]:best=(score,a,b,min(sa,sb),vector/length,length)
            if best is not None:
                _,a,b,conf,axis,length=best
                self.shift=np.array([a,b])
                state=2 if self.lost or pad>=40 else 1
                self.lost=0
                return (a+b)/2,axis,length,conf,state
        self.lost+=1
        return None

def transform(points,center,axis,offset,direction,ratio=1.):
    """Rotate a reference ROI with the observed axis and adjust axial extent."""
    u=np.asarray(axis,float); v=np.asarray(direction,float)
    p=np.asarray(points,float)-center
    return (center+np.asarray(offset)+np.outer(p@u*ratio,v)+
            np.outer(p@np.array([-u[1],u[0]]),[-v[1],v[0]]))
