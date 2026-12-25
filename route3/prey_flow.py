"""Single-target optical steering between detector frames. Never authorizes attacks."""
import math
import cv2
import numpy as np


def angle(px):
    return math.degrees(math.atan((px-64.)/32.))


class PreyFlow:
    def __init__(self):
        self.last=self.anchor=-100
        self.prev=self.points=None
        self.velocity=0.
        self.edge=None
        self.close_until=-1

    def seed(self,t,d):
        x,y,u,v=d['box']
        self.w,self.h=u-x,v-y
        self.cx,self.cy=(x+u)/2,(y+v)/2
        xs=np.linspace(x+.2*self.w,u-.2*self.w,6)
        ys=np.linspace(y+.2*self.h,v-.2*self.h,6)
        self.points=np.stack(np.meshgrid(xs,ys),-1).reshape(-1,1,2).astype('f')
        self.anchor=t
        self.kind=d['kind']
        self.distance=float(d.get('range_estimate',10.))
        self.edge=None

    def follow(self,gray):
        if self.points is None:return False
        p=self.points
        q,a,err=cv2.calcOpticalFlowPyrLK(self.prev,gray,p,None,winSize=(11,11),maxLevel=2)
        rev,b,_=cv2.calcOpticalFlowPyrLK(gray,self.prev,q,None,winSize=(11,11),maxLevel=2)
        keep=((a&b).ravel().astype(bool)&(err.ravel()<32)&
              (np.linalg.norm((rev-p)[:,0],axis=1)<1.5)&
              (q[:,0,:]>0).all(axis=1)&(q[:,0,:]<127).all(axis=1))
        if keep.sum()<6:
            self.points=None
            return False
        self.points=q[keep]
        src,dst=p[keep,0],q[keep,0]
        dx,dy=np.median(dst-src,axis=0)
        self.cx+=float(dx)
        self.cy+=float(dy)
        # Compare the same surviving features, so losing points on one side
        # does not by itself make an approaching animal appear smaller.
        r=np.linalg.norm(src-np.median(src,axis=0),axis=1)
        nr=np.linalg.norm(dst-np.median(dst,axis=0),axis=1)
        if (r>2).sum()>=6:
            scale=float(np.clip(np.median(nr[r>2]/r[r>2]),.78,1.65))
            self.w*=scale
            self.h*=scale
            self.distance/=scale
        return True

    def step(self,t,im,s,d=None):
        if t!=self.last+1:self.__init__()
        if d is None and t-self.anchor>14 and self.edge is None:return
        gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        fresh=d is not None
        same=self.last==t-1 and (not fresh or self.kind==d['kind'])
        if fresh:self.seed(t,d)
        valid=fresh or (t-self.anchor<=14 and self.follow(gray))
        self.prev,self.last=gray,t
        if valid:
            dx,dy=angle(self.cx),angle(self.cy)
            bearing=s['yaw']+dx
            change=(bearing-getattr(self,'bearing',bearing)+180)%360-180
            self.velocity=(.45*self.velocity+.55*change if same and abs(change)<30 else 0.)
            self.bearing=bearing
            self.elevation=s['pitch']+dy
            if self.distance<1.5 or max(self.w,self.h)>49:
                self.close_until=t+4
            if abs(dx)>42 or (t<=self.close_until and abs(dx)>19):
                self.edge=(t,1 if dx>0 else -1)
            elif abs(dx)<12:self.edge=None
            lead=float(np.clip(self.velocity*.8,-6,6))
            # Smooth tiny distant-box jitter. Use the full correction for
            # close crossings or rapid lateral motion.
            gain=1. if self.distance<2.5 or abs(self.velocity)>4 else .55
            camera=np.clip([.33*dy,gain*(.48*dx+lead)],[-10,-22],[10,22]).astype('f')
            camera[0]=np.clip(camera[0],-60-s['pitch'],70-s['pitch'])
            return camera,t<=self.close_until or abs(dx)>30,dict(
                source='box' if fresh else 'flow',x=round(self.cx,2),y=round(self.cy,2),
                distance=round(self.distance,2),points=len(self.points))
        if self.edge:
            age,sign=t-self.edge[0],self.edge[1]
            if age<=5:
                return np.array([np.clip(13-s['pitch'],-6,6),sign*17.],'f'),True,dict(
                    source='edge',direction=sign)
            self.edge=None
        if t<=self.close_until:
            return np.zeros(2,'f'),True,dict(source='brake')
