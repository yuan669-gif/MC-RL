"""Standard-observation active hunting. No policy input from seed or scene commands."""
from pathlib import Path
import sys, math
import cv2
import numpy as np
import torch
from hunt_probe import HERE,guard
from pursuit import snapshot
from hunt_search import FlashCheck,Relocate,angle,background
from follow_target import colors,appearance,find_patch
from wood_shore_escape import shore_features
BASE=HERE/'native_128'
sys.path.insert(0,str(BASE/'hunt_crop_01'))
from train import crop,Verifier,frozen,CLASSES,candidate_batch,WEIGHT,digest
CROP=BASE/'hunt_crop_01/crop_best.pt'

def offset(p):
    return math.degrees(math.atan((p-64)/32))

def red_change(before,now,b):
    # Camera is held still immediately after a strike. Require a new local
    # red component. Broad screen tints, old red objects and orange are excluded.
    red=colors(now)['red'] & ~before
    x,y,u,v=b
    a=max(0,int(x)-16); c=min(128,int(u)+16)
    d=max(0,int(y)-18); e=min(128,int(v)+18)
    if red.sum()>4600:return None
    n,_,stats,centers=cv2.connectedComponentsWithStats(red[d:e,a:c].astype(np.uint8))
    if n<=1:return None
    j=1+int(stats[1:,4].argmax())
    size=int(stats[j,4])
    if size<max(12,min(45,.047*(u-x)*(v-y))):return None
    return float(centers[j,0]+a),float(centers[j,1]+d),size

class Vision:
    def __init__(self):
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        self.model=frozen()
        self.verifier=Verifier()
        self.verifier.load_state_dict(torch.load(CROP,map_location='cpu',weights_only=True)['state_dict'])
        self.verifier.eval()

    @torch.inference_mode()
    def __call__(self,im):
        det=candidate_batch(self.model,torch.from_numpy(im[None]),mode='objectness',min_score=.19)[0].tolist()
        if not det:return []
        patches=np.stack([crop(im,d[:4]) for d in det])
        ver=self.verifier(torch.from_numpy(patches)).softmax(1).tolist()
        result=[]
        for d,p in zip(det,ver):
            x,y,u,v,obj,prod=d[:6]
            w,h=u-x,v-y
            if min(w,h)<4:continue
            cx=(x+u)/2; cy=(y+v)/2
            cls=d[6:12]
            k=int(np.argmax(cls[:4]))
            aux=prod/obj
            mass=sum(cls[:4])
            # A soft vote. A crop alone cannot promote scenery to prey.
            score=.38*obj+.32*aux+.2*mass+.10*sum(p[:4])
            result.append(dict(box=d[:4],cx=cx,cy=cy,w=w,h=h,kind=CLASSES[k],
                obj=obj,aux=aux,mass=mass,wolf=cls[4],crop_wolf=p[4],
                crop_prey=sum(p[:4]),score=score))
        return result

class ActiveHunter:
    drop_search = None

    @staticmethod
    def in_reach(d):
        return max(d['w'],d['h'])>=(9 if d['kind']=='chicken' else 12)

    def __init__(self,vision=None):
        self.predict=vision or Vision()
        self.hazard=FlashCheck()
        self.roam=Relocate()
        self.roam.reset()
        self.pending=None
        self.last_attack=-100
        self.last_life=20
        self.avoid=[]
        self.last_move=None
        self.stuck=0
        self.clear()

    def clear(self):
        self.last=-100
        self.hit=-100
        self.misses=0
        self.count=0
        self.look=''
        self.lock=0.
        self.elev=0.
        self.start=-100
        self.verified=False

    def choose(self,obs,t):
        assert set(obs)<={'pov','inventory','equipped_items','life_stats','location_stats'}
        s=snapshot(obs)
        im=np.ascontiguousarray(obs['pov'])
        assert im.shape==(128,128,3)
        low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        pos=(s['x'],s['z'])
        yaw,pitch=s['yaw'],s['pitch']
        life=s['life']
        hurt=life<self.last_life-.15
        self.last_life=life
        if self.last_move is not None:
            self.stuck=self.stuck+1 if math.dist(pos,self.last_move)<.10 else 0
        self.last_move=None
        row=dict(tick=t,xyz=[s['x'],s['y'],s['z']],yaw=yaw,pitch=pitch,life=life,air=s['air'],
                 seen=False,confirmed=False,hand=s['hand'],hurt=hurt,blocked=self.stuck)
        def move(name,dx=0.,dy=0.,walk=0,**kwargs):
            row.update(action=name,misses=self.misses,hit_age=t-self.hit if self.hit>=0 else None)
            if walk:
                row['walk_ticks']=int(walk)
                self.last_move=pos
            cam=[np.clip(dy,max(-18,-62-pitch),min(18,70-pitch)),np.clip(dx,-30,30)]
            return row,dict(camera=np.array(cam,np.float32)/4,forward=int(walk>0),**kwargs)

        def abandon(why):
            self.avoid.append((t+64,self.lock,pos))
            self.clear()
            self.stuck=0
            self.pending=None
            self.roam.reset()
            return move(why,30,8-pitch)

        if life<10:return move('stop')
        if s['hand']!='wooden_sword':return move('equip',equip='wooden_sword')
        if s['air']<300:
            self.clear()
            self.pending=None
            return move('surface',0,-12-pitch,4,jump=1)
        hazard=self.hazard.hazard(low,s,t,row)
        if hazard:
            self.clear()
            self.pending=None
            self.roam.reset()
            return move('retreat',back=1) if hazard=='back' else move('avoid',30,8-pitch)
        if hurt and t-self.last_attack<=32:
            self.avoid.append((t+96,self.lock,pos))
            self.clear()
            self.pending=None
            self.roam.reset()
            return move('break_contact',30,0,back=1)
        # A hit raises confidence for this track only. No feedback first
        # changes range/aim, repeated misses retire this bearing temporarily.
        flash=None
        if self.pending is not None:
            before,b=self.pending
            flash=red_change(before,im,b)
            if flash:
                x,y,area=flash
                row.update(feedback='flash',flash_pixels=area,attempt_tick=self.last_attack)
                self.hit=self.last=t
                self.lock=yaw+offset(x)
                self.elev=pitch+offset(y)
                self.verified=True
                self.misses=0
                self.pending=None
            elif t-self.last_attack<8 and not getattr(self,'directional_search',False):
                return move('observe')
            elif t-self.last_attack>=8:
                self.pending=None
                self.misses+=1
                row.update(feedback='no_flash',attempt_tick=self.last_attack)
                if self.misses>=3:return abandon('miss_limit')
        if self.stuck>=4 and not getattr(self,'pursuit_hint',None):return abandon('unstick')
        self.avoid=[a for a in self.avoid if t<a[0] and math.dist(pos,a[2])<5]
        det=self.predict(im)
        row['candidates']=len(det)
        wolves=[d for d in det if d['wolf']>=.50 or d['crop_wolf']>.92 and d['wolf']>.12]
        options=[]
        for d in det:
            dx,dy=offset(d['cx']),offset(d['cy'])
            bearing=yaw+dx
            resume=(self.hit>=0 and getattr(self,'directional_search',False)
                    and 0<=t-self.hit<=24 and d['kind']==getattr(self,'contact_kind',None))
            linked=(t-self.last<=12 or resume) and abs(angle(bearing-self.lock))<34 and abs(pitch+dy-self.elev)<39
            flow=getattr(self,'flow_hint',None)
            by_flow=bool(flow and flow[0]==d['kind'] and abs(angle(bearing-flow[1]))<25
                         and abs(pitch+dy-flow[2])<28 and d['score']>=.47 and d['obj']>=.22)
            linked=linked or by_flow
            boosted=linked and t-self.hit<=48
            if d in wolves or any(abs(angle(bearing-b))<25 for _,b,_ in self.avoid):continue
            if d['cy']<10 or d['cy']>120:continue
            if d['mass']<.32 or (d['aux']<.27 and not boosted):continue
            track=getattr(self,'pursuit_hint',None)
            matching=track and d['kind']==track[0] and abs(angle(bearing-track[1]))<25 and abs(pitch+dy-track[2])<30
            matching=matching or by_flow
            if matching:
                if d['score']>=.40 and d['obj']>=.19 and not background(im,int(d['cx']),int(d['cy'])):
                    row.setdefault('track_hint',[d['kind'],float(bearing),float(pitch+dy)])
            if not boosted and (d['score']<(.47 if linked else .55) or d['obj']<(.22 if linked else .29)):continue
            if not boosted and background(im,int(d['cx']),int(d['cy'])):continue
            # A nearby pack is especially risky when the central white animal
            # alternates between chicken and sheep under changes of viewpoint.
            if any(w['obj']>=.42 for w in wolves) and d['kind'] in ('chicken','sheep') and not boosted:
                row['pack_risk']=True
                continue
            rank=d['score']+.36*linked+.2*boosted-.003*abs(dx)+min(d['h'],42)*.003
            options.append((rank+(.5 if matching else 0),d,linked,dx,dy))

        if self.drop_search is not None:
            collect=self.drop_search(self,s,t,row,options,move)
            if collect is not None:
                return collect
        if options:
            _,d,linked,dx,dy=max(options,key=lambda item:item[0])
            if not linked:
                self.clear()
                self.start=t
            self.last=t
            self.count+=1
            self.lock,self.elev=yaw+dx,pitch+dy
            if t-self.start>108 and t-self.hit>48 and not getattr(self,'directional_search',False):
                return abandon('timeout')
            self.roam.reset()
            x,y,u,v=d['box']
            centered=x<=64<u and y<=64<v
            close=self.in_reach(d)
            hot=t-self.hit<=48
            # Soft evidence is bounded. Only current observations can start an attack.
            evidence=min(1.,d['score']+.21*hot-.075*self.misses)
            risk=any(a['box'][0]-2<=64<=a['box'][2]+2 and a['box'][1]-2<=64<=a['box'][3]+2 for a in wolves)
            ready=centered and close and not risk and evidence>=.48 and t-self.last_attack>=16
            row.update(seen=True,confirmed=bool(hot or self.count>=2),target=d,evidence=evidence,
                       ready=ready,centered=centered,near=close,wolf_conflict=risk)
            if ready:
                masks=colors(im)
                self.look=appearance(masks,int(d['cx']),int(d['cy']))
                self.pending=masks['red'],d['box']
                self.last_attack=self.hazard.last_attempt=t
                return move('attempt',attack=1)
            if risk:return abandon('avoid_wolf')
            # Correct vertical error on slopes, keep closing until in reach.
            turn=np.clip(.67*dx,-28,28)
            tilt=np.clip(.62*dy,-16,16)
            if self.stuck>=4 and not close:
                self.stuck=0
                return move('prey_sidestep',turn,tilt,right=1)
            walk=0
            if abs(dx)<24 and pitch<56:
                if not close:walk=4
                elif self.misses and t-self.last_attack<=12:walk=2
                elif t-self.last_attack<16 and (hot or pitch<26):walk=2
                elif abs(dx)<12 and abs(dy)<12 and pitch<30:walk=2
            if t-self.last_attack>=16 and self.misses and evidence<.48:
                if getattr(self,'directional_search',False) and row.get('track_hint'):
                    # A weak, linked detection supports aiming but not a strike.
                    return move('aim',turn,tilt)
                return abandon('weak_after_miss')
            return move('approach' if walk else 'aim',turn,tilt,walk,jump=int(walk and self.stuck>0))
        if any(d['obj']>=.46 and abs(d['cx']-64)<26 and abs(d['cy']-64)<30 for d in wolves):
            self.clear()
            return move('avoid_wolf',30,8-pitch)
        if t-self.hit<=36 and t-self.last<=12:
            ex=angle(self.lock-yaw),self.elev-pitch
            masks=colors(im)
            patch=find_patch(masks,'red',ex,36) if t-self.hit<=8 else None
            if not patch and self.look:patch=find_patch(masks,self.look,ex,23)
            if patch:
                dx,dy=offset(patch[0]),offset(patch[1])
                self.lock,self.elev=yaw+dx,pitch+dy
                self.last=t
                return move('pursue',.65*dx,.55*dy,3 if abs(dx)<25 else 0)
            return move('pickup',.55*ex[0],.45*ex[1],3)
        if t-self.last<=8:
            return move('reacquire',.6*angle(self.lock-yaw),.5*(self.elev-pitch),2 if self.misses else 0)
        self.clear()
        self.roam.watch(t,s,0,0.)
        return self.roam.step(low,s,row)
