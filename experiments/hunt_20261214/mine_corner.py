"""Keep the player footprint inside a single column when entering a new leg."""
from mine_dual import Dual,main,math
from mine_hybrid import turn

class Corner(Dual):
    shifts=0
    def choose(self,im,s,t):
        if (self.target_depth is not None and self.base-round(s['y'])>=self.target_depth
            and t>=self.wait and abs(s['y']-round(s['y']))<=.025 and s['air']==300
            and s['hand']=='wooden_pickaxe' and not (s['coal'] or s['torch'])
            and abs(turn(self.heading-s['yaw']))<2 and self.hits==0 and self.stage==0
            and self.origin is None and self.shifts<2):
            a=math.radians(self.heading)
            # Positive lateral offset means the player is right of the cell centre.
            off=-(s['x']%1-.5)*round(math.cos(a))-(s['z']%1-.5)*round(math.sin(a))
            if abs(off)>.18:
                raw,_,p=self.predict(im,s)
                self.shifts+=1
                self.wait=t+12
                return 'center',dict(sneak=1,left=int(off>0),right=int(off<0)),dict(
                    raw=raw,probs=p,offset=off,heading=self.heading,flat=True,
                    stone_depth=self.stone_depth,target_depth=self.target_depth,depth=self.base-round(s['y']))
        name,act,m=super().choose(im,s,t)
        if name=='walk':self.shifts=0
        return name,act,m

if __name__=='__main__':main(Corner,'mine_corner01')
