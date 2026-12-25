"""Two wooden picks, two layers past cobble, eight-block straight segments."""
from mine_stone import Stone,main,math
from mine_light import enhance

class Dual(Stone):
    turn_every=8
    picks=2
    budget=5200
    leg=None
    corner=0
    ore_hint=False

    def choose(self,im,s,t):
        x,z=s['x'],s['z']
        event=None
        if (self.target_depth is not None and self.base-round(s['y'])>=self.target_depth
            and t>=self.wait and abs(s['y']-round(s['y']))<=.025 and s['air']==300
            and s['hand']=='wooden_pickaxe' and not (s['coal'] or s['torch'])):
            if self.leg is None or self.leg[2]!=self.heading:
                self.leg=(x,z,self.heading)
            u,v,h=self.leg
            heading=math.radians(h)
            travel=(z-v)*math.cos(heading)-(x-u)*math.sin(heading)
            if self.turn_every and travel>=self.turn_every and self.origin is not None:
                # Alternate left/right so four turns never make a closed square.
                self.heading+=90 if self.corner%2==0 else -90
                self.corner+=1
                event=dict(distance=travel,heading=self.heading)
                self.leg=(x,z,self.heading)
                self.blocked=0
                self.origin=None
                self.replan()
        name,keys,meta=super().choose(im,s,t)
        if name=='chop' and self.hits==1:
            _,info=enhance(im)
            # Only extend the strike on a possible ore face, never infer success.
            self.ore_hint=info['hint'] and meta['stage']<2 and self.stone_depth is not None
            meta['vision']=info
        meta.update(corners=self.corner,turn_event=event,ore_hint=self.ore_hint)
        return name,keys,meta

if __name__=='__main__':main(Dual,'mine_dual01')
