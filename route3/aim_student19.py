"""BC proposes a turn or a step after a trunk is locked. Preserve escape and safety."""
from steering19 import HERE,np,A,vector
from collections import Counter
class Aim:
    def __init__(self):
        with np.load(HERE/'steering19'/'filtered.npz',allow_pickle=False) as z:
            assert tuple(z['names'])==A
            self.tree=[z[k] for k in ('left','right','feature','threshold','action')]
    def apply(self,x):
        left,right,feature,threshold,action=self.tree
        x=np.asarray(x,dtype=np.float32)
        i=0
        while left[i]>=0:i=left[i] if x[feature[i]]<=threshold[i] else right[i]
        return int(action[i])

def attach(base,enabled):
    class Recipe(base.recipe_class):
        def choose(self,obs,s):
            before=sum(self.wood_counts[k] for k in ('escape_scan','escape_walk'))
            cmd=super().choose(obs,s)
            if self.phase!='wood' or cmd not in A[:7] or s['air']<300 or s['life']<=10:return cmd
            if self.batch.active or self.probe.get('water_recovery') or 'lava_pixels' in self.probe:return cmd
            if before!=sum(self.wood_counts[k] for k in ('escape_scan','escape_walk')):
                self.aim_stats['escape']+=1
                return cmd
            target=self.probe.get('first_target')
            if target is None or self.probe.get('first_target_action') not in ('center_pitch','center_yaw','approach'):return cmd
            guess=A[self.aim_model.apply(vector(target))]
            self.aim_stats['eligible']+=1
            if guess!=cmd:
                self.aim_stats['different']+=1
                if guess=='tree_step' or cmd=='tree_step':
                    # A new forward action would bypass the approach budget and
                    # safety gate. Preserve all motion decisions in this trial.
                    self.aim_stats['motion_guard']+=1
                    return cmd
                self.aim_stats['turn_difference']+=1
                self.aim_events.append([self.mem.ticks,cmd,guess,vector(target)])
            if cmd=='tree_step':return cmd
            self.aim_stats['directions']+=1
            return guess if enabled else cmd
    class Trial(base):
        recipe_class=Recipe
        def __init__(self):
            super().__init__()
            assert isinstance(self.wood,Recipe)
            self.wood.aim_model=Aim()
            self.wood.aim_stats=Counter()
            self.wood.aim_events=[]
        def summary(self,t,s):
            return dict(super().summary(t,s),aim_active=enabled,aim_counts=dict(self.wood.aim_stats),aim_diff=self.wood.aim_events)
    return Trial

