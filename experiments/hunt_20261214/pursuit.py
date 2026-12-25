"""Controlled real-game probe. No teacher sensors and no integration into DayAgent."""
import argparse
from collections import Counter, deque
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from hunt_probe import HERE, ROOT, guard, load_models
from final_bc_wood.features import snapshot, pov_array, MEAT_ITEMS


def pale_body(im, u, v):
    """Find a neutral bright patch near the detector, excluding the sky band."""
    import cv2
    mask = (im.min(2)>125) & (np.ptp(im,axis=2)<18)
    mask[:12] = False
    n, labels, stats, center = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    valid = [i for i in range(1,n) if stats[i,4]>=25 and stats[i,1]>12
             and abs(center[i,0]-64*u)<=22 and abs(center[i,1]-64*v)<=22]
    if not valid:
        return None
    i = max(valid,key=lambda k:stats[k,4])
    return float(center[i,0]/64),float(center[i,1]/64),int(stats[i,4]),int((labels[40:,10:54]==i).sum())


def distant_patch(im, yaw, heading):
    """Maintain a short bearing track after the network loses a pale body."""
    import cv2
    mask = (im.min(2)>115) & (np.ptp(im,axis=2)<22)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    options = []
    for i in range(1,n):
        x,y = centers[i]
        area = int(stats[i,4])
        if not (3<=area<=85 and 18<y<45 and 3<x<61):
            continue
        dx = math.degrees(math.atan((x-31.5)/15))
        delta = abs((yaw+dx-heading+180)%360-180)
        if delta<=32:
            options.append((delta,dx,y,area))
    return min(options) if options else None


class Tracker:
    def __init__(self, models):
        self.visual, self.threshold, self.net, self.cfg = models
        self.history = deque(maxlen=4)
        self.recent = deque(maxlen=2)
        self.last_seen = self.last_try = -100
        self.last_direction = 0.
        self.last_pitch = 0.
        self.last_linked = -100
        self.last_conf = 0.
        self.sightings = deque(maxlen=12)
        self.far_lock = -100
        self.last_pos = None
        self.stalls = 0
        self.last_attempt_pos = None
        self.repeats = 0
        self.last_pale = self.last_brake = -100
        self.last_step = -100
        self.patch_heading = None

    def choose(self, obs, tick):
        import torch
        s = snapshot(obs)
        im = pov_array(obs)
        with torch.inference_mode():
            heat = self.visual.scores(torch.as_tensor(im[None]))[0].numpy()
            y,x = np.unravel_index(heat.argmax(),heat.shape)
            conf = float(heat[y,x])
            u,v = (x+.5)/32, (y+.5)/32
            self.history.append((im.copy(), [s['pitch']/90,u,v,conf]))
            a = b = 0.
            far = 1.
            if len(self.history) == 4:
                images, scalars = map(np.stack, zip(*self.history))
                output = self.net(torch.as_tensor(images[None]),torch.as_tensor(scalars[None],dtype=torch.float32))
                a,b,far = [float(output[k].softmax(-1)[0,j]) for k,j in
                           [('alignment',1),('attack',1),('range',2)]]
        seen = conf >= self.threshold
        ready = a >= self.cfg['alignment_threshold'] and b >= self.cfg['attack_threshold'] and far < .5
        confirmed = ready and seen and any(r[0] for r in self.recent) and any(r[1] for r in self.recent)
        self.recent.append((ready,seen))
        info = dict(tick=tick, center=[u,v], confidence=conf, alignment=a, attack_score=b,
                    far=far, seen=seen, ready=ready, confirmed=confirmed, hand=s['hand'],
                    xyz=[s['x'],s['y'],s['z']], yaw=s['yaw'], pitch=s['pitch'])
        pos = (s['x'],s['z'])
        self.stalls = self.stalls+1 if self.last_pos and math.dist(pos,self.last_pos)<.08 else 0
        self.last_pos = None
        def move(kind, dx=0., dy=0., walk=False, **extra):
            if walk and tick-self.last_pale<=12 and kind!='collect':
                # Pitch lags the change in apparent size. Use the projected
                # body as an earlier stop signal, then leave time for coasting.
                large = body and (body[2]>=85 or body[3]>=30)
                if large or s['pitch']>18:
                    if tick-self.last_step<8 or (body and body[2]>=180 and body[1]>.54):
                        walk = False
                        kind = 'coast'
                    else:
                        info['walk_ticks'] = 1 if large else 2
            if walk:
                self.last_step = tick
                self.last_pos = pos
                info.setdefault('walk_ticks',2 if s['pitch']>=19 and kind in ('approach','align_body','follow') else 4)
            camera = np.array([np.clip(dy,-45-s['pitch'],60-s['pitch']),dx],np.float32)/4
            return dict(info,action=kind),dict(camera=camera,forward=int(walk),
                        jump=int(walk and self.stalls>=2),**extra)
        body = pale_body(im, u if seen else .5, v if seen else .56)
        if s['wooden_sword'] and s['hand'] != 'wooden_sword':
            return move('equip',equip='wooden_sword')
        if s['life'] < 10 or s['air'] < 290:
            return move('stop')
        if body and seen and body[2]>=45 and abs(body[0]-u)<.24 and abs(body[1]-v)<.24:
            self.last_pale = tick
        if body and tick-self.last_pale<=24:
            cx,cy,area,low = body
            info['pale_patch'] = body
            if low>180 and cy>.62 and tick-self.last_seen<=16:
                # The animal crossed the lower FOV. Cancel forward inertia and
                # re-acquire from RGB. A patch itself never authorizes a hit.
                step_back = tick-self.last_brake>12
                self.last_brake = tick
                self.recent.clear()
                self.repeats = 0
                return move('brake',np.clip((cx-.5)*75,-15,15),9,back=int(step_back))
            if seen and area>=45 and abs(cx-u)<.24 and abs(cy-v)<.24:
                # Blend towards the torso when the peak drifts to a face/edge.
                u,v = .4*u+.6*cx,.4*v+.6*cy
                info['aim_point'] = [u,v]
        if not seen:
            if tick-self.last_brake<=12:
                return move('settle')
            if tick-self.last_pale<=120 and self.patch_heading is not None:
                point = distant_patch(im,s['yaw'],self.patch_heading)
                if point:
                    _,dx,y,area = point
                    self.patch_heading = s['yaw']+dx
                    info['patch_area'] = area
                    # Steering only. No confidence, ready or vote is generated here.
                    return move('track_patch',np.clip(dx*.7,-20,20),
                                np.clip((y-31.5)*1.3,-9,9),abs(dx)<32,
                                sprint=int(area<22 and abs(dx)<18))
            if tick-self.far_lock<=40 and tick-self.last_seen<=40:
                diff = (self.last_direction-s['yaw']+180)%360-180
                return move('close_gap',np.clip(diff,-15,15),
                            np.clip(9-s['pitch'],-6,6),abs(diff)<20)
            if tick-self.last_try <= 20:
                return move('collect',walk=True)
            if tick-self.last_seen <= 32:
                diff = (self.last_direction-s['yaw']+180)%360-180
                # Short blind travel is bounded to the flat diagnostic arena.
                # A single detection permits a four-tick probe only.
                duration = 20 if tick-self.last_linked<=28 else 4
                walk = (tick-self.last_seen <= duration and abs(diff)<20 and
                        (self.last_conf>.25 or tick-self.last_linked<=28))
                return move('follow' if walk else 'reacquire',np.clip(diff,-10,10),
                            np.clip(self.last_pitch-s['pitch'],-6,6),walk)
            return move('search',30,12-s['pitch'])
        dx,dy = [math.degrees(math.atan((z-.5)*4.29)) for z in (u,v)]
        linked = tick-self.last_seen <= 8 and abs((s['yaw']+dx-self.last_direction+180)%360-180)<30
        self.last_seen = tick
        self.last_direction = s['yaw']+dx
        if tick-self.last_pale<=20:
            self.patch_heading = self.last_direction
        self.last_pitch = float(np.clip(s['pitch']+dy,4,28))
        self.last_conf = conf
        if far>.65 and s['pitch']<22 and abs(v-.5)<.17:
            # A distant detector peak can be intermittent at 64 px. Match
            # world-relative bearings across sweeps rather than screen x.
            for old_tick, bearing in self.sightings:
                if 8<=tick-old_tick<=112 and abs((self.last_direction-bearing+180)%360-180)<18:
                    self.far_lock = tick
                    break
            self.sightings.append((tick,self.last_direction))
        else:
            self.far_lock = -100
            self.sightings.clear()
        if linked:
            self.last_linked = tick
        centered = abs(u-.5) <= .13 and abs(v-.5) <= .15
        if self.last_attempt_pos is not None and math.dist(pos,self.last_attempt_pos)>.4:
            self.repeats = 0
        # The model can stay confident while the animal has moved off the crosshair.
        # After two attempts without displacement, change the view and step again.
        if seen and linked and self.repeats >= 2 and tick-self.last_try>=8:
            self.repeats = 0
            return move('reposition',np.clip(dx*.55,-12,12),np.clip(dy*.45,-7,7),centered)
        pale = tick-self.last_pale<=8
        peak_centered = abs(info['center'][0]-.5)<.10 and abs(info['center'][1]-.5)<.11
        if pale and not (ready and (centered or peak_centered) and linked) and (abs(u-.5)>.065 or abs(v-.5)>.085):
            return move('align_body',np.clip(dx*.60,-15,15),np.clip(dy*.55,-10,10),
                        linked and far>.65 and abs(dx)<20)
        if confirmed and linked and (centered or peak_centered) and tick-self.last_try >= 16:
            self.last_try = tick
            self.last_attempt_pos = pos
            self.repeats += 1
            return move('attempt', attack=1)
        if ready and (centered or peak_centered) and linked:
            return move('wait')
        walk = linked and abs(dx)<23 and (far>=.5 or tick-self.last_try<=24 or tick%20==0)
        if pale and body and abs(dx)<20 and not ready:
            walk = body[2]<180
        return move('approach' if walk else 'aim', np.clip(dx*.55,-14,14),np.clip(dy*.45,-9,9),walk)


def scene(seed, species):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    class Flat(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),
                    h.AgentStartPlacement(x=.5,y=64.,z=.5,yaw=0.,pitch=10.)]
        def create_server_world_generators(self):
            return [h.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            return [h.DrawingDecorator('<DrawEntity x="2" y="64" z="5" type="%s"/>'%species)]
    return SurviveDayWrapper(Flat(seed).make(),action_repeat=1,strip_reward=True)


def run(path, seed, species, ticks):
    from survive_day.survive_specs import require_java8
    require_java8()
    tracker = Tracker(load_models())
    path.mkdir()
    env = scene(seed,species)
    frames, actions = [], Counter()
    try:
        obs = env.reset()
        assert set(obs) <= {'pov','inventory','equipped_items','life_stats','location_stats'}
        assert not snapshot(obs)['meat']
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for tick in range(ticks):
                if tick%4 == 0:
                    decision, motion = tracker.choose(obs,tick)
                    frames.append(obs['pov'].copy())
                    actions[decision['action']] += 1
                    f.write(json.dumps(decision)+'\n')
                action = env.action_space.no_op()
                action.update(motion)
                if tick%4>=decision.get('walk_ticks',4):
                    action['forward']=0
                if tick%4:
                    action['equip']='none'
                obs,_,done,_ = env.step(action)
                state = snapshot(obs)
                if done or state['meat'] or decision['action']=='stop':
                    break
        np.savez_compressed(path/'frames.npz',frames=np.stack(frames),ticks=np.arange(len(frames))*4)
        result = dict(species=species,seed=seed,ticks=tick+1,actions=dict(actions),
                      meat={k:state[k] for k in MEAT_ITEMS if state[k]},standard_only=True,
                      supplied_animal=True,supplied_sword=True,flat=True)
        (path/'result.json').write_text(json.dumps(result,indent=2))
        print('PILOT',result,flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--species',nargs='+',default=['Cow','Pig'],choices=['Cow','Pig','Sheep','Rabbit','Chicken'])
    parser.add_argument('--ticks',type=int,default=480)
    parser.add_argument('--start',type=int,default=8510)
    parser.add_argument('--worker',type=int)
    args = parser.parse_args()
    out = HERE/args.out
    if args.worker:
        return run(out/args.species[0], args.worker, args.species[0], args.ticks)
    out.mkdir()
    for i, species in enumerate(args.species):
        guard()
        print('START',species,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,args.out,'--species',species,
                        '--ticks',str(args.ticks),'--worker',str(args.start+i)],check=True)
        guard()
        print('CLOSED',species,flush=True)


if __name__ == '__main__':
    main()
