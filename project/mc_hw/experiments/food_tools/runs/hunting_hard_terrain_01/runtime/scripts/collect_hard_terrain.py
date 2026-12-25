"""TRAINING ONLY: paired RGB frames with/without static animal, never official environment.
Local commands are available only in this custom scene; production policy receives RGB only.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from mc_rl.features import snapshot,pov_array
from mc_rl.privileged import _build_handlers,extract
from mc_rl.hunt_render_grounding import render_mask
from collect_natural_hunt_labels import choose_ground


def hard_decorations(seed):
    rng=np.random.default_rng(seed);snow=seed%2==0;floor='snow' if snow else 'stone'
    draw=[f'<DrawCuboid x1="-24" y1="63" z1="-24" x2="24" y2="63" z2="24" type="{floor}"/>']
    for cx,cz in [(-7,6),(7,6),(-7,-7),(8,-7)]:
        h=int(rng.integers(1,4));material='dirt' if snow else 'stone'
        draw.append(f'<DrawCuboid x1="{cx-2}" y1="64" z1="{cz-2}" x2="{cx+2}" y2="{63+h}" z2="{cz+2}" type="{material}"/>')
        if snow:draw.append(f'<DrawCuboid x1="{cx-2}" y1="{64+h}" z1="{cz-2}" x2="{cx+2}" y2="{64+h}" z2="{cz+2}" type="snow"/>')
    for x,z in [(-4,4),(5,10),(-10,-3),(4,-9)]:
        draw.append(f'<DrawCuboid x1="{x}" y1="64" z1="{z}" x2="{x}" y2="68" z2="{z}" type="log"/>')
        draw.append(f'<DrawCuboid x1="{x-2}" y1="68" z1="{z-2}" x2="{x+2}" y2="70" z2="{z+2}" type="leaves"/>')
    if not snow:
        draw.extend(['<DrawCuboid x1="-5" y1="64" z1="-5" x2="-5" y2="67" z2="6" type="stone"/>','<DrawCuboid x1="6" y1="64" z1="-5" x2="6" y2="67" z2="6" type="stone"/>','<DrawCuboid x1="-5" y1="64" z1="7" x2="6" y2="67" z2="7" type="stone"/>'])
        for x,z in [(-3,7),(9,-2),(-9,1)]:draw.append(f'<DrawBlock x="{x}" y="64" z="{z}" type="dirt"/>')
    return ''.join(draw)


def choose_ground(state,priv,min_d=3,max_d=7):
    from collect_natural_hunt_labels import cell
    candidates=[]
    for x in range(-7,8):
        for z in range(-7,8):
            distance=math.hypot(x,z)
            if not min_d<=distance<=max_d:continue
            for y in range(-3,2):
                floor=cell(priv,x,y,z);above=cell(priv,x,y+1,z)
                if floor in (2,4,5,9,10) and above in (1,11) and cell(priv,x,y+2,z)==1:
                    height=.125 if above==11 else 0.
                    candidates.append((abs(y+1)+.03*distance,dict(x=math.floor(state['x'])+x+.5,y=math.floor(state['y'])+y+1+height,z=math.floor(state['z'])+z+.5)))
    return min(candidates,key=lambda q:q[0])[1] if candidates else None

def make_env(seed,stage):
    from mc_rl.privileged import BLOCK_CODES
    BLOCK_CODES.update(snow=10,snow_layer=11)
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers,spaces
    from minerl.herobraine.hero.handlers.agent.action import Action
    class LocalTrainingCommand(Action):
        def __init__(self):super().__init__('local_training_command',spaces.Box(low=0,high=255,shape=(1024,),dtype=np.uint8))
        def xml_template(self):return '<ChatCommands/>'
        def from_universal(self,x):return self.space.no_op()
        def to_hero(self,x):
            command=bytes(np.asarray(x,dtype=np.uint8)).split(b'\0',1)[0].decode('ascii')
            if not command:return ''
            if command.split()[0] not in ('/summon','/tp','/kill','/time','/gamerule','/weather'):raise ValueError('Training command not allowed')
            return 'chat '+command
    grid,entities,ray=_build_handlers()
    class Scene(SurviveDayEnvSpec):
        def create_observables(self):return super().create_observables()+[grid(),entities(),ray()]
        def create_actionables(self):return super().create_actionables()+[LocalTrainingCommand()]
        def create_server_world_generators(self):
            return super().create_server_world_generators() if stage=='natural' else [handlers.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_agent_start(self):
            return [] if stage=='natural' else [handlers.AgentStartPlacement(x=.5,y=64,z=.5,yaw=0.,pitch=8.)]
        def create_server_initial_conditions(self):return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=(1000,6000,11000)[seed%3]),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            if stage=='hard':return [handlers.DrawingDecorator(hard_decorations(seed))]
            if stage in ('flat','natural'):return []
            rng=np.random.default_rng(seed);draw=[]
            for i in range(45):
                x,z=map(int,rng.integers(-14,15,2));kind=('red_flower','yellow_flower','tallgrass')[i%3];draw.append(f'<DrawBlock x="{x}" y="64" z="{z}" type="{kind}"/>')
            for x,z in [(-5,6),(6,9),(-8,-4),(7,-7)]:
                draw.extend([f'<DrawCuboid x1="{x}" y1="64" z1="{z}" x2="{x}" y2="68" z2="{z}" type="log"/>',f'<DrawCuboid x1="{x-2}" y1="68" z1="{z-2}" x2="{x+2}" y2="70" z2="{z+2}" type="leaves"/>'])
            if stage=='slope':
                for i in range(1,4):draw.append(f'<DrawCuboid x1="{-3+i}" y1="64" z1="{3+i}" x2="{3+i}" y2="{63+i}" z2="{7+i}" type="grass"/>')
            return [handlers.DrawingDecorator(''.join(draw))]
    return SurviveDayWrapper(Scene(seed).make(),action_repeat=1,strip_reward=True,max_episode_steps=24000)

def command(env,text):
    a=env.action_space.no_op();raw=np.frombuffer(text.encode('ascii'),np.uint8);a['local_training_command'][:len(raw)]=raw
    obs,_,done,_=env.step(a)
    if done:raise RuntimeError('Training scene ended during command')
    return obs

def settle(env,ticks=10):
    frames=[];obs=None
    for _ in range(ticks):
        obs,_,done,_=env.step(env.action_space.no_op())
        if done:raise RuntimeError('Training scene ended while settling')
        frames.append(pov_array(obs))
    return obs,np.median(np.stack(frames[-3:]),axis=0).astype(np.uint8)

def remove_subject(env):
    command(env,'/tp @e[tag=grounding_subject] 0 -100 0');command(env,'/kill @e[tag=grounding_subject]')

def collect(seed,stage,out,poses):
    env=make_env(seed,stage);rng=np.random.default_rng(seed);images=[];masks=[];boxes=[];present=[];metadata=[];rejected=[]
    try:
        obs=env.reset()
        for cmd in ['/gamerule doMobSpawning false','/gamerule doDaylightCycle false','/gamerule randomTickSpeed 0','/weather clear','/kill @e[type=!Player]']:command(env,cmd)
        obs,_=settle(env,30);state=snapshot(obs)
        if stage=='natural' and (state['air']<290 or state['life']<18):return dict(seed=seed,stage=stage,skipped='unsafe_natural_spawn')
        for i in range(poses):
            remove_subject(env);yaw=float(rng.uniform(-175,175));pitch=float(rng.uniform(0,24));command(env,f'/tp @p ~ ~ ~ {yaw:.3f} {pitch:.3f}');obs,before=settle(env,12);state=snapshot(obs)
            if stage=='natural':
                min_distance=float(rng.uniform(2.5,6.));ground=choose_ground(state,extract(obs),min_distance,min_distance+3.)
                if ground is None:rejected.append(dict(pose=i,reason='no_ground'));continue
                x,y,z=ground['x'],ground['y'],ground['z']
                target_yaw=math.degrees(math.atan2(-(x-state['x']),z-state['z']));h=math.hypot(x-state['x'],z-state['z']);target_pitch=math.degrees(math.atan2(state['y']+1.62-y-.65,h));yaw=target_yaw+float(rng.uniform(-38,38));pitch=float(np.clip(target_pitch+rng.uniform(-9,9),0,40));command(env,f'/tp @p ~ ~ ~ {yaw:.3f} {pitch:.3f}');obs,before=settle(env,12)
            else:
                distance=float(rng.uniform(1.5,4.) if i%2==0 else rng.uniform(4.,10.));angle=math.radians(yaw+float(rng.uniform(-55,55)));x=state['x']-math.sin(angle)*distance;z=state['z']+math.cos(angle)*distance;y=64.
                if stage=='slope' and 0<=x<=6 and 4<=z<=10:y=67.
            species='cow' if (i//2)%2==0 else 'pig';rotation=int(rng.integers(-180,180))
            nbt='{NoAI:1b,NoGravity:1b,Silent:1b,Invulnerable:1b,Tags:["grounding_subject"],Rotation:['+str(rotation)+'f,0f]}'
            command(env,f'/summon minecraft:{species} {x:.3f} {y:.3f} {z:.3f} '+nbt);obs,animal=settle(env,14)
            nearby=[e for e in extract(obs)['entities'] if e['name'] in ('Cow','Pig')]
            if not nearby:raise RuntimeError('Summon did not produce an observed animal; verify training command permissions')
            remove_subject(env);obs,after=settle(env,14)
            residual=[e for e in extract(obs)['entities'] if e['name'] in ('Cow','Pig')]
            if residual:raise RuntimeError('Animal remained in background; refuse negative label')
            mask,quality=render_mask(before,animal,after)
            # Background negatives have explicitly no remaining cow/pig nearby; dataset records observer range limitation.
            images.append(after);masks.append(np.zeros((64,64),np.uint8));boxes.append([-1,-1,-1,-1]);present.append(False);metadata.append(dict(seed=seed,pose=i,kind='empty',stage=stage))
            if mask is not None:
                images.append(animal);masks.append(mask);boxes.append(quality['box']);present.append(True);metadata.append(dict(seed=seed,pose=i,kind=species,stage=stage,quality=quality))
            else:rejected.append(dict(pose=i,**quality))
            if i%5==0:print('PAIR_COLLECT',stage,seed,i,'positive',sum(present),'rejected',len(rejected),flush=True)
        if not images:return dict(seed=seed,stage=stage,skipped='no_images')
        np.savez_compressed(out/f'world_{seed}.npz',pov=np.stack(images),mask=np.stack(masks),boxes=np.array(boxes,np.float32),present=np.array(present,bool));(out/f'metadata_{seed}.json').write_text(json.dumps(metadata,indent=2))
        from PIL import Image,ImageDraw
        picks=np.arange(len(images)) if poses<=6 else np.unique(np.linspace(0,len(images)-1,min(24,len(images))).astype(int));sheet=Image.new('RGB',(6*192,math.ceil(len(picks)/6)*216))
        for j,k in enumerate(picks):
            view=Image.fromarray(images[k]).resize((192,192),Image.NEAREST);draw=ImageDraw.Draw(view)
            if present[k]:draw.rectangle(tuple(int(v*3) for v in boxes[k]),outline='cyan',width=2)
            ox=j%6*192;oy=j//6*216;sheet.paste(view,(ox,oy));ImageDraw.Draw(sheet).text((ox,oy+193),f'{seed}:{k} animal={int(present[k])}',fill='white')
        sheet.save(out/f'review_{seed}.png');return dict(seed=seed,stage=stage,frames=len(images),positive=int(sum(present)),negative=int(len(images)-sum(present)),rejected=rejected,source='actual paired RGB renders; static NoAI animals',normal_survival_score=False)
    finally:env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--stage',choices=['flat','clutter','slope','natural','hard'],required=True);ap.add_argument('--seeds',required=True);ap.add_argument('--poses',type=int,default=40);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for seed in map(int,a.seeds.split(',')):
        f=out/f'episode_{seed}.json';row=json.loads(f.read_text()) if f.exists() else collect(seed,a.stage,out,a.poses);f.write_text(json.dumps(row,indent=2));rows.append(row);(out/'report.json').write_text(json.dumps(rows,indent=2));print('PAIR_DONE',row,flush=True)
if __name__=='__main__':main()
