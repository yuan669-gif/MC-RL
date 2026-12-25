"""Controlled sensor diagnostic; never trains, changes official env, or scores survival.
Known columns + static camera holds identify center offset, range filtering and lag.
Full raw LineOfSight is retained alongside legacy priv_ray and unmodified RGB.
"""
import copy,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
sys.path.insert(0,'/home/nxz/mc_upstream')
sys.path.insert(0,str(ROOT/'experiments/wood_feedback_20261210/code'))
from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
from survive_day.wrappers import SurviveDayWrapper
from minerl.herobraine.hero import handlers
from final_bc_wood.privileged import _build_handlers,extract
from final_bc_wood.features import snapshot,pov_array

CAPTURE={};RayBase=_build_handlers()[2]
class AuditRay(RayBase):
    def from_hero(self,info):
        CAPTURE['raw']=copy.deepcopy({k:v for k,v in info.items() if k not in ('pov','priv_grid','priv_entities')})
        return super().from_hero(info)

COLUMNS={-3:'quartz_block',-2:'redstone_block',-1:'gold_block',0:'log',1:'lapis_block',2:'emerald_block',3:'obsidian'}
class AlignmentSpec(SurviveDayEnvSpec):
    def create_observables(self):return super().create_observables()+[AuditRay()]
    def create_agent_start(self):return [handlers.AgentStartPlacement(x=.5,y=64,z=.5,yaw=0,pitch=0)]
    def create_server_world_generators(self):return [handlers.FlatWorldGenerator(force_reset=True,generatorString='3;7,2*3,2;1;')]
    def create_server_decorators(self):
        xml='<DrawCuboid x1="-8" y1="63" z1="-8" x2="8" y2="63" z2="10" type="stone"/>'
        for x,kind in COLUMNS.items():xml+='<DrawCuboid x1="%d" y1="64" z1="4" x2="%d" y2="69" z2="4" type="%s"/>'%(x,x,kind)
        return [handlers.DrawingDecorator(xml)]
    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=6000),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]

def run():
    out=ROOT/'diagnostics/crosshair_alignment_20261210/controlled';out.mkdir(exist_ok=False)
    require_java8();spec=AlignmentSpec(world_seed=33550,resolution=(64,64));env=SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True,max_episode_steps=1000)
    frames=[];rows=[];tick=0;selected=[];started=time.time()
    def record(obs,phase,action):
        frame=obs['pov'].copy();state=snapshot(obs);raw=copy.deepcopy(CAPTURE['raw']);ray=raw.get('LineOfSight')
        converted=pov_array(obs)
        assert np.array_equal(converted,frame),'pov_array changed same-size pixel coordinates'
        rows.append(dict(tick=tick,phase=phase,action={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in action.items()},
            state={k:float(state[k]) for k in ('x','y','z','yaw','pitch','life','log')},raw=raw,
            full_ray=ray,legacy_ray_array=np.asarray(obs['priv_ray']).tolist(),
            frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),center_rgb=frame[30:34,30:34].mean((0,1)).tolist()))
        frames.append(frame)
    def step(phase,camera=None,**override):
        nonlocal obs,tick
        action=env.action_space.no_op()
        if camera is not None:action['camera']=np.array(camera,dtype=np.float32)
        action.update(override);obs,_,done,_=env.step(action);tick+=1;record(obs,phase,action)
        if done:raise RuntimeError('Diagnostic ended unexpectedly at %s'%phase)
    def hold(phase,n=12):
        for _ in range(n):step(phase)
        selected.append(len(rows)-1)
        print('ALIGNMENT_HOLD',phase,json.dumps(dict(state=rows[-1]['state'],ray=rows[-1]['full_ray'])),flush=True)
    def aim(phase,yaw,pitch=0):
        state=snapshot(obs);delta=(yaw-state['yaw']+180)%360-180
        step(phase+'_turn',camera=(pitch-state['pitch'],delta));hold(phase)
    try:
        obs=env.reset();record(obs,'reset',{});hold('initial',24)
        for col in (-2,-1,0,1,2,0):
            aim('column_%d'%col,-math.degrees(math.atan2(col,3.5)))
        # Changes in one tick vs spread over eight ticks. Static holds provide endpoints.
        for j in range(6):
            step('yaw5_step_%d'%j,camera=(0,5));hold('yaw5_hold_%d'%j,8)
        aim('return_zero',0)
        for j in range(8):step('yaw5_over8',camera=(0,5/8))
        hold('yaw5_over8_settle');aim('zero_after_slow',0)
        for pitch in (-15,15,30,45,0):aim('pitch_%d'%pitch,0,pitch)
        # Moving back changes range while retaining the visible wall.
        for _ in range(16):step('retreat',back=1)
        hold('out_of_range',24)
        np.savez_compressed(out/'frames.npz',frames=np.stack(frames))
        (out/'records.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
        (out/'manifest.json').write_text(json.dumps(dict(columns=COLUMNS,scene='drawn diagnostic world, not task evaluation',action_repeat=1,
            resolution=[64,64],ticks=tick,training=False,elapsed=time.time()-started,selected=selected),indent=2))
        canvas=Image.new('RGB',(5*256,((len(selected)+4)//5)*300),'white');draw=ImageDraw.Draw(canvas)
        for j,i in enumerate(selected):
            x,y=j%5*256,j//5*300;im=Image.fromarray(frames[i]).resize((256,256),Image.Resampling.NEAREST)
            d=ImageDraw.Draw(im);d.line((120,126,134,126),fill='red',width=1);d.line((126,120,126,134),fill='red',width=1)
            canvas.paste(im,(x,y));r=rows[i];ray=r['full_ray'] or {}
            draw.text((x+2,y+257),'t%d %s'%(r['tick'],r['phase']),fill='black')
            draw.text((x+2,y+270),'yaw %.2f pitch %.2f'%(r['state']['yaw'],r['state']['pitch']),fill='black')
            draw.text((x+2,y+283),'%s %.2f range=%s'%(ray.get('type'),ray.get('distance',-1),ray.get('inRange')),fill='black')
        canvas.save(out/'holds.jpg')
        (out/'complete.json').write_text(json.dumps(dict(status='complete',ticks=tick)))
        print('ALIGNMENT_CONTROL_COMPLETE',tick,flush=True)
    except BaseException as exc:
        if frames:np.savez_compressed(out/'frames_partial.npz',frames=np.stack(frames))
        (out/'records_partial.json').write_text(json.dumps(rows))
        (out/'failure.json').write_text(json.dumps(dict(error=repr(exc))));raise
    finally:env.close()

if __name__=='__main__':run()
