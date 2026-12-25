"""Natural-map paired sensor data; no policy learning or survival scoring.
Acquire one tree, identify a block using full ray coordinates, then inspect the
same block at near/middle/far ranges and small yaw/pitch offsets. Unreachable
positions are recorded as missing coverage, never fabricated by teleportation.
"""
import argparse,copy,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
sys.path.insert(0,'/home/nxz/mc_upstream');sys.path.insert(0,str(ROOT/'experiments/wood_feedback_20261210/code'))
from wood_sensor_schema import audited_factory,spatial_targets
from final_bc_wood.expert import Expert
from final_bc_wood.features import EpisodeMemory,snapshot
from final_bc_wood.macros import expand
from final_bc_wood.tasks import get_task,TaskTracker

def ray_block(ray,state):
    if not ray or ray.get('hitType')!='block' or not all(k in ray for k in ('x','y','z')):return None
    pitch,yaw=map(math.radians,(state['pitch'],state['yaw']))
    direction=(-math.sin(yaw)*math.cos(pitch),-math.sin(pitch),math.cos(yaw)*math.cos(pitch))
    return tuple(math.floor(float(ray[k])+.02*d) for k,d in zip(('x','y','z'),direction))

def angle_to(state,target):
    dx,dz=target[0]-state['x'],target[2]-state['z'];dy=state['y']+1.62-target[1]
    return math.degrees(math.atan2(-dx,dz)),math.degrees(math.atan2(dy,max(math.hypot(dx,dz),1e-6)))

def face_distance(state, center):
    """Estimate the length of the centered ray to the front face of a unit block."""
    delta = (center[0] - state['x'], center[1] - state['y'] - 1.62, center[2] - state['z'])
    norm = math.sqrt(sum(value * value for value in delta))
    max_axis = max(map(abs, delta))
    return max(0., norm * (1. - .5 / max_axis)) if max_axis else 0.


APPROACH_RANGES = (4.23, 4.44, 4.67, 4.90, 5.22)
APPROACH_TICKS = 4
PROBE_SETTLE_TICKS = 10


def main(out,seeds,budget=1800,kind='minerl',anchors=None,edge_ranges=None,approach_splits=None):
    out.mkdir(parents=True,exist_ok=False)
    ranges = APPROACH_RANGES if approach_splits else edge_ranges or [2.5, 3.8, 5.5]
    face_ranges = bool(edge_ranges or approach_splits)
    offsets = ([(0, 0), (-8, 0), (-4, 0), (4, 0), (8, 0), (0, -4), (0, 4)]
               if edge_ranges else [(dy, dp) for dp in (-6, 0, 6) for dy in (-12, -6, 0, 6, 12)])
    (out/'manifest.json').write_text(json.dumps(dict(seeds=seeds,budget_ticks=budget,navigation_budget=800,
        requested_ranges=ranges,range_mode='ray_to_block_face' if face_ranges else 'horizontal_to_block_center',
        camera_offsets=[(0, 0), (-4, 0), (4, 0)] if approach_splits else offsets,
        approach_splits=approach_splits, approach_ticks=APPROACH_TICKS if approach_splits else None,
        approach_settle_ticks=PROBE_SETTLE_TICKS if approach_splits else None,
        reach_rule='engine' if approach_splits else 'four_blocks',
        action_repeat=1,resolution=[64,64],training=False,kind=kind,
        anchors=anchors,
        notes='Natural terrain sensor diagnostic. Anchors, if set, specify the initial player placement from prior observed poses. Keep each map/target in one split.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    placements={seed:entry['placement'] for seed,entry in anchors.items()} if anchors else None
    factory=audited_factory(kind,action_repeat=1,placements=placements);results=[]
    for seed in seeds:
        folder=out/str(seed);folder.mkdir();env=factory(seed);rows=[];frames=[];selected=[];block=None;target=None
        trials=[]
        tick=0;started=time.time();reason='complete';coverage=[];mem=EpisodeMemory()
        stream=(folder/'records.jsonl').open('w',buffering=1)
        try:
            obs=env.reset();mem.observe(snapshot(obs));state=snapshot(obs,mem)
            task=copy.deepcopy(get_task('wood'));teacher=Expert(seed=seed);teacher.reset(task);tracker=TaskTracker(task);tracker.start(state,mem)
            def raw_step(phase,override=None,meta=None,observe=True):
                nonlocal tick,obs,state
                if tick>=budget:raise StopIteration('tick_budget')
                action=env.action_space.no_op();action.update(override or {})
                obs,_,done,info=env.step(action);tick+=1;mem.ticks=tick
                if observe:mem.observe(snapshot(obs,mem))
                state=snapshot(obs,mem);capture=copy.deepcopy(getattr(env,'audit_capture',{}));frame=obs['pov'].copy()
                sha=hashlib.sha256(frame.tobytes()).hexdigest()
                assert capture.get('rgb_sha256')==sha,'Full raw ray and RGB do not belong to same processed observation'
                ray=capture['full_ray'];hit=ray_block(ray,state)
                row=dict(row=len(rows),tick=tick,phase=phase,action={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in action.items()},
                    frame_sha256=sha,state={k:float(state[k]) for k in ('x','y','z','yaw','pitch','life','air')},
                    full_ray=ray,raw_sensor_pose=capture['raw_pose'],spatial_targets=spatial_targets(
                        ray,True,reach_rule='engine' if approach_splits else 'four_blocks'),
                    target_block=block,hit_block=hit,same_target=bool(block is not None and hit==block),metadata=meta or {})
                frames.append(frame);rows.append(row);stream.write(json.dumps(row)+'\n')
                if done:raise StopIteration('environment_done')
                if tick%200==0:
                    np.savez_compressed(folder/'frames_partial.tmp.npz',pov=np.stack(frames))
                    (folder/'frames_partial.tmp.npz').replace(folder/'frames_partial.npz')
                    print('WOOD_PAIR_PROGRESS',seed,tick,phase,flush=True)
            # Use the known expert only to locate an inspectable log. Avoid
            # destroying it once acquired; no learned agent receives privileged inputs.
            def acquire_target():
                nonlocal block,target
                capture=getattr(env,'audit_capture',{});ray=capture.get('full_ray')
                if ray and ray.get('hitType')=='block' and ray.get('type') in ('log','log2') and 1.2<float(ray['distance'])<=5:
                    block=ray_block(ray,state);target=tuple(v+.5 for v in block)
                return target is not None

            if anchors and seed in anchors:
                for _ in range(12):raw_step('anchor_settle')
            for _ in range(180):
                if acquire_target():break
                if tick>=800:break
                from final_bc_wood.privileged import extract
                name=teacher.act(state,extract(obs),mem,tracker)
                steps=expand(name,state,8)
                for override in steps:
                    for _ in range(min(8,800-tick)):
                        raw_step('navigation',override,dict(expert_macro=name),observe=False)
                        if acquire_target():break
                    if target is not None or tick>=800:break
                mem.observe(snapshot(obs,mem));state=snapshot(obs,mem)
            if target is None:raise StopIteration('no_target_in_navigation_budget')
            origin_y=state['y']
            def aim(yaw,pitch,phase):
                for _ in range(24):
                    dyaw=(yaw-state['yaw']+180)%360-180;dpitch=pitch-state['pitch']
                    if abs(dyaw)<.03 and abs(dpitch)<.03:return
                    raw_step(phase,dict(camera=np.array([np.clip(dpitch,-15,15),np.clip(dyaw,-15,15)],np.float32)))
                raise StopIteration('aim_did_not_converge')
            def distance_for_movement():
                if face_ranges:
                    return face_distance(state, target)
                return math.hypot(target[0]-state['x'],target[2]-state['z'])

            for desired in ranges:
                stalled=0;previous=None;reached=False
                for _ in range(100):
                    distance=distance_for_movement()
                    if abs(distance-desired)<(.055 if face_ranges else .3):reached=True;break
                    if state['air']<290 or state['life']<18 or abs(state['y']-origin_y)>1.5:raise StopIteration('unsafe_path')
                    if previous is not None and abs(distance-previous)<.008:stalled+=1
                    else:stalled=0
                    if stalled>=12:break
                    previous=distance;yaw,_=angle_to(state,target);aim(yaw,0,'range_aim')
                    command={'forward' if distance>desired else 'back':1}
                    if face_ranges and abs(distance-desired)<.45:command['sneak']=1
                    raw_step('range_move',command,dict(requested_range=desired))
                for _ in range(10):raw_step('range_settle',meta=dict(requested_range=desired))
                yaw,pitch=angle_to(state,target);aim(yaw,pitch,'center_aim')
                for _ in range(12):raw_step('center_settle',meta=dict(requested_range=desired))
                center_hit=rows[-1]['same_target']
                measured=rows[-1]['full_ray']['distance'] if center_hit else None
                range_ok=(not face_ranges or (measured is not None and abs(measured-desired)<=.18
                                               and (approach_splits is not None or (measured<=4)==(desired<=4))))
                coverage.append(dict(requested_range=desired,reached_geometry=reached,center_hits_same_block=center_hit,
                    measured_range_accepted=range_ok,
                    actual_horizontal_range=math.hypot(target[0]-state['x'],target[2]-state['z']),full_ray=rows[-1]['full_ray']))
                if not center_hit or not range_ok:continue
                anchor=(state['x'],state['y'],state['z'])
                if approach_splits is not None:
                    meta=dict(requested_range=desired,yaw_offset=0,pitch_offset=0)
                    turn_rows=[]
                    for offset in (-4,4):
                        aim(yaw+offset,pitch,'approach_turn_aim')
                        for _ in range(8):
                            raw_step('approach_turn_settle',meta=dict(meta,yaw_offset=offset))
                        turn_rows.append(rows[-1]['row'])
                    aim(yaw,pitch,'approach_center_aim')
                    for _ in range(8):raw_step('approach_before',meta=meta)
                    before=rows[-1]['row']
                    assert math.dist(anchor,(state['x'],state['y'],state['z'])) < .03
                    for _ in range(APPROACH_TICKS+PROBE_SETTLE_TICKS):raw_step('approach_wait',meta=meta)
                    stationary=rows[-1]['row']
                    for _ in range(APPROACH_TICKS):raw_step('approach_move',dict(forward=1,sneak=1),meta)
                    for _ in range(PROBE_SETTLE_TICKS):raw_step('approach_after',meta=meta)
                    after=rows[-1]['row']
                    trials.append(dict(requested_range=desired,before=before,stationary=stationary,
                                       after=after,turn_rows=turn_rows))
                    selected.extend([*turn_rows,before,stationary,after])
                    print('WOOD_APPROACH',seed,desired,[(i,rows[i]['same_target'],rows[i]['spatial_targets']['log_reachable'])
                                                       for i in (before,after)],flush=True)
                    continue
                for dy, dp in offsets:
                    aim(yaw+dy,float(np.clip(pitch+dp,-85,85)),'scan_aim')
                    for _ in range(8):raw_step('scan_settle',meta=dict(requested_range=desired,yaw_offset=dy,pitch_offset=dp))
                    if math.dist(anchor,(state['x'],state['y'],state['z']))>=.03:
                        raise StopIteration('scan_position_moved')
                    rows[-1]['selected']=True;selected.append(len(rows)-1)
                # Align to this same target before approaching/retreating again.
                aim(*angle_to(state,target),'scan_return')
        except StopIteration as exc:reason=str(exc)
        except BaseException as exc:
            reason='error:'+repr(exc);(folder/'failure.json').write_text(json.dumps(dict(error=repr(exc))));raise
        finally:
            stream.close();env.close()
            if frames:np.savez_compressed(folder/'frames.npz',pov=np.stack(frames),selected=np.array(selected,dtype=int))
            result=dict(seed=seed,ticks=tick,target_block=block,selected_samples=len(selected),reason=reason,coverage=coverage,elapsed=time.time()-started)
            if approach_splits is not None:result.update(split=approach_splits[seed],trials=trials)
            (folder/'result.json').write_text(json.dumps(result,indent=2));results.append(result)
            (out/'results.json').write_text(json.dumps(results,indent=2))
            print('WOOD_PAIR_EPISODE',json.dumps(result),flush=True)
        if selected:
            canvas=Image.new('RGB',(5*192,((len(selected)+4)//5)*224),'white');draw=ImageDraw.Draw(canvas)
            for j,i in enumerate(selected):
                x,y=j%5*192,j//5*224;im=Image.fromarray(frames[i]).resize((192,192),Image.Resampling.NEAREST)
                ImageDraw.Draw(im).rectangle((93,93,99,99),outline='red');canvas.paste(im,(x,y));r=rows[i];ray=r['full_ray'] or {}
                draw.text((x+2,y+193),'range%s yaw%s pitch%s'%(r['metadata']['requested_range'],r['metadata']['yaw_offset'],r['metadata']['pitch_offset']),fill='black')
                draw.text((x+2,y+206),'%s %.2f same=%s'%(ray.get('type'),ray.get('distance',-1),r['same_target']),fill='black')
            canvas.save(folder/'pairs.jpg')
    (out/'complete.json').write_text(json.dumps(dict(episodes=len(results),status='complete',training=False)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[33560,33561])
    parser.add_argument('--ticks',type=int,default=1800)
    parser.add_argument('--anchor-poses',type=Path)
    parser.add_argument('--edge-ranges',nargs='+',type=float)
    args=parser.parse_args()
    anchors=None
    if args.anchor_poses:
        anchors={}
        selection=json.loads(args.anchor_poses.read_text())
        for anchor in selection:
            source=ROOT/anchor['source'];row=int(anchor['row']);seed=int(anchor['seed'])
            record=json.loads(source.read_text().splitlines()[row]);assert record['row']==row
            assert record['provenance']['ray']['type']=='log'
            anchors[seed]=dict(anchor,placement={k:record['state_before'][k] for k in ('x','y','z','yaw','pitch')})
        assert set(anchors)==set(args.seeds)
    if args.edge_ranges and (not all(0 < distance < 10 for distance in args.edge_ranges)
                            or not min(args.edge_ranges) < 4 < max(args.edge_ranges)):
        parser.error('--edge-ranges needs positive distances on both sides of 4')
    main(args.out,args.seeds,args.ticks,anchors=anchors,edge_ranges=args.edge_ranges)
