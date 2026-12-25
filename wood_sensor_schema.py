"""Lossless ray audit capture and separate material/reach supervision.
No privileged observation is added to the student's inputs.
"""
import copy,hashlib,math
import numpy as np

def spatial_targets(full_ray,available,*,reach_rule='four_blocks'):
    """-1 means unknown/not applicable; never invent negative material labels."""
    if reach_rule not in ('engine', 'four_blocks'):
        raise ValueError(f'Unknown reach rule: {reach_rule}')
    unknown=dict(center_log=-1,log_reachable=-1,joint_choppable=-1)
    if not available:return unknown
    if not full_ray:return dict(center_log=-1,log_reachable=-1,joint_choppable=0)
    if full_ray.get('hitType') not in ('block','entity','item'):return unknown
    is_log=full_ray.get('hitType')=='block' and full_ray.get('type') in ('log','log2')
    if not is_log:return dict(center_log=0,log_reachable=-1,joint_choppable=0)
    if reach_rule == 'engine':
        in_range = full_ray.get('inRange')
        reachable = int(in_range) if isinstance(in_range, bool) else -1
        return dict(center_log=1,log_reachable=reachable,joint_choppable=reachable)
    distance=full_ray.get('distance')
    if distance is None or not math.isfinite(float(distance)):return dict(center_log=1,log_reachable=-1,joint_choppable=-1)
    reachable=int(float(distance)<=4 and full_ray.get('inRange',True))
    return dict(center_log=1,log_reachable=reachable,joint_choppable=reachable)

def audited_ray_class(base,capture):
    class FullAuditRay(base):
        def from_hero(self,info):
            value=super().from_hero(info)
            # MineRL 0.4.4 POV handler flips the OpenGL bottom-up image.
            pixels=np.frombuffer(info.get('pov',b''),dtype=np.uint8)
            frame=(pixels.reshape(64,64,3)[::-1] if pixels.size==64*64*3 else None)
            capture.clear();capture.update(available=True,full_ray=copy.deepcopy(info.get('LineOfSight')),
                raw_pose={k:copy.deepcopy(info[k]) for k in ('XPos','YPos','ZPos','Yaw','Pitch','WorldTime') if k in info},
                rgb_sha256=hashlib.sha256(frame.tobytes()).hexdigest() if frame is not None else None)
            return value
    return FullAuditRay

def targets_from_record(record):
    provenance=record['provenance']
    if provenance.get('full_ray_available',False):
        return spatial_targets(provenance.get('full_ray'),True)
    ray=provenance.get('ray')
    if ray:
        # A legacy nonzero hit is known to be in the engine's range. Only
        # zero/None has lost the distinction between no hit and distant hit.
        converted=dict(hitType=ray['hit'],type=ray['type'],distance=ray['distance'],inRange=True)
        return spatial_targets(converted,True)
    # Both alternatives lost by the legacy filter (no hit / out-of-range hit)
    # are negative for the original joint "choppable now" target. Only the
    # appearance and conditional reach targets are unknown.
    return dict(center_log=-1,log_reachable=-1,joint_choppable=0)

def audited_factory(kind,action_repeat=8,placements=None):
    from final_bc_wood.task_env import make_base_factory
    if kind!='minerl':return make_base_factory(kind,privileged=True,action_repeat=action_repeat)
    from final_bc_wood.privileged import _build_handlers,set_world_seed
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    def factory(seed):
        capture={};grid,entities,ray=_build_handlers();full=audited_ray_class(ray,capture)
        class AuditedSpec(SurviveDayEnvSpec):
            def create_observables(self):return super().create_observables()+[grid(),entities(),full()]
            def create_agent_start(self):
                if placements is None or seed not in placements:
                    return super().create_agent_start()
                from minerl.herobraine.hero.handlers import AgentStartPlacement
                return [AgentStartPlacement(**placements[seed])]
        spec=AuditedSpec(world_seed=seed,resolution=(64,64))
        env=SurviveDayWrapper(spec.make(),action_repeat=action_repeat,strip_reward=False,max_episode_steps=24000)
        env.audit_capture=capture
        env.set_seed=lambda new_seed:set_world_seed(env,new_seed)
        return env
    return factory
