"""Replay audit evidence and export separate trainable targets; no weight updates."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from collect_wood_audited import digest,category,ROOT
from wood_sensor_schema import targets_from_record

def main(out):
    reports=[];index=[]
    for folder in sorted(out.iterdir()):
        if not folder.is_dir() or not (folder/'student.npz').exists():continue
        rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
        with np.load(folder/'student.npz') as d:
            assert set(d.files)=={'pov','vec','mask','labels','executed','ticks'}
            assert d['vec'].shape==(len(rows),61)
            for i,r in enumerate(rows):
                assert digest(d['pov'][i])==r['frame_sha256']
                assert d['labels'][i]==r['label_index']
                assert abs(float(d['vec'][i,11])*24000-r['tick_before'])<.05
                assert abs(float(d['vec'][i,8])*90-r['state_before']['pitch'])<.01
                assert int(d['executed'][i])>=0
                if i:assert r['frame_sha256']==rows[i-1]['post_frame_sha256']
        chop=[r for r in rows if r['label']=='chop']
        confirmed=[r for r in chop if category(r)=='chop_ray_log']
        repeat_changes=[];executed=[]
        for i,r in enumerate(rows):
            ray=r['provenance']['ray']
            # Auxiliary crosshair target, from pre-action ray only. It is NOT
            # an oracle action: clear/search labels and original policy labels coexist.
            target=1 if ray and ray['hit']=='block' and ray['type']=='log' and ray['distance']<=4 else 0
            obstacle=bool(ray and ray['hit']=='block' and ray['type'] in ('leaves','dirt','sand') and ray['distance']<=2)
            reason=category(r)
            index.append(dict(seed=int(folder.name),row=i,tick=r['tick_before'],category=reason,
                separated_spatial_targets=targets_from_record(r),
                crosshair_log_within_reach=target,close_clearable_obstacle=obstacle,
                original_label=r['label'],executed_macro=r['executed_macro'],
                policy_label_status=('geometrically_unconfirmed_direction' if reason=='turn_target_outside_rough_view' else
                                     'ambiguous_chop_do_not_treat_as_positive_log' if reason=='chop_unconfirmed_crosshair' else 'retained'),
                source_rgb_sha256=r['frame_sha256']))
            before,after=r['state_before'],r['state_after']
            yaw_delta=abs((after['yaw']-before['yaw']+180)%360-180)
            if (yaw_delta>1 or abs(after['pitch']-before['pitch'])>1) and r['frame_sha256']==r['post_frame_sha256']:
                repeat_changes.append(i)
            if r['executed_macro']=='chop':
                executed.append(dict(row=i,ray_log=bool(target),category=reason,
                    log_gain=after['log']-before['log'],dirt_gain=after['dirt']-before['dirt'],
                    prior_macro=rows[i-1]['executed_macro'] if i else None,
                    next_macro=rows[i+1]['executed_macro'] if i+1<len(rows) else None,
                    internal_rays=[s['ray'] for s in r['low_level_steps']],
                    ticks=r['tick_after']-r['tick_before']))
        reports.append(dict(seed=int(folder.name),decisions=len(rows),label_categories=dict(Counter(category(r) for r in rows)),
            confirmed_log_chop_labels=len(confirmed),confirmed_log_chop_executed=sum(r['executed_macro']=='chop' for r in confirmed),
            confirmed_log_chop_interrupted=sum(r['executed_macro']!='chop' for r in confirmed),
            changed_camera_but_identical_rgb_rows=repeat_changes,
            all_chop_executions=executed,
            actual_expert_return_branches=dict(Counter('%s:%d:%s'%(e['function'],e['line'],e['source']) for r in rows for e in r['expert_return_trace'] if e['function']=='chop_toward'))))
    (out/'target_index.json').write_text(json.dumps(index,indent=2))
    (out/'provenance_report.json').write_text(json.dumps(dict(episodes=reports,
        note='target_index contains privileged supervision metadata, never student input. No automatic policy-label deletion. Same-frame checks cannot prove engine sensor synchronization.'),indent=2))
    for r in reports:
        print('PROVENANCE_REPORT',r['seed'],'categories',r['label_categories'],'confirmed_chop',r['confirmed_log_chop_labels'],
              'interrupted',r['confirmed_log_chop_interrupted'],'stale_camera_rgb_rows',r['changed_camera_but_identical_rgb_rows'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'diagnostics/wood_audited_20261210');a=p.parse_args();main(a.out)
