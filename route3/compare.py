"""Read completed local diagnostic runs only. Never launch/modify a game or model."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'upstream'))
from survive_day.constants import EVAL_SEEDS
from survive_day.scoring import median, summarize

ARCHIVE = ROOT / 'project/AI_homework/524030910030/524030910030'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def historical():
    result = {}
    sha = hashlib.sha256((ARCHIVE / 'weights/best.pt').read_bytes()).hexdigest()
    for key in ('noop', 'daytime', 'random_macro', 'policy'):
        data = read(ARCHIVE / 'results' / (key + '.json'))
        report = summarize(data['episodes'])
        assert tuple(report['seeds']) == EVAL_SEEDS
        entry = {k: report[k] for k in ('median_survival_steps', 'completed_day_count')}
        entry['failed_seeds'] = [e['seed'] for e in report['episodes'] if not e['completed_day']]
        if key == 'policy':
            entry['recorded_sha'] = data['checkpoint_sha256']
            entry['matches_archived_best'] = entry['recorded_sha'] == sha
        result[key] = entry
    return result


def diagnostic(folder, seed, mode, version):
    path = folder / str(seed)
    if not (path / 'result.json').exists():
        return None
    run = read(path / 'result.json')
    assert run['seed'] == seed and run['dapg'] == (mode == 'dapg')
    assert run.get('diagnostic_version', 1) == version
    n = run['night']
    if version == 2:
        assert n['mode'] == mode
        hashes = read(HERE / 'evidence.json')
        expected = {'rules': None, 'bc': hashes['bc_sha'], 'dapg': hashes['checkpoint_sha']}
        assert n['weight_sha'] == expected[mode]
    calls = different = 0
    decisions = []
    with (path / 'trace.jsonl').open(encoding='utf8') as f:
        for line in f:
            event = json.loads(line)
            if event['phase'] != 'night':
                continue
            meta = event['detail']
            if 'dapg' in meta or 'bc' in meta:
                assert mode != 'rules' and meta[mode] in meta['allowed']
                calls += 1
                different += int(meta[mode] != meta['rule'])
                decisions.append(dict(tick=event['tick'], chosen=meta[mode], rule=meta['rule']))
    assert calls == sum(n.get('policy_actions', n['dapg_actions']).values())
    latency = n['confirmed'] - n['start'] if n['confirmed'] is not None else None
    mark = run['marks']['survive_day'].get('shelter')
    return dict(ticks=run['ticks'], completed=bool(run['reached_day']),
                night_start=n['start'], confirmed=n['confirmed'], stay400=n['stay400'],
                entry=run.get('night_entry'), sealed_after=latency, shelter=mark,
                nightfall_shelter=run['marks']['nightfall'].get('shelter'),
                placements=n.get('placements'), rule_actions=n['rule_actions'],
                decisions=calls, differed_from_rule=different, choices=decisions)


def paired(on, off, baseline):
    seeds = [s for s in EVAL_SEEDS if s in on and s in off]
    rows = []
    for seed in seeds:
        a, b = on[seed], off[seed]
        both = a['sealed_after'] is not None and b['sealed_after'] is not None
        rows.append(dict(seed=seed, ticks_delta=a['ticks'] - b['ticks'],
                         completed_delta=int(a['completed']) - int(b['completed']),
                         shelter_delta=int(a['shelter'] is not None) - int(b['shelter'] is not None),
                         seal_latency_delta=a['sealed_after'] - b['sealed_after'] if both else None,
                         handoff_same_tick=a['night_start'] is not None and a['night_start'] == b['night_start'],
                         handoff_same_state=a['entry'] is not None and a['entry'] == b['entry']))
    result = dict(pairs=rows, n=len(rows), all_ten=len(rows) == len(EVAL_SEEDS))
    if seeds:
        for key, data in (('dapg', on), (baseline, off)):
            result[key] = dict(median_ticks=median([data[s]['ticks'] for s in seeds]),
                               completed=sum(data[s]['completed'] for s in seeds),
                               confirmed=sum(data[s]['confirmed'] is not None for s in seeds),
                               stayed=sum(data[s]['stay400'] is not None for s in seeds),
                               shelter=sum(data[s]['shelter'] is not None for s in seeds))
    return result


def main():
    # Older runs may have dropped delayed block receipts. Never pool them with v2.
    groups = dict(dapg={}, rules={}, bc={})
    old = {}
    for mode, version, target in [('dapg', 1, old)] + [(k, 2, v) for k, v in groups.items()]:
        folder = 'day_{}{:02d}'.format(mode, version)
        for seed in EVAL_SEEDS:
            row = diagnostic(HERE / folder, seed, mode, version)
            if row is not None:
                target[seed] = row
    result = dict(historical_only=historical(), v1_unpaired=old, v2=groups,
                  dapg_vs_rules=paired(groups['dapg'], groups['rules'], 'rules'),
                  dapg_vs_bc=paired(groups['dapg'], groups['bc'], 'bc'))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    (HERE / 'comparison.json').write_text(payload + '\n', encoding='utf8')
    print(payload)


if __name__ == '__main__':
    main()
