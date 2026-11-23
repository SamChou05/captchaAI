"""Independently check all contiguous wave schedules and report explicit flight reward thresholds."""

from itertools import product
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
report = json.loads((here / 'results.json').read_text())
lock = json.loads((here / 'lock.json').read_text())
assert report['designHash'] == lock['designHash']
source = here / '.local' / report['designHash']
rows = [json.loads((source / f'{trip}.json').read_text()) for trip in lock['design']['tripIds']]
assert len(rows) == len(set(row['trip'] for row in rows)) == 48
for row in rows:
    fragments = row['fragments']
    branches = {(b['j'], b['i']): b for b in row['branches']}
    assert len(branches) == fragments * (fragments + 1) // 2
    for key in ('strict', 'equalEffect'):
        possible_counts = []
        for cut in product((False, True), repeat=fragments-1):
            starts = [0, *(i+1 for i, take in enumerate(cut) if take), fragments]
            def feasible(j, i):
                branch = branches[j, i]
                planned = len(branches[i, i]['steps'])
                return (branch['restore'] == 'ok' and (key != 'strict' or branch['entryEqual'])
                        and len(branch['steps']) == planned and all(s['effect']['equal'] for s in branch['steps']))
            if all(all(feasible(j, i) for i in range(j, stop)) for j, stop in zip(starts, starts[1:])):
                possible_counts.append(len(starts)-1)
        assert (min(possible_counts) if possible_counts else None) == (row[key]['waves'] if row[key] else None)


def stats(values):
    observed = [v for v in values if v is not None]
    return {'trips': len(values), 'grades': len(observed), 'rewardAboveZero': sum(v > 0 for v in observed),
            'perfectRewardOne': sum(v == 1 for v in observed), 'meanObservedOfficialReward': mean(observed)}


def checkpoint(schedule, i):
    return {'exact': i, 'oneBehind': max(0,i-1), 'twoBehind': max(0,i-2), 'initial': 0}[schedule]


out = {'designHash': report['designHash'], 'serialIntentReplay': stats([r['control']['reward'] for r in rows]), 'schedules': {}}
for schedule in lock['design']['schedules']:
    local = []
    for row in rows:
        terminal = [s['reward'] for b in row['branches'] if b['j'] == checkpoint(schedule,b['i'])
                    for s in b['steps'] if s['name'] == 'submit' and s['status'] == 'ok']
        assert len(terminal) <= 1
        local.append(terminal[0] if terminal else None)
    merged = stats([r['comparisons'][schedule]['merge']['reward'] for r in rows])
    assert merged['perfectRewardOne'] == report['schedules'][schedule]['merge']['positive']
    out['schedules'][schedule] = {'standaloneTerminalFragment': stats(local), 'assembledNativeSubmission': merged}
print(json.dumps(out, indent=2))
