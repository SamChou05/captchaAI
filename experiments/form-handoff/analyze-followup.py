"""Export paired, applicant-level evidence for the rental target-pruning study."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_inference import paired_comparison


SEEDS = (7, 17, 27)
ARMS = ('whole', 'relay', 'pruned-whole', 'pruned-relay')
METRICS = ('modelSubmitted', 'fullSuccess', 'fieldProposals', 'changedEdits', 'rejected')


def template_labels():
    script = "console.log(JSON.stringify(require('./followup-cases.cjs').getFollowupCases().map(x=>[x.id,x.template])))"
    lines = subprocess.check_output(['node', '-e', script], cwd=Path(__file__).resolve().parent, text=True)
    return dict(json.loads(lines))


def get_cases(directory, policy, scored, templates):
    cases = {}
    for row in scored:
        case_id = row['caseId']
        if case_id in cases or row['fields'] != 19 or len(row['fieldScores']) != 19:
            raise ValueError(f'Unexpected case or field count: {policy}, {case_id}')
        if sum(s['exact'] for s in row['fieldScores'].values()) != row['exactFields']:
            raise ValueError('Field scores differ from graded total')
        trajectory = json.loads((directory / ('eval-' + policy) / f'{case_id}.json').read_text())
        segments = trajectory['segments']
        if len(segments) != 1 or trajectory['caseId'] != case_id:
            raise ValueError('Each evaluation requires one uninterrupted episode')
        steps = [s for s in segments[0]['decisions'] if s['action']['field'] != '$submit']
        unchanged = [s for s in steps if s['before'] == s['after']]
        if len(steps) != row['fieldProposals'] or len(steps) - len(unchanged) != row['changedEdits']:
            raise ValueError('Action counts differ from trajectory')
        pet_controls = [s['name'] for s in trajectory['schema'] if s['label'].strip().lower() == 'if yes, please describe your pets']
        if len(pet_controls) != 1:
            raise ValueError('Expected one pet description control')
        native = bool(row['modelSubmitted'] and row['nativeSubmitted'])
        if row['fullSuccess'] != (native and row['exactFields'] == 19):
            raise ValueError('Primary grade differs from explicit native all-field outcome')
        cases[case_id] = dict(caseId=case_id, template=templates[case_id], nativeValidSubmit=native,
                              exactFields=row['exactFields'], fieldFraction=row['exactFields'] / 19,
                              unchangedPet=sum(s['action']['field'] == pet_controls[0] for s in unchanged),
                              consecutiveIdentical=sum(a['action'] == b['action'] for a, b in zip(steps, steps[1:])),
                              correctByField={s: int(v['exact']) for s, v in row['fieldScores'].items()},
                              **{key: row[key] for key in METRICS})
    if set(cases) != set(range(1001, 1025)):
        raise ValueError('Missing or unexpected evaluation applicant')
    return cases


def pool(rows):
    totals = {k: sum(r[k] for r in rows) for k in (*METRICS, 'nativeValidSubmit', 'unchangedPet', 'consecutiveIdentical', 'exactFields')}
    return {'episodes': len(rows), **totals, 'meanExactFieldsFraction': mean(r['fieldFraction'] for r in rows)}


def paired_fields(policies, pairs, templates):
    strata = defaultdict(list)
    for i in range(1001, 1025):
        delta = mean(policies[right][i]['fieldFraction'] - policies[left][i]['fieldFraction'] for left, right in pairs)
        strata[templates[i]].append(delta)
    rng = random.Random(19031)
    resamples = sorted(sum(sum(rng.choices(x, k=len(x))) for x in strata.values()) / 24 for _ in range(10000))
    return {'difference': sum(map(sum, strata.values())) / 24,
            'pairedWithinTemplatePercentile95': [resamples[249], resamples[9749]],
            'differenceByTemplate': {name: mean(values) for name, values in strata.items()}}


def analyze(directory, destination):
    source = json.loads((directory / 'summary.json').read_text())
    templates = template_labels()
    policies = {policy: get_cases(directory, policy, rows, templates) for policy, rows in source['perCaseEvaluation'].items()}
    names = {arm: [f'{arm}-{s}' for s in SEEDS] for arm in ARMS}
    if set(policies) != {'base', *(name for group in names.values() for name in group)}:
        raise ValueError('Unexpected policy coverage')
    per_policy = {name: pool(list(cases.values())) for name, cases in policies.items()}
    across_seeds = {arm: pool([r for name in group for r in policies[name].values()]) for arm, group in names.items()}
    contrasts = {arm + 'PrunedMinusRaw': list(zip(names[arm], names['pruned-' + arm])) for arm in ('whole', 'relay')}
    contrasts['prunedRelayMinusWhole'] = list(zip(names['pruned-whole'], names['pruned-relay']))
    contrasts['prunedWholeMinusBase'] = [('base', name) for name in names['pruned-whole']]
    contrasts['rawRelayMinusWhole'] = list(zip(names['whole'], names['relay']))
    lower = {}
    for seed, (left, right) in zip(SEEDS, contrasts['prunedRelayMinusWhole']):
        outcomes = [[policies[p][i]['fullSuccess'] for i in range(1001, 1025)] for p in (left, right)]
        result = paired_comparison(*outcomes, fits=len(SEEDS))
        result['applicants'] = result.pop('trips')
        lower[str(seed)] = result
    report = {'designHash': source['designHash'], 'perPolicy': per_policy, 'acrossSeeds': across_seeds,
              'selection': source['selection'], 'fits': source['fits'], 'fullSuccessPrunedRelayMinusWhole': lower,
              'exactFieldContrasts': {k: paired_fields(policies, pairs, templates) for k, pairs in contrasts.items()}}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (destination / 'design.json').write_text(json.dumps(source['design'], indent=2) + '\n')
    lines = [json.dumps({'policy': policy, **rows[i]}, separators=(',', ':')) for policy, rows in policies.items() for i in sorted(rows)]
    (destination / 'scores.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines) + '\n').encode(), mtime=0))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.destination)['acrossSeeds'], indent=2))
