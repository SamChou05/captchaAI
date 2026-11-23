"""Export a completed synthetic study, its training labels and paired outcomes."""

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_inference import paired_comparison


def read(path):
    return json.loads(path.read_text())


def json_lines(rows):
    return ''.join(json.dumps(row, separators=(',', ':'), sort_keys=True) + '\n'
                   for row in rows).encode()


def export(source, destination):
    report = read(source / 'summary.json')
    spec = report['spec']
    design = spec['design']
    fit_seeds = design['fitSeeds']
    tests = list(range(design['testStart'], design['testStart'] + design['testCount']))
    train = list(range(design['trainStart'], design['trainStart'] + design['trainCount']))
    policies = ['base'] + [f'{arm}-{seed}' for seed in fit_seeds for arm in ('solo', 'stitched')]
    goals, outcomes, scores = {}, {}, []
    for policy in policies:
        outcomes[policy] = []
        for seed in tests:
            row = read(source / f'evaluate-{policy}' / f'{seed}.json')
            if row['seed'] != seed or goals.setdefault(seed, row['goal']) != row['goal']:
                raise ValueError('Mismatched evaluation request')
            outcomes[policy].append(row['rawReward'] == 1)
            scores.append({'policy': policy, 'trip': seed, 'goal': row['goal'],
                           'end': row['end'], 'rawReward': row['rawReward'],
                           'lastDecisionScreen': row['decisions'][-1]['observation'] if row['decisions'] else None,
                           'actions': [x['action'] for x in row['decisions']]})
        if sum(outcomes[policy]) != report['evaluation'][policy]['exact']:
            raise ValueError(f'Exact successes disagree with summary for {policy}')

    dataset = read(source / 'training-labels.json')
    labels, demonstrations, sequences = [], [], {}
    for arm in ('solo', 'stitched'):
        if len(dataset[arm]) != report['training']['matchedLabelsPerArm']:
            raise ValueError('Mismatched training budget')
        labels.extend({'arm': arm, **example} for example in dataset[arm])
        for seed in train:
            row = read(source / f'collect-{arm}' / f'{seed}.json')
            audit = read(source / f'replay-{arm}' / f'{seed}.json')
            sequences[arm, seed] = [decision['action'] for decision in row['decisions']]
            demonstrations.append({'arm': arm, 'trip': seed, 'goal': row['goal'],
                                   'end': row['end'], 'rawReward': row['rawReward'],
                                   'replay': audit, 'segments': row['segments']})

    paired = {str(seed): paired_comparison(outcomes[f'solo-{seed}'], outcomes[f'stitched-{seed}'],
                                           len(fit_seeds)) for seed in fit_seeds}
    destination.mkdir(exist_ok=True, parents=True)
    for name, rows in (('demonstrations', demonstrations), ('training-labels', labels)):
        (destination / f'{name}.jsonl.gz').write_bytes(gzip.compress(json_lines(rows), mtime=0))
    (destination / 'evaluation.jsonl').write_bytes(json_lines(scores))
    report['pairedInference'] = paired
    gains = {}
    for policy in policies[1:]:
        comparison = paired_comparison(outcomes['base'], outcomes[policy], 2 * len(fit_seeds))
        gains[policy] = {'difference': comparison['difference'],
                         'trainedOnly': comparison['relayOnly'], 'baseOnly': comparison['wholeOnly'],
                         'simultaneousLower95': comparison['simultaneousLower95']}
    report['pairedGainsOverBase'] = gains
    report['collectionActionSequences'] = {
        'matchedTrips': len(train),
        'identicalAcrossArms': sum(sequences['solo', seed] == sequences['stitched', seed] for seed in train),
        'differAcrossArms': sum(sequences['solo', seed] != sequences['stitched', seed] for seed in train)
    }
    (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return paired


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Completed model-study run directory')
    parser.add_argument('destination', type=Path, help='Destination for shareable synthetic records')
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination), indent=2))
