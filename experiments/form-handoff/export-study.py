"""Export applicant-level scores and a paired analysis of the rental-form study."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_inference import paired_comparison


CASE_METRICS = (
    'caseId', 'fields', 'exactFields', 'allFieldsExact', 'fuzzyF1', 'rawFuzzyF1',
    'modelSubmitted', 'nativeSubmitted', 'nativeValid', 'fullSuccess', 'decisions',
    'fieldProposals', 'rejected', 'changedEdits', 'nonemptyEdits', 'distinctEdited',
    'finalNonempty', 'handoffs', 'inferenceSeconds',
)


def field_fraction(row):
    return row['exactFields'] / row['fields']


def case_bootstrap(differences):
    # One number per matched applicant, averaged across the prespecified fits.
    # This interval conditions on those fits; a repeated fit is not a new case.
    rng = random.Random(19031)
    length = len(differences)
    resamples = sorted(mean(rng.choices(differences, k=length)) for _ in range(10000))
    return {'difference': mean(differences), 'pairedApplicantPercentile95': [resamples[249], resamples[9749]]}


def paired_fields(evaluation, comparisons):
    by_case = {}
    for left, right in comparisons:
        rows = {row['caseId']: row for row in evaluation[left]}
        if len(rows) != len(evaluation[left]) or set(rows) != {x['caseId'] for x in evaluation[right]}:
            raise ValueError('Unmatched applicants')
        for row in evaluation[right]:
            delta = field_fraction(row) - field_fraction(rows[row['caseId']])
            by_case.setdefault(row['caseId'], []).append(delta)
    return case_bootstrap([mean(values) for values in by_case.values()])


def collection_effort(source, arm, rows):
    replayed_at_handoffs = accepted = 0
    for case in rows:
        raw = json.loads((source / ('collect-' + arm) / f"{case['caseId']}.json").read_text())
        segments = sorted(raw['segments'], key=lambda segment: segment['index'])
        if len(segments) != case['handoffs'] + 1:
            raise ValueError('Unexpected number of saved sessions')
        prior = 0
        for index, segment in enumerate(segments):
            if index:
                replayed_at_handoffs += prior
            prior += sum(step['accepted'] and step['action']['field'] != '$submit'
                         for step in segment['decisions'])
        accepted += prior
    return {
        'sessions': sum(row['handoffs'] + 1 for row in rows),
        'extraNativeEditsReplayedAtHandoffs': replayed_at_handoffs,
        'nativeEditsReplayedDuringFinalAudit': accepted,
        'medianDistinctFieldsChanged': median(row['distinctEdited'] for row in rows),
        'casesWithAtLeast16DistinctFieldsChanged': sum(row['distinctEdited'] >= 16 for row in rows),
    }


def action_diagnostics(source, phase, cases):
    no_change = Counter()
    field_proposals = changed = consecutive_repeats = 0
    for case in cases:
        raw = json.loads((source / phase / f"{case['caseId']}.json").read_text())
        previous = None
        for segment in sorted(raw['segments'], key=lambda s: s['index']):
            for step in segment['decisions']:
                action = step['action']
                if action['field'] == '$submit':
                    continue
                field_proposals += 1
                consecutive_repeats += previous == action
                previous = action
                if step['before'] == step['after']:
                    no_change[action['field']] += 1
                else:
                    changed += 1
    return {'fieldProposals': field_proposals, 'changedForm': changed,
            'consecutiveIdenticalFieldAndValue': consecutive_repeats,
            'unchangedProposalsByControl': dict(no_change.most_common())}


def export(source, destination):
    raw = json.loads((source / 'summary.json').read_text())
    design = raw['design']['split']
    evaluation = raw['perCaseEvaluation']
    seeds = design['seeds']
    pairs = [(f'whole-{seed}', f'relay-{seed}') for seed in seeds]
    intervals = {}
    cases = []
    field_means = {}
    for phase, policies, expected_ids in [('collection', raw['perCaseTraining'], design['train']),
                                          ('evaluation', evaluation, design['test'])]:
        for name, rows in policies.items():
            if sorted(row['caseId'] for row in rows) != sorted(expected_ids):
                raise ValueError(f'{phase} {name}: unexpected case IDs')
            fields = {}
            for row in rows:
                if sum(value['exact'] for value in row['fieldScores'].values()) != row['exactFields']:
                    raise ValueError('Inconsistent field totals')
                # Grade outputs contain only metric values; never publish the
                # applicant text, gold values, free-text responses or prompts.
                for label, score in row['fieldScores'].items():
                    if set(score) != {'exact', 'similarity', 'rawSimilarity'}:
                        raise ValueError('Unexpected per-field data')
                    fields.setdefault(label, []).append(score['exact'])
                metrics = {key: row[key] for key in CASE_METRICS if key in row}
                if any(not isinstance(value, (int, float)) for value in metrics.values()):
                    raise ValueError('Expected numeric or boolean case metrics')
                cases.append({'phase': phase, 'policy': name, **metrics, 'fieldScores': row['fieldScores']})
            field_means[phase + '/' + name] = {field: mean(values) for field, values in fields.items()}
    for seed, (left, right) in zip(seeds, pairs):
        a = sorted(evaluation[left], key=lambda r: r['caseId'])
        b = sorted(evaluation[right], key=lambda r: r['caseId'])
        intervals[str(seed)] = paired_comparison([r['fullSuccess'] for r in a], [r['fullSuccess'] for r in b], len(seeds))

    report = {k: v for k, v in raw.items() if k not in {'perCaseTraining', 'perCaseEvaluation'}}
    report['fullCompletionPairedInference'] = intervals
    report['exactFieldFractionPairedInference'] = {
        'relayMinusWhole': paired_fields(evaluation, pairs),
        'wholeMinusBase': paired_fields(evaluation, [('base', a) for a, _ in pairs]),
        'relayMinusBase': paired_fields(evaluation, [('base', b) for _, b in pairs]),
    }
    report['perFieldExactRates'] = field_means
    report['collectionEffort'] = {arm: collection_effort(source, arm, rows)
                                  for arm, rows in raw['perCaseTraining'].items()}
    report['actionDiagnostics'] = {phase + '-' + name: action_diagnostics(source, phase + '-' + name, rows)
                                   for phase, policies in [('collect', raw['perCaseTraining']), ('eval', evaluation)]
                                   for name, rows in policies.items()}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    records = ''.join(json.dumps(case, separators=(',', ':')) + '\n' for case in cases).encode()
    (destination / 'scores.jsonl.gz').write_bytes(gzip.compress(records, mtime=0))
    return report['exactFieldFractionPairedInference']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination), indent=2))
