"""Aggregate paired full-narrative and brief-worker grades without applicant text."""

import argparse
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import FIELDS

ARMS = ('full', 'brief')
JOBS = tuple(tuple(range(i, min(i + 2, len(FIELDS)))) for i in range(0, len(FIELDS), 2))
PAIRS = JOBS[:-1]
TEMPLATES = ('applicant-email', 'intake-note', 'cover-letter', 'interview')
RESAMPLES = 10_000
SEED = 19031


def check_rows(case_rows):
    """Check all fields, including the visibility and native-submit denominators."""
    if not case_rows:
        raise ValueError('Missing applicant rows')
    seen = set()
    for row in case_rows:
        cohort, case_id, template = row['cohort'], row['caseId'], row['template']
        if type(case_id) is not int or (cohort, case_id) in seen:
            raise ValueError('Expected unique integer applicant IDs per cohort')
        seen.add((cohort, case_id))
        if cohort not in ('public', 'synthetic'):
            raise ValueError('Unknown cohort')
        if (cohort == 'public' and template is not None) or (cohort == 'synthetic' and template not in TEMPLATES):
            raise ValueError('Unexpected template label')
        if set(row['arms']) != set(ARMS):
            raise ValueError('Both matched worker arms are required')
        for data in row['arms'].values():
            if data['explicitSubmit'] is not True or type(data['nativeSubmit']) is not bool:
                raise ValueError('Every assembled form requires an explicit submission attempt')
            for key in ('exactByField', 'acceptedByField', 'supportByField'):
                if len(data[key]) != len(FIELDS) or any(type(v) is not bool for v in data[key]):
                    raise ValueError('Expected one boolean per native field')
            for key in ('sourceWords', 'visibleWords'):
                if len(data[key]) != len(JOBS) or any(type(v) is not int or v < 0 for v in data[key]):
                    raise ValueError('Expected a nonnegative word count for every job')
            if any(v < s for s, v in zip(data['sourceWords'], data['visibleWords'])):
                raise ValueError('Total visible words cannot be fewer than source words')


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    return {'n': n, 'total': sum(ordered), 'min': ordered[0], 'mean': sum(ordered) / n,
            'median': median(ordered), 'p90NearestRank': ordered[math.ceil(.9 * n) - 1], 'max': ordered[-1]}


def quantile(ordered, p):
    index = (len(ordered) - 1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def bootstrap(pair_count_deltas):
    """Resample applicants and keep all nine matched jobs from each sampled person."""
    n = len(pair_count_deltas)
    denom = len(PAIRS) * n
    rng = random.Random(SEED)
    draws = sorted(sum(rng.choices(pair_count_deltas, k=n)) / denom for _ in range(RESAMPLES))
    return {'difference': sum(pair_count_deltas) / denom,
            'pairedApplicantPercentile95': [quantile(draws, .025), quantile(draws, .975)]}


def matched(pairs):
    counts = {'bothCorrect': 0, 'briefOnly': 0, 'fullOnly': 0, 'neitherCorrect': 0}
    for full, brief in pairs:
        key = ('bothCorrect' if brief else 'fullOnly') if full else ('briefOnly' if brief else 'neitherCorrect')
        counts[key] += 1
    return counts


def lexical(cells):
    counts = {'supportedCorrect': 0, 'supportedWrong': 0, 'unsupportedCorrect': 0, 'unsupportedWrong': 0}
    for supported, correct in cells:
        key = ('supported' if supported else 'unsupported') + ('Correct' if correct else 'Wrong')
        counts[key] += 1
    return counts


def all_at(data, key, indexes):
    return all(data[key][i] for i in indexes)


def arm_summary(rows):
    field_reports = {}
    for i, label in enumerate(FIELDS):
        field_reports[label] = {
            'fields': len(rows), 'exact': sum(r['exactByField'][i] for r in rows),
            'accepted': sum(r['acceptedByField'][i] for r in rows),
            'lexicalSupportVsCorrect': lexical((r['supportByField'][i], r['exactByField'][i]) for r in rows)}
    jobs = []
    for j, indexes in enumerate(JOBS):
        jobs.append({'labels': [FIELDS[i] for i in indexes], 'jobs': len(rows),
                     'allExact': sum(all_at(r, 'exactByField', indexes) for r in rows),
                     'allAccepted': sum(all_at(r, 'acceptedByField', indexes) for r in rows),
                     'lexicalSupportVsCorrect': lexical((all_at(r, 'supportByField', indexes),
                                                         all_at(r, 'exactByField', indexes)) for r in rows),
                     'sourceWords': distribution([r['sourceWords'][j] for r in rows]),
                     'visibleWords': distribution([r['visibleWords'][j] for r in rows])})
    exact = sum(f['exact'] for f in field_reports.values())
    return {'applicants': len(rows), 'fields': len(rows) * len(FIELDS), 'exactFields': exact,
            'acceptedFieldProposals': sum(f['accepted'] for f in field_reports.values()),
            'explicitSubmits': len(rows), 'nativeAcceptedExplicitSubmits': sum(r['nativeSubmit'] for r in rows),
            'allFieldsExact': sum(all(r['exactByField']) for r in rows),
            'complete': sum(r['nativeSubmit'] and all(r['exactByField']) for r in rows),
            'exactSingletonComments': jobs[-1]['allExact'],
            'sourceWordsPerJob': distribution([v for r in rows for v in r['sourceWords']]),
            'visibleWordsPerJob': distribution([v for r in rows for v in r['visibleWords']]),
            'lexicalSupportVsCorrectAllFields': lexical((s, c) for r in rows for s, c in zip(r['supportByField'], r['exactByField'])),
            'lexicalSupportVsCorrectTwoFieldJobs': lexical((all_at(r, 'supportByField', p), all_at(r, 'exactByField', p))
                                                            for r in rows for p in PAIRS),
            'byField': field_reports, 'byJob': jobs}


def matched_units(rows, indexes):
    return matched(tuple(all_at(r['arms'][a], 'exactByField', indexes) for a in ARMS) for r in rows)


def primary(rows):
    flags = [tuple([all_at(r['arms'][a], 'exactByField', p) for p in PAIRS] for a in ARMS) for r in rows]
    paired = matched((x, y) for full, brief in flags for x, y in zip(full, brief))
    full = paired['bothCorrect'] + paired['fullOnly']
    brief = paired['bothCorrect'] + paired['briefOnly']
    total = len(rows) * len(PAIRS)
    return {'applicants': len(rows), 'totalPairJobs': total, 'fullCorrect': full, 'briefCorrect': brief,
            'fullFraction': full / total, 'briefFraction': brief / total, 'pairedJobOutcomes': paired,
            'briefMinusFull': bootstrap([sum(y) - sum(x) for x, y in flags])}


def cohort_summary(rows):
    arms = {arm: arm_summary([r['arms'][arm] for r in rows]) for arm in ARMS}
    return {'primary': primary(rows), 'arms': arms,
            'paired': {
                'allFields': matched((r['arms']['full']['exactByField'][i], r['arms']['brief']['exactByField'][i])
                                     for r in rows for i in range(len(FIELDS))),
                'byField': {label: matched_units(rows, (i,)) for i, label in enumerate(FIELDS)},
                'byJob': [{'labels': [FIELDS[i] for i in indexes], **matched_units(rows, indexes)} for indexes in JOBS],
                'nativeAcceptedExplicitSubmits': matched(tuple(r['arms'][a]['nativeSubmit'] for a in ARMS) for r in rows),
                'complete': matched(tuple(r['arms'][a]['nativeSubmit'] and all(r['arms'][a]['exactByField']) for a in ARMS)
                                    for r in rows)}}


def analyze(case_rows):
    check_rows(case_rows)
    cohorts = {c: sorted((r for r in case_rows if r['cohort'] == c), key=lambda r: r['caseId'])
               for c in ('public', 'synthetic')}
    if any(not rows for rows in cohorts.values()):
        raise ValueError('Expected both evaluation cohorts')
    by_template = {}
    for label in TEMPLATES:
        rows = [r for r in cohorts['synthetic'] if r['template'] == label]
        if rows:
            by_template[label] = primary(rows)
    return {'method': {'primary': 'both native field values exact in the nine two-field jobs',
                       'contrast': 'brief minus full', 'bootstrapUnit': 'paired applicant, unstratified within cohort',
                       'bootstrapReplicates': RESAMPLES, 'bootstrapSeed': SEED,
                       'interval': 'two-sided percentile 95%, linearly interpolated empirical quantiles',
                       'templateResults': 'descriptive within-template applicant bootstrap'},
            'cohorts': {c: cohort_summary(rows) for c, rows in cohorts.items()}, 'syntheticByTemplate': by_template}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = json.loads(args.input.read_text())
    report = analyze(rows)
    if [report['cohorts'][c]['primary']['applicants'] for c in ('public', 'synthetic')] != [23, 24]:
        raise ValueError('Publication requires 23 public and 24 synthetic applicants')
    if any(report['syntheticByTemplate'].get(t, {}).get('applicants') != 6 for t in TEMPLATES):
        raise ValueError('Publication requires six applicants for every frozen template')
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
