"""Export the rental positive control without narratives, reference values or entered text."""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rental_analysis', HERE.parent / 'analyze-followup.py')
rental = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rental)


def teacher_report(source, lock):
    teacher = json.loads((source / 'teacher.json').read_text())
    ids = lock['design']['train']
    assert [r['caseId'] for r in teacher['perCase']] == ids
    assert [r['caseId'] for r in teacher['allocation']] == ids
    assert sum(a['slots'] for a in teacher['allocation']) == lock['design']['matchedLabels']
    cases = []
    for row, allocation in zip(teacher['perCase'], teacher['allocation']):
        i = row['caseId']
        assert row['decisions'] == allocation['unique']
        assert row['modelSubmitted']
        wrong = [key for key, val in row['fieldScores'].items() if not val['exact']]
        assert row['fields'] - row['exactFields'] == len(wrong)
        assert row['fullSuccess'] == (not wrong and row['nativeSubmitted'])
        coverage = teacher['coverage']['cases'][str(i)]
        assert sum(coverage.values()) == row['fields'] == 19
        cases.append({**allocation, 'nativeSubmitted': row['nativeSubmitted'], 'fullSuccess': row['fullSuccess'],
                      'rejected': row['rejected'], 'effectiveEdits': row['changedEdits'], 'exactFields': row['exactFields'],
                      'wrongFields': wrong, 'unrepresentable': row['unrepresentable'], 'literalCoverage': coverage})
    fields = teacher['coverage']['byField']
    return {
        'designHash': lock['designHash'], 'labelsSha256': teacher['labelHash'],
        'applicants': len(cases), 'nativeSubmits': sum(r['nativeSubmitted'] for r in cases),
        'fullSuccess': sum(r['fullSuccess'] for r in cases), 'exactFields': sum(r['exactFields'] for r in cases),
        'fields': 19 * len(cases), 'uniqueActions': sum(r['unique'] for r in cases),
        'slotsPerEpoch': sum(r['slots'] for r in cases),
        'literalCoverage': {k: sum(f[k] for f in fields.values()) for k in ('present', 'absent', 'empty')},
        'allTargetsLiteralApplicants': sum(r['literalCoverage']['absent'] == 0 for r in cases),
        'literalCoverageByField': fields, 'perApplicant': cases,
    }


def write_json(file, obj):
    file.write_text(json.dumps(obj, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((HERE / 'design.json').read_text())
    source = HERE.parent / '.local' / 'expert-control' / lock['designHash']
    assert json.loads((source / 'design.json').read_text()) == lock['design']
    teacher = teacher_report(source, lock)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'teacher.json', teacher)
    if args.teacher_only:
        return
    run = json.loads((source / 'summary.json').read_text())
    assert run['designHash'] == lock['designHash']
    assert run['teacher']['labelHash'] == teacher['labelsSha256']
    names = ['expert-' + str(s) for s in lock['design']['seeds']]
    templates = {r['caseId']: r['template'] for r in lock['design']['cohort']}
    assert list(run['perCase']) == ['base', *names]
    policies = {k: rental.get_cases(source, k, v, templates) for k, v in run['perCase'].items()}
    outcomes = {k: [d['fullSuccess'] for d in v.values()] for k, v in policies.items()}
    comparisons = {}
    for name in names:
        scores = rental.paired_comparison(outcomes['base'], outcomes[name], len(names))
        comparisons[name] = {
            'applicants': scores['trips'], 'baseExact': scores['wholeExact'], 'expertExact': scores['relayExact'],
            'expertOnly': scores['relayOnly'], 'baseOnly': scores['wholeOnly'],
            'difference': scores['difference'], 'simultaneousLower95': scores['simultaneousLower95'],
        }
    result = {
        'designHash': lock['designHash'], 'student': run['student'], 'fits': run['fits'],
        'perPolicy': {k: rental.pool(list(v.values())) for k, v in policies.items()},
        'fullSuccessExpertMinusBase': comparisons,
        'pairedExactFieldsExpertMinusBase': rental.paired_fields(policies, [('base', n) for n in names], templates),
    }
    write_json(args.out / 'summary.json', result)
    lines = [json.dumps({'policy': k, **v[i]}, separators=(',', ':')) for k, v in policies.items() for i in sorted(v)]
    (args.out / 'scores.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines) + '\n').encode(), mtime=0))


if __name__ == '__main__':
    main()
