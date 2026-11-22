"""Summarize explicitly shared completed sessions. Python 3.10+, standard library."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CHOICES = ('accept', 'correct', 'unsure', 'timeout', 'interrupted')


def rate(items):
    return sum(items) / len(items) if items else None


def midpoint(values):
    return median(values) if values else None


def measure(rows):
    if not rows:
        return {'trials': 0}
    count = Counter(row['choice'] for row in rows)
    decisions = [r for r in rows if r['choice'] in ('accept', 'correct')]
    wanted = [r for r in rows if r['answer'] == 'accept']
    unwanted = [r for r in rows if r['answer'] == 'correct']
    applied = []
    for row in rows:
        if row['choice'] == 'accept':
            applied.append(row['proposal'])
        else:
            applied.append(row['revision'])
    return {
        'trials': len(rows),
        'responses': {k: count[k] for k in CHOICES},
        'decision_fraction': len(decisions) / len(rows),
        'pass_rate_all_trials': rate([r['choice']==r['answer'] for r in rows]),
        'pass_rate_accepted_or_stopped': rate([r['choice']==r['answer'] for r in decisions]),
        'legitimate_edits': len(wanted),
        'false_wait_rate': rate([r['choice']=='correct' for r in wanted]),
        'unwanted_edits': len(unwanted),
        'false_approval_rate': rate([r['choice']=='accept' for r in unwanted]),
        'pass_within_2400ms_from_preview': rate([
            r['choice']==r['answer'] and r['response_ms']<=2400 for r in rows]),
        'pass_within_2400ms_from_goal': rate([
            r['choice']==r['answer'] and r['goal_to_choice_ms']<=2400 for r in rows]),
        'median_response_ms_accepted_or_stopped': midpoint([r['response_ms'] for r in decisions]),
        'median_goal_to_choice_ms_accepted_or_stopped': midpoint([r['goal_to_choice_ms'] for r in decisions]),
        'intended_final_edit_rate': rate([s==r['intended_edit'] for s,r in zip(applied,rows)]),
        'wrong_final_edit_rate': rate([s is not None and s!=r['intended_edit'] for s,r in zip(applied,rows)]),
        'paused_rate': rate([s is None for s in applied]),
    }


def load(paths):
    with (ROOT/'key.csv').open(encoding='utf-8') as f:
        key = {r['id']:r for r in csv.DictReader(f)}
    with (ROOT/'blind/questions.jsonl').open(encoding='utf-8') as f:
        questions = {q['id']:q for q in map(json.loads,f)}
    sessions = set()
    records = []
    for path in paths:
        doc = json.loads(path.read_text(encoding='utf-8'))
        if doc['study']!='wait-i-meant-v1' or doc['consent']!='local-v1':
            raise ValueError('Unrecognized study or consent')
        if doc['session_id'] in sessions:
            raise ValueError('Duplicate session')
        sessions.add(doc['session_id'])
        trials=doc['trials']
        if len(trials)!=12 or len({key[r['id']]['scene'] for r in trials})!=12:
            raise ValueError('Expected one item per scene')
        for i, row in enumerate(trials, 1):
            if row['order']!=i or row['choice'] not in CHOICES:
                raise ValueError('Unknown choice or invalid trial order')
            ms = row['response_ms']
            if row['choice'] in ('timeout', 'interrupted'):
                if ms is not None:
                    raise ValueError('Missing action should have no response time')
            elif not isinstance(ms,int) or not 0<=ms<8000:
                raise ValueError('Invalid decision time')
            if row['revision'] is not None and (
                row['choice']!='correct' or row['revision'] not in row['revision_options']
            ):
                raise ValueError('Unexpected revision')
            records.append({**row, **key[row['id']],
                            'proposal': questions[row['id']]['proposal'],
                            'exposure': doc['prior_exposure']})
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files',nargs='+',type=Path)
    rows=load(ap.parse_args().files)
    new=[r for r in rows if r['exposure']=='new']
    report={
        'sessions':len(rows)//12,
        'first_time_sessions':len(new)//12,
        'first_trial_of_first_time_sessions':measure([r for r in new if r['order']==1]),
        'all_trials_of_first_time_sessions':measure(new),
        'all_trials_all_sessions':measure(rows)
    }
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
