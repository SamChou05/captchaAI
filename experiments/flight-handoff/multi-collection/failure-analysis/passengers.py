"""Measure passenger and cabin terminal states on the fixed flight replication panel."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify import audit_steps, compact, official_goal

PROTOCOL = '65ef4f468ee4ea38dcf43c540cebf52baca7603138c726ecdbfe93b09ff80b87'
MAIN_LOCK = '768345cf710bddbd928675d8fad028476549bfd4599e21a5672af4197ef8eb01'
CORPORA, SEEDS, ARMS = ('a', 'b', 'c'), (7, 17, 27), ('whole', 'relay')
ACTIONS = ('morePassengers', 'fewerPassengers')
METRICS = ('passengerCorrect', 'cabinCorrect', 'bothCorrect')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def requested(goal):
    count, cabin = goal['Passengers'], goal['Seat type']
    check(type(count) is int and count >= 1 and cabin in ('First', 'Coach'), 'Invalid requested passengers/cabin')
    return count, cabin


def terminal_view(trace, steps):
    """Take the chronologically last known screen, before submit when that action closes the form."""
    decisions = trace['decisions']
    if trace['end'] == 'submitted':
        check(bool(steps) and steps[-1]['action'] == 'submit' and len(steps) == len(decisions), 'Missing matched executed submit')
        check(steps[-1]['observation'] == decisions[-1]['observation'], 'Submit screens differ')
        return steps[-1]['observation'], 'preSubmit'
    if len(decisions) > len(steps):
        check(len(decisions) == len(steps) + 1, 'Ambiguous unexecuted proposal')
        if steps:
            check(steps[-1]['after'] == decisions[-1]['observation'], 'Last-known screens differ')
        kind = 'beforeUncertainUIAction' if trace['end'] == 'ui-action-timeout' else 'lastUnexecutedProposal'
        return decisions[-1]['observation'], kind
    if steps:
        check(steps[-1]['action'] != 'submit', 'Unexpected submitted action')
        return steps[-1]['after'], 'afterLastExecutedAction'
    return None, 'missing'


def evaluate_trace(trace, score, case_hash):
    check(official_goal(trace['goal']) == case_hash and trace['seed'] == score['trip'], 'Mismatched evaluation goal')
    steps = audit_steps(trace, 12)
    check(all(trace[k] == score[k] for k in ('end', 'episodeTimedOut', 'rawReward')), 'Native score disagrees with trace')
    check(len(trace['decisions']) == score['decisions'], 'Proposal counts differ')
    submitted = trace['end'] == 'submitted'
    perfect = submitted and not trace['episodeTimedOut'] and trace['rawReward'] == 1
    check(perfect == score['exact'], 'Native exact mismatch')
    view, view_type = terminal_view(trace, steps)
    view = view or {}
    desired, cabin = requested(trace['goal'])
    n = view.get('passengers')
    direction = 'missing' if type(n) is not int else 'under' if n < desired else 'over' if n > desired else 'match'
    first = view.get('first')
    observed_cabin = 'missing' if type(first) is not bool else 'First' if first else 'Coach'
    pc, cc = direction == 'match', cabin == observed_cabin
    return {'submitted': submitted, 'perfect': perfect, 'nativeTimeout': trace['episodeTimedOut'],
            'end': trace['end'], 'rawReward': trace['rawReward'], 'view': view_type, 'passengerDirection': direction,
            'requestedPassengers': desired, 'observedPassengers': n if type(n) is int else None,
            'requestedCabin': cabin, 'observedCabin': observed_cabin, 'passengerCorrect': pc,
            'cabinCorrect': cc, 'bothCorrect': pc and cc}


def values_summary(rows):
    pass_matrix = Counter((r['requestedPassengers'], r['observedPassengers']) for r in rows)
    cabin_matrix = Counter((r['requestedCabin'], r['observedCabin']) for r in rows)
    return {'episodes': len(rows), **{key: sum(r[key] for r in rows) for key in METRICS},
            'passengerDirection': {direction: sum(r['passengerDirection'] == direction for r in rows)
                                   for direction in ('under', 'match', 'over', 'missing')},
            'passengerRequestedObserved': [{'requested': a, 'observed': b, 'count': n}
                                           for (a, b), n in sorted(pass_matrix.items(), key=lambda x: (x[0][0], x[0][1] or -1))],
            'cabinRequestedObserved': {a: {b: cabin_matrix[a, b] for b in ('Coach', 'First', 'missing')}
                                       for a in ('Coach', 'First')}}


def totals(rows):
    submitted = [r for r in rows if r['submitted']]
    return {'all': values_summary(rows), 'submitted': values_summary(submitted),
            'notSubmitted': values_summary([r for r in rows if not r['submitted']]),
            'nativePerfect': sum(r['perfect'] for r in rows), 'nativeTimeout': sum(r['nativeTimeout'] for r in rows),
            'submittedPartialOrFailed': sum(not r['perfect'] for r in submitted),
            'bothVisibleCorrectButImperfectSubmission': sum(r['bothCorrect'] and not r['perfect'] for r in submitted),
            'nativePerfectButVisibleConflict': sum(r['perfect'] and not r['bothCorrect'] for r in submitted),
            'stops': dict(sorted(Counter(r['end'] for r in rows).items())),
            'visibleStateSource': dict(sorted(Counter(r['view'] for r in rows).items())),
            'rawRewardsOnSubmit': dict(sorted(Counter(str(r['rawReward']) for r in submitted).items()))}


def paired_cells(pairs):
    counts = Counter((a, b) for a, b in pairs)
    return {'wholeOnly': counts[True, False], 'relayOnly': counts[False, True],
            'bothCorrect': counts[True, True], 'neitherCorrect': counts[False, False]}


def quantile(values, q):
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    return values[lo] + (values[math.ceil(pos)] - values[lo]) * (pos - lo)


def comparison(per_fit, panel):
    contrasts = {}
    for metric in METRICS:
        case_deltas = []
        paired = []
        for i in panel:
            matches = [(data['whole'][i][metric], data['relay'][i][metric]) for data in per_fit.values()]
            paired.extend(matches)
            case_deltas.append(sum(b - a for a, b in matches))
        n = len(case_deltas)
        denom = n * len(per_fit)
        rng = random.Random(19031)
        sampled = sorted(sum(rng.choices(case_deltas, k=n)) / denom for _ in range(10_000))
        contrasts[metric] = {'wholeCorrect': sum(a for a, b in paired), 'relayCorrect': sum(b for a, b in paired),
                             'matchedFitTrips': denom, 'distinctTrips': n, **paired_cells(paired),
                             'relayMinusWhole': sum(case_deltas) / denom,
                             'conditionalPairedTripPercentile95': [quantile(sampled, .025), quantile(sampled, .975)]}
    return contrasts


def training_stats(root, design):
    receipts = read(root / 'collection.json')
    out = {}
    for corpus in CORPORA:
        out[corpus] = {}
        labels = read(root / f'training-{corpus}.json')
        frozen = {h: trip for trip, h in design['training'][corpus]}
        check(len(frozen) == 48, 'Unexpected training corpus')
        for arm in ARMS:
            source = receipts[corpus]
            seen, executed = Counter(), Counter()
            for h, trip in frozen.items():
                trace = read(root / 'collection' / corpus / arm / 'traces' / f'{trip}.json')
                check(trace['seed'] == trip and official_goal(trace['goal']) == h, 'Training goal identity')
                steps = audit_steps(trace, 12 if arm == 'whole' else 2)
                seen.update(d['action'] for d in trace['decisions'])
                executed.update(s['action'] for s in steps)
            check(dict(executed) == source[arm]['executedActionCounts'], 'Executed training action counts')
            check(sum(seen.values()) == source[arm]['decisions'], 'Attempted training decision counts')
            data = labels[arm]
            check(sha256(compact(data)).hexdigest() == source['trainingExamplesSha256'][arm], 'Retained training data hash')
            kept = Counter(d['action'] for d in data)
            check(dict(kept) == source['retainedActionCounts'][arm] and len(data) == source['matchedLabelsPerArm'], 'Retained label totals')
            actions = {}
            for a in ACTIONS:
                selected = [d for d in data if d['action'] == a]
                directions, trips = Counter(), set()
                recovery_trips = set()
                for d in selected:
                    goal = d['goal']
                    trip = frozen[official_goal(goal)]
                    desired, _ = requested(goal)
                    current = d['observation']['passengers']
                    check(type(current) is int, 'Missing training passenger state')
                    direction = 'below' if current < desired else 'above' if current > desired else 'equal'
                    directions[direction] += 1
                    trips.add(trip)
                    if (a == 'morePassengers' and direction == 'below') or (a == 'fewerPassengers' and direction == 'above'):
                        recovery_trips.add(trip)
                actions[a] = {'attempted': seen[a], 'executed': executed[a], 'retained': len(selected), 'distinctRetainedTrips': len(trips),
                              'distinctRetainedTripsWithActionTowardTarget': len(recovery_trips),
                              'preActionCountVsRequested': {k: directions[k] for k in ('below', 'equal', 'above')}}
            out[corpus][arm] = {'trainTrips': len(frozen), 'allAttemptedDecisions': sum(seen.values()),
                                'allExecutedActions': sum(executed.values()), 'allRetainedLabels': len(data),
                                'retainedLabelsSha256': source['trainingExamplesSha256'][arm], **actions}
    return out


def analyze(root):
    lock = HERE.parent / 'design.lock.json'
    check(fingerprint(HERE / 'design.md') == PROTOCOL and fingerprint(lock) == MAIN_LOCK, 'Frozen protocol or replication lock changed')
    design = read(lock)
    check(read(root / 'design.json') == design, 'Run design differs from lock')
    goals = dict(design['evaluation'][:375])
    check(design['panelSize'] == len(goals) == len(set(goals.values())) == 375, 'Panel membership')
    scores = read(root / 'scores.json')
    check(len(scores) == 16025, 'Primary evaluation is incomplete')
    per_fit = {}
    for corpus in CORPORA:
        for seed in SEEDS:
            group = {}
            for arm in ARMS:
                policy = f'{corpus}-{arm}-{seed}'
                rows = [r for r in scores if r['policy'] == policy]
                scoring = {r['trip']: r for r in rows}
                check(len(rows) == 375 and set(scoring) == set(goals), 'Policy missing or duplicate score')
                data = {}
                for file in sorted((root / 'evaluation' / policy).glob('*.json')):
                    packet = read(file)
                    pairs = packet['group']
                    check(1 <= len(pairs) <= 4 and file.stem == str(pairs[0][0]), 'Unexpected packet ID')
                    check([x[0] for x in pairs] == [t['seed'] for t in packet['traces']], 'Unexpected packet membership')
                    for (trip, h), t in zip(pairs, packet['traces']):
                        check(trip not in data and h == goals[trip], 'Duplicate trip or mismatched goal')
                        data[trip] = evaluate_trace(t, scoring[trip], h)
                check(set(data) == set(goals), 'Incomplete trace records')
                group[arm] = data
            per_fit[f'{corpus}-{seed}'] = group
    arm_stats = {k: totals([r for fit in per_fit.values() for r in fit[k].values()]) for k in ARMS}
    fit_stats = {fit: {'byArm': {a: totals(list(v.values())) for a, v in data.items()},
                       'paired': {m: paired_cells((data['whole'][i][m], data['relay'][i][m]) for i in goals) for m in METRICS}}
                 for fit, data in per_fit.items()}
    return {'protocolSha256': PROTOCOL, 'primaryLockSha256': MAIN_LOCK, 'rawScoresSha256': fingerprint(root / 'scores.json'),
            'panelTrips': len(goals), 'matchedFitPairs': len(per_fit), 'byArm': arm_stats, 'byMatchedFit': fit_stats,
            'matched': comparison(per_fit, list(goals)), 'training': training_stats(root, design)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.run), indent=2, allow_nan=False) + '\n')
