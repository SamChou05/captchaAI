import unittest
from passengers import comparison, evaluate_trace, official_goal, terminal_view, totals


GOAL = {'Passengers': 2, 'Seat type': 'First'}
S0 = {'passengers': 1, 'first': False}
S1 = {'passengers': 2, 'first': False}


def trace(action, end, state, after, reward=None, timeout=False, executed=True):
    steps = [{'action': action, 'observation': state, 'after': after}] if executed else []
    return {'seed': 1, 'goal': GOAL, 'end': end, 'rawReward': reward, 'episodeTimedOut': timeout,
            'decisions': [{'action': action, 'session': 0, 'history': [], 'observation': state}],
            'segments': [{'index': 0, 'tripId': '1', 'goal': GOAL, 'entry': state, 'exit': after, 'steps': steps}] if steps else []}


def metrics(t):
    score = {k: t[k] for k in ('end', 'rawReward', 'episodeTimedOut')}
    score.update(trip=1, exact=t['end'] == 'submitted' and t['rawReward'] == 1 and not t['episodeTimedOut'], decisions=1)
    return evaluate_trace(t, score, official_goal(GOAL))


class TerminalTests(unittest.TestCase):
    def test_submission_uses_preaction_screen_but_never_rounds_partial_reward(self):
        screen = {'passengers': 2, 'first': True}
        r = metrics(trace('submit', 'submitted', screen, None, .9999999))
        self.assertEqual(r['view'], 'preSubmit')
        self.assertTrue(r['bothCorrect'])
        self.assertFalse(r['perfect'])
        self.assertEqual(totals([r])['bothVisibleCorrectButImperfectSubmission'], 1)

    def test_nonsubmitted_uses_post_action_state_and_separates_timeout(self):
        r = metrics(trace('morePassengers', 'action-budget', S0, S1))
        self.assertTrue(r['passengerCorrect'])
        self.assertFalse(r['cabinCorrect'])
        self.assertEqual(r['view'], 'afterLastExecutedAction')
        t = trace('morePassengers', 'ui-action-timeout', S0, None, -1, True, False)
        r = metrics(t)
        self.assertEqual((r['view'], r['passengerDirection']), ('beforeUncertainUIAction', 'under'))
        self.assertEqual(totals([r])['nativeTimeout'], 1)
        self.assertEqual(totals([r])['submitted']['episodes'], 0)

    def test_missing_values_retain_the_episode_and_exact_remains_native(self):
        r = metrics(trace('submit', 'submitted', {}, None, 1))
        self.assertTrue(r['perfect'])
        self.assertEqual((r['passengerDirection'], r['observedCabin']), ('missing', 'missing'))
        self.assertEqual(totals([r])['nativePerfectButVisibleConflict'], 1)
        broken = {'end': 'ui-action-timeout', 'decisions': [{'observation': S0}, {'observation': S0}]}
        with self.assertRaises(ValueError):
            terminal_view(broken, [{'action':'morePassengers', 'after':S1}])

    def test_trip_resampling_keeps_fits_paired(self):
        def record(yes):
            return dict.fromkeys(('passengerCorrect','cabinCorrect','bothCorrect'), yes)
        pairs = {'whole': {1:record(True), 2:record(False)}, 'relay': {1:record(False), 2:record(True)}}
        report = comparison({'one':pairs, 'two':pairs}, [1,2])['bothCorrect']
        self.assertEqual((report['distinctTrips'],report['matchedFitTrips'],report['wholeOnly'],report['relayOnly']), (2,4,2,2))
        self.assertEqual(report['conditionalPairedTripPercentile95'], [-1,1])


if __name__ == '__main__':
    unittest.main()
