import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import analyze, check_rows


def sample(case, cohort, full=True, brief=True):
    def arm(value):
        return {'nativeSubmit': True, 'explicitSubmit': True, 'exactByField': [value] * 19,
                'acceptedByField': [True] * 19, 'sourceWords': [10] * 10, 'visibleWords': [14] * 10,
                'supportByField': [True] * 19}
    return {'caseId': case, 'cohort': cohort, 'template': 'intake-note' if cohort == 'synthetic' else None,
            'arms': {'full': arm(full), 'brief': arm(brief)}, 'rawPayload': 'PRIVATE-MARKER'}


class ReportTests(unittest.TestCase):
    def test_applicant_bootstrap_keeps_nine_jobs_together_and_cohorts_separate(self):
        cases = [sample(1, 'public', True, False), sample(2, 'public', False, True),
                 sample(3, 'synthetic', False, True)]
        scores = analyze(cases)
        primary = scores['cohorts']['public']['primary']
        self.assertEqual((primary['totalPairJobs'], primary['fullCorrect'], primary['briefCorrect']), (18, 9, 9))
        self.assertEqual(primary['pairedJobOutcomes'],
                         {'bothCorrect': 0, 'briefOnly': 9, 'fullOnly': 9, 'neitherCorrect': 0})
        self.assertEqual(primary['briefMinusFull'], {'difference': 0, 'pairedApplicantPercentile95': [-1, 1]})
        self.assertEqual(scores['cohorts']['synthetic']['primary']['briefMinusFull']['difference'], 1)
        self.assertEqual(scores['syntheticByTemplate']['intake-note']['totalPairJobs'], 9)
        self.assertEqual(analyze(list(reversed(cases))), scores)
        self.assertNotIn('PRIVATE-MARKER', json.dumps(scores))

    def test_fields_pairs_acceptance_lexical_proxy_and_native_grade_keep_their_denominators(self):
        rows = [sample(1, 'public'), sample(2, 'synthetic')]
        brief = rows[0]['arms']['brief']
        brief['nativeSubmit'] = False
        brief['exactByField'][1] = False
        brief['exactByField'][18] = False
        brief['acceptedByField'][0] = False
        brief['supportByField'][0] = False
        brief['sourceWords'][0] = 0
        brief['visibleWords'][0] = 4
        s = analyze(rows)['cohorts']['public']
        self.assertEqual((s['primary']['briefCorrect'], s['primary']['totalPairJobs']), (8, 9))
        a = s['arms']['brief']
        self.assertEqual((a['exactFields'], a['acceptedFieldProposals'], a['exactSingletonComments']), (17, 18, 0))
        self.assertEqual((a['explicitSubmits'], a['nativeAcceptedExplicitSubmits'], a['complete']), (1, 0, 0))
        self.assertEqual(a['lexicalSupportVsCorrectAllFields'],
                         {'supportedCorrect': 16, 'supportedWrong': 2, 'unsupportedCorrect': 1, 'unsupportedWrong': 0})
        self.assertEqual(a['lexicalSupportVsCorrectTwoFieldJobs']['unsupportedWrong'], 1)
        self.assertEqual(a['byJob'][0]['allAccepted'], 0)
        self.assertEqual(a['byField']['Full Name']['lexicalSupportVsCorrect']['unsupportedCorrect'], 1)
        self.assertEqual(a['sourceWordsPerJob']['total'], 90)
        self.assertEqual(a['visibleWordsPerJob']['p90NearestRank'], 14)
        self.assertEqual(s['paired']['byJob'][-1]['fullOnly'], 1)
        self.assertEqual(s['paired']['complete']['fullOnly'], 1)
        self.assertEqual(s['paired']['allFields']['fullOnly'], 2)

    def test_fail_closed_on_bad_units_or_labels(self):
        cases = [sample(1, 'public'), sample(2, 'synthetic')]
        for mutate in (lambda r: r.extend([r[0]]), lambda r: r[1].update(template='private narrative'),
                       lambda r: r[0]['arms']['full']['exactByField'].pop(),
                       lambda r: r[0]['arms']['full'].update(nativeSubmit=1),
                       lambda r: r[0]['arms']['full']['visibleWords'].__setitem__(0, 2)):
            rows = copy.deepcopy(cases)
            mutate(rows)
            with self.assertRaises(ValueError):
                check_rows(rows)


if __name__ == '__main__':
    unittest.main()
