from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import volume


class VolumeTests(TestCase):
    def test_nested_draws_preserve_canonical_order_and_share_full_fit(self):
        train = [{"key": f"{i:064x}"} for i in range(630)]
        sets = volume.cohorts(train)
        self.assertEqual(len(sets), 7)
        self.assertEqual(len(set(map(tuple,sets.values()))), 7)
        for draw in volume.DRAWS:
            small, medium = [sets[volume.group(n,draw)] for n in (158,315)]
            self.assertEqual((len(small),len(medium)),(158,315))
            self.assertLess(set(small),set(medium))
            self.assertEqual(small,sorted(small))
            self.assertEqual(medium,sorted(medium))
        self.assertEqual(sets["all-630"],[r["key"] for r in train])

    def test_paired_interval_weights_tasks_while_resampling_sites(self):
        rows = [{"site":site,"steps":2,"correct":{"a":hits,"b":0}}
                for site,hits in (("siteA",2),("siteA",2),("siteA",2),("siteB",0))]
        report = volume.paired(rows,"a","b")
        self.assertEqual((report["difference"],report["tasks"],report["websites"]),(.75,4,2))
        self.assertEqual(report["pairedWebsitePercentile95"],[0,1])

    def test_deployments_score_true_targets_and_empty_steps_stay_in_denominator(self):
        full = np.array([[.1],[.9]]); frag = np.array([[.9],[.1]])
        mats = {"full":full,"fragment":frag}
        # One eligible target, one no-positive step, one candidate-free step.
        steps = [(mats,np.array([0,1]),{}),(mats,np.array([0,0]),{}),
                 ({"full":None,"fragment":None},np.array([]),{})]
        class Predictor:
            def predict_proba(self,x):
                return np.column_stack([1-x[:,0],x[:,0]])
        with patch.object(volume.official.original,"load_task",return_value={}), \
             patch.object(volume.official,"matrix_steps",return_value=steps):
            rows = volume.score(None,[{"key":"one","site":"A"}],{"fit":Predictor()},{"one"})
        r = rows[0]
        self.assertEqual((r["coveredSteps"],r["steps"],r["candidateRows"]),(1,3,4))
        self.assertEqual(r["correct"],{"fit/full":1,"fit/fragment":0})


if __name__ == "__main__":
    main()
