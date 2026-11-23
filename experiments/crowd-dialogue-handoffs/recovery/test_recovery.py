from unittest import TestCase
from unittest.mock import patch
import run
import numpy as np
from scipy import sparse


class Recovery(TestCase):
    def test_relabel_against_actual_previous_state_including_alternatives_and_clear(self):
        gold=np.array([[1,0,2,3]])
        allowed=np.array([[[1,4],[0,-1],[2,-1],[3,-1]]])
        old=np.array([[4,5,0,1]])
        actions=run.action_targets(gold,allowed,old)
        self.assertEqual(actions.tolist(),[[0,1,3,4]])
        self.assertEqual(run.apply_actions(old,actions).tolist(),[[4,0,2,3]])

    def test_rollin_predicts_edits_without_gold_and_resets_per_dialogue(self):
        starts=np.array([0,2]);length=np.array([2,3]);text=sparse.csr_matrix((5,1),dtype=np.float32)
        def rule(_models,x):
            prior=np.asarray(x[:,1:].argmax(axis=1)).ravel()
            return np.where(prior==0,2,0).reshape(-1,1) # SET value 1, then COPY.
        with patch.object(run.prior,'predict',side_effect=rule):
            p,old=run.roll_edits([None],text,starts,length,np.array([0]),2)
        self.assertEqual(p.ravel().tolist(),[1]*5)
        self.assertEqual(old.ravel().tolist(),[0,1,0,1,1])

    def test_repeated_id_has_single_stable_fold(self):
        self.assertEqual(run.fold_of('example'),run.fold_of('example'))
        self.assertEqual({run.fold_of(str(i)) for i in range(100)},{0,1,2})
