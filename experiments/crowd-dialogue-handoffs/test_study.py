import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

import study


class TrackerTests(unittest.TestCase):
    def test_current_wizard_reply_and_metadata_never_enter_actor_view(self):
        frames=[{'service':'hotel','state':{'slot_values':{'hotel-area':['North','NORTH']}}}]
        d={'dialogue_id':'not-visible','services':['not-visible'],'turns':[
            {'speaker':'USER','utterance':'first user','frames':frames},
            {'speaker':'SYSTEM','utterance':'first wizard','frames':[{'secret':'hidden'}]},
            {'speaker':'USER','utterance':'second user','frames':frames},
            {'speaker':'SYSTEM','utterance':'future answer','frames':[{'secret':'hidden'}]}]}
        us,prev,targets=study.extract_dialogue(d,{'hotel-area':{'north','south'}})
        self.assertEqual(us,['first user','second user'])
        self.assertEqual(prev,['','first wizard'])
        self.assertEqual(targets,[(('north',),),(('north',),)])
        d['turns'][-1]['utterance']='different future reply'
        self.assertEqual(study.extract_dialogue(d,{'hotel-area':{'north'}}),(us,prev,targets))

    def test_history_operator_never_crosses_dialogues_or_uses_future_pairs(self):
        data=SimpleNamespace(starts=np.array([0,4]),lengths=np.array([4,2]),user=list(range(6)))
        prev,old=study.first_and_old(data)
        self.assertEqual(prev[4].nnz,0)
        self.assertEqual(old[5].nnz,0)
        self.assertEqual(prev[3,2],1)
        self.assertAlmostEqual(float(old[3,0]),.8)
        self.assertEqual(old[3,1],1)
        self.assertEqual(old[3,2],0)
        self.assertEqual(old[1,3],0)

    def test_recursive_checkpoint_only_uses_prior_prediction_and_resets(self):
        data=SimpleNamespace(user=[0]*5,starts=np.array([0,3]),lengths=np.array([3,2]))
        text=sparse.csr_matrix((5,1),dtype=np.float32)
        def auto_increment(_models,x):
            return ((np.asarray(x[:,1:].argmax(axis=1)).ravel()+1)%3).reshape(-1,1)
        with patch.object(study,'predict',side_effect=auto_increment):
            pred,previous=study.rollout([None],text,data,np.array([0]),3)
        self.assertEqual(pred[:,0].tolist(),[1,2,0,1,2])
        self.assertEqual(previous[:,0].tolist(),[0,1,2,0,1])

    def test_unknown_and_alternative_labels_and_update_denominators(self):
        d=SimpleNamespace(starts=np.array([0]),lengths=np.array([4]),user=[0]*4,targets=[
            [(study.EMPTY,)], [('north','n')], [('north',)], [('unseen',)]])
        maps=[{study.EMPTY:0,'north':1,'n':2}]
        ref,active,change,unseen,multi=study.grading(d,maps,[{study.EMPTY,'north'}])
        self.assertEqual(multi,1)
        self.assertEqual(change[:,0].tolist(),[0,1,0,2])
        self.assertEqual(unseen[:,0].tolist(),[False,False,False,True])
        pred=np.array([[0],[2],[1],[1]])
        ok=(pred[:,:,None]==ref).any(axis=2)
        self.assertEqual(ok[:,0].tolist(),[True,True,True,False])
        self.assertEqual(study.stats(ok,pred,active,change,unseen,['x'])['updates']['allUpdates']['count'],2)

if __name__=='__main__':
    unittest.main()
