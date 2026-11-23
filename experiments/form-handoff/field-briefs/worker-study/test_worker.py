import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import worker


class WorkerBatches(unittest.TestCase):
    def test_stateless_matched_batches_counterbalance_and_resume_without_inference(self):
        teacher={'model':'stub','revision':'stub','max_value_tokens':40}
        def fixture(i,arm):
            return {'jobId':str(i),'goal':arm+' '+str(i),'fields':[{'name':'name'}]}
        jobs={k:[fixture(i,k) for i in range(470)] for k in ('full','brief')}
        ordered=list(worker.schedule(jobs))
        self.assertEqual([(i,a) for i,a,_ in ordered[:4]],[(0,'full'),(0,'brief'),(1,'brief'),(1,'full')])
        for i in range(0,len(ordered),2):
            self.assertEqual([x['jobId'] for x in ordered[i][2]],[x['jobId'] for x in ordered[i+1][2]])
        def predict(_model,batch):
            return {'generationSeconds':1,'jobs':[{'jobId':j['jobId'],'narrativeTokens':3,'outputs':[
                {'field':'name','value':'recorded','promptTokensSha256':'a'*64,'promptTokens':4}]} for j in batch]}
        with TemporaryDirectory() as d,contextlib.redirect_stderr(io.StringIO()):
            d=Path(d);(d/'jobs.json').write_text(json.dumps({'jobs':jobs,'lock':'fixture'}))
            with patch.object(worker.assigned,'AssignedWorker') as cls,patch.object(worker.assigned,'generate',side_effect=predict) as generate:
                cls.return_value.dispatch.return_value=teacher
                worker.run(d,teacher)
                self.assertEqual(generate.call_count,314)
            before=(d/'outputs.json').read_bytes()
            with patch.object(worker.assigned,'AssignedWorker',side_effect=AssertionError('unexpected model start')):
                worker.run(d,teacher)
            self.assertEqual(before,(d/'outputs.json').read_bytes())
            record=d/'worker-batches/000-full.json'
            changed=json.loads(record.read_text());changed['inputSha256']='wrong';record.write_text(json.dumps(changed))
            with self.assertRaises(AssertionError):worker.run(d,teacher)

if __name__=='__main__':unittest.main()
