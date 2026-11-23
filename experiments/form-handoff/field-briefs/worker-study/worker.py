"""Stateless paired teacher inference, with atomic batch receipts at fixed boundaries."""
import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('assigned_fields',HERE.parents[1]/'assigned-fields/worker.py')
assigned=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assigned)


def schedule(jobs):
    assert len(jobs['full'])==len(jobs['brief'])
    assert [j['jobId'] for j in jobs['full']]==[j['jobId'] for j in jobs['brief']]
    for start in range(0,len(jobs['full']),3):
        index=start//3
        for arm in (('full','brief') if index%2==0 else ('brief','full')):
            yield index,arm,jobs[arm][start:start+3]


def run(directory,teacher):
    payload=json.loads((directory/'jobs.json').read_text())
    jobs=payload['jobs']
    assert set(jobs)=={'full','brief'} and len(jobs['full'])==470
    assert len(set(j['jobId'] for j in jobs['full']))==470
    receipts=directory/'worker-batches'
    receipts.mkdir(exist_ok=True)
    worker=None
    out=[]
    for index,arm,batch in schedule(jobs):
        name=f'{index:03}-{arm}'
        file=receipts/(name+'.json')
        digest=assigned.fingerprint(batch)
        if file.is_file():
            result=json.loads(file.read_text())
        else:
            if worker is None:
                worker=assigned.AssignedWorker(directory/'unused-adapters','teacher')
                info=worker.dispatch({'op':'ping'})
                for key in ('model','revision','max_value_tokens'):
                    assert info[key]==teacher[key],key
            result={'arm':arm,'batch':index,'inputSha256':digest,'lock':payload['lock'],'teacher':info,
                    **assigned.generate(worker,batch)}
            assigned.write(file,result)
        assert result['inputSha256']==digest and result['arm']==arm and result['batch']==index
        assert result['lock']==payload['lock']
        for key in ('model','revision','max_value_tokens'):
            assert result['teacher'][key]==teacher[key],key
        assert [j['jobId'] for j in result['jobs']]==[j['jobId'] for j in batch]
        for j,returned in zip(batch,result['jobs'],strict=True):
            assert [f['name'] for f in j['fields']]==[a['field'] for a in returned['outputs']]
            assert all(isinstance(a['value'],str) and len(a['promptTokensSha256'])==64 for a in returned['outputs'])
        out.append(result)
        if index%20==0 and arm=='full':print(f'Batch {index+1}/157',file=sys.stderr,flush=True)
    assigned.write(directory/'outputs.json',{'lock':payload['lock'],'batches':out})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    args=ap.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        run(args.directory,json.loads((HERE/'lock.json').read_text())['teacher'])
