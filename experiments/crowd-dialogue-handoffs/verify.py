"""Check held-out dialogue counts and separate retained facts from new slot updates."""

import json
import numpy as np
from study import HERE, LOCAL, PREFIX, canonical_train_labels, encoders, grading, load, ontology


def main():
    fixed=json.loads((HERE/'lock.json').read_text())
    result=json.loads((HERE/'results.json').read_text())
    assert result['designHash']==fixed['designHash']
    manifest=json.loads((HERE/'source.json').read_text())
    slots=ontology(json.loads((LOCAL/PREFIX/'schema.json').read_text()))
    train=load('train',manifest,slots);test=load('test',manifest,slots)
    raw=canonical_train_labels(train,slots)
    maps=encoders(raw,slots)
    train_values=[set(v) for v in zip(*raw)]
    allowed,active,change,_,_=grading(test,maps,train_values)
    final=test.final
    active_final=active[final].any(axis=1)
    pred={}
    for f in (HERE/'.local'/fixed['designHash']).glob('*.npz'):
        with np.load(f,allow_pickle=False) as archive:
            pred.update({k:archive[k] for k in archive.files if k!='weightsSha256'})
    pred['allEmpty']=np.zeros_like(pred['local'])
    modes=[max(set(col),key=col.count) for col in zip(*raw)]
    pred['trainMode']=np.tile([m[v] for v,m in zip(modes,maps)],(len(test.user),1))
    report={}
    joint={}
    for name,p in pred.items():
        valid=(p[:,:,None]==allowed).any(axis=2)
        joint[name]=valid.all(axis=1)
        stable=active&(change==0)
        masks={'presentAndUnchanged':stable,'newOrChangedOrCleared':change!=0,
               'finalPresentAndUnchanged':stable[final]}
        src={'presentAndUnchanged':valid,'newOrChangedOrCleared':valid,'finalPresentAndUnchanged':valid[final]}
        report[name]={k:{'correct':int(src[k][v].sum()),'count':int(v.sum())} for k,v in masks.items()}
        primary=result['final']['primaryActive']['models'][name]
        assert int(joint[name][final[active_final]].sum())==primary['jointCorrect']
        assert int(joint[name].sum())==result['turnLevel'][name]['jointCorrect']
        assert report[name]['newOrChangedOrCleared']=={k:result['turnLevel'][name]['updates']['allUpdates'][k] for k in ('correct','count')}
    assigned=result['final']['primaryActive']
    assert len(final)==1000 and int(active_final.sum())==assigned['dialogues']==849
    for models,contrast in [(('linked','local'),'linkedMinusLocal'),(('linked','compact'),'linkedMinusCompact')]:
        a,b=(joint[m][final[active_final]] for m in models)
        oracle=assigned['paired'][contrast]
        assert int((a&~b).sum())==oracle['gainedOnly'] and int((~a&b).sum())==oracle['lostOnly']
    print(json.dumps({'designHash':fixed['designHash'],'status':'verified','models':report},indent=2))


if __name__=='__main__':
    main()
