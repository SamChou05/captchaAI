"""Audit fold isolation, autoregressive state boundaries and primary paired outcomes."""

import json
from pathlib import Path
import numpy as np
import run


def main():
    p=run.prior
    fixed=run.lock()
    report=json.loads((run.HERE/'results.json').read_text())
    assert report['designHash']==fixed['designHash']
    source=json.loads((run.HERE.parent/'source.json').read_text())
    slices=json.loads((run.HERE/'source.json').read_text())
    slots=p.ontology(json.loads((p.LOCAL/p.PREFIX/'schema.json').read_text()))
    train=p.load('train',source,slots);dev=p.load('dev',slices,slots)
    labels=p.canonical_train_labels(train,slots);maps=p.encoders(labels,slots)
    ref,active,change,_,_=p.grading(dev,maps,[set(col) for col in zip(*labels)])
    cache=run.HERE/'.local'/fixed['designHash']
    folds=np.repeat([run.fold_of(k) for k in train.ids],train.lengths)
    used=np.zeros(len(folds),dtype=np.uint8)
    for i in range(3):
        with np.load(cache/f'fold-{i}.npz',allow_pickle=False) as f:
            assert np.all(folds[f['idx']]==i)
            used[f['idx']]+=1
        info=report['training']['foldFits']['fold'+str(i)]
        assert info['fitTurns']==int((folds!=i).sum()) and info['rollinTurns']==int((folds==i).sum())
    assert np.all(used==1)
    assert sum(report['training']['foldFits']['fold'+str(i)]['fitTurns'] for i in range(3))==2*len(train.user)
    old=json.loads((run.HERE.parent/'results.json').read_text())
    for new,prior in [('linked','linked'),('oldCompact','compact')]:
        assert report['training']['finalFits'][new]['weightsSha256']==old['fittedWeightHashes'][prior]
    indexes=dev.final[active[dev.final].any(axis=1)]
    joint={}
    for k in ('oldCompact','goldUpdate','oofUpdate','linked'):
        with np.load(cache/(k+'.npz'),allow_pickle=False) as f:
            pred=f['p'];prev=f['prev']
        assert np.all(prev[dev.starts]==0)
        rest=np.ones(len(pred),dtype=bool);rest[dev.starts]=False
        assert np.array_equal(prev[rest],pred[np.flatnonzero(rest)-1])
        success=(pred[:,:,None]==ref).any(axis=2)
        joint[k]=success[indexes].all(axis=1)
        assert int(joint[k].sum())==report['final']['primaryActive']['models'][k]['jointCorrect']
        eligible=active&(change==0)&~(prev[:,:,None]==ref).any(axis=2)
        repairs=report['turnLevel'][k]['stablePresentPreviouslyWrong']
        assert int(eligible.sum())==repairs['eligible'] and int(success[eligible].sum())==repairs['correctAfterReadingCurrent']
    joint['alwaysCarry']=np.zeros(len(indexes),dtype=bool)
    for a,b in run.PAIRS:
        r=report['final']['primaryActive']['paired'][a+'Minus'+b[0].upper()+b[1:]]
        assert int((joint[a]&~joint[b]).sum())==r['gainedOnly'] and int((joint[b]&~joint[a]).sum())==r['lostOnly']
    print('Verified held-out folds, per-dialogue roll-in, unchanged original fits and paired outcomes.')


if __name__=='__main__':
    main()
