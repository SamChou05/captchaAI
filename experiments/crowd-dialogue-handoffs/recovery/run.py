"""Evaluate compact corrective update policies on previously unscored MultiWOZ dev dialogues."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import study as prior
import numpy as np
from sklearn.linear_model import SGDClassifier
from threadpoolctl import threadpool_limits

COPY=0
CLEAR=1
FOLDS=3
PAIRS=(('oofUpdate','goldUpdate'),('oofUpdate','oldCompact'),('oofUpdate','linked'),('oofUpdate','alwaysCarry'),
       ('goldUpdate','oldCompact'))


def lock():
    original=json.loads((HERE.parent/'lock.json').read_text())
    assert prior.lock()==original
    paths=['design.md','source.json','fetch_dev.py','run.py','../results.json','../source.json','../study.py','../fetch.py']
    d={'originalStudy':original['designHash'],'folds':FOLDS,'foldSalt':'multiwoz-checkpoint-rollin-v1/',
       'sourceHashes':{p:prior.digest((HERE/p).read_bytes()) for p in paths},
       'passes':8,'seed':41,'bootstrapSamples':10000,'bootstrapSeed':20261123,
       'weightRule':'noncopy = clip(sqrt(copy / noncopy), 1, 8)','packages':original['design']['packages']}
    return {'designHash':prior.digest(json.dumps(d,sort_keys=True,separators=(',',':')).encode())[:16],'design':d}


def fold_of(name):
    return int.from_bytes(sha256(('multiwoz-checkpoint-rollin-v1/'+name).encode()).digest(),'big')%FOLDS


def action_targets(gold,allowed,old):
    result=(gold+1).astype(np.int16)  # EMPTY has ID zero, so +1 gives CLEAR.
    same=(old[:,:,None]==allowed).any(axis=2)
    result[same]=COPY
    return result


def apply_actions(old,actions):
    if (actions<0).any(): raise ValueError('Unexpected action code')
    return np.where(actions==COPY,old,actions-1).astype(np.int16)


def fit_actions(x,labels):
    models=[]; summary=[];h=sha256()
    for y in labels.T:
        n_copy=int((y==COPY).sum())
        n_change=len(y)-n_copy
        w=min(8,max(1,(n_copy/n_change)**.5)) if n_change else 1
        summary.append({'copy':n_copy,'noncopy':n_change,'noncopyWeight':float(w)})
        classes=np.unique(y)
        if len(classes)==1:
            models.append(int(classes[0]));h.update(classes.tobytes())
            continue
        fit=SGDClassifier(loss='log_loss',alpha=.0001,max_iter=8,tol=None,random_state=41,average=True,n_jobs=1)
        fit.fit(x,y,sample_weight=np.where(y==COPY,1,w).astype(np.float32))
        models.append(fit)
        for arr in (fit.classes_,fit.coef_,fit.intercept_): h.update(arr.tobytes())
    return models,{'weightsSha256':h.hexdigest(),'slots':summary}


def roll_edits(models,text,starts,lengths,offsets,width):
    # This actor receives text and its own prior outputs only. The global row
    # indexes merely preserve boundaries for each selected dialogue.
    pred=np.zeros((text.shape[0],len(models)),dtype=np.int16)
    previous=np.zeros_like(pred)
    for t in range(max(lengths)):
        idx=starts[lengths>t]+t
        if t: previous[idx]=pred[idx-1]
        x=prior.checkpoint(text[idx],previous[idx],offsets,width)
        pred[idx]=apply_actions(previous[idx],prior.predict(models,x))
    return pred,previous


def write_cache(path,**values):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**values);tmp.replace(path)


def learned(train,dev,labels,allowed,maps,cache,original):
    tr_blocks=prior.text_blocks(train);ev_blocks=prior.text_blocks(dev)
    current=prior.features(tr_blocks,'compact')
    dev_text=prior.features(ev_blocks,'compact')
    sizes=[len(m) for m in maps]; offsets=np.cumsum([0,*sizes[:-1]],dtype=np.int32);width=sum(sizes)
    true_previous=np.roll(labels,1,axis=0)
    true_previous[train.starts]=0
    gold_x=prior.checkpoint(current,true_previous,offsets,width)
    correct_targets=action_targets(labels,allowed,true_previous)
    folds=np.array([fold_of(name) for name in train.ids],dtype=np.int8)
    turn_fold=np.repeat(folds,train.lengths)
    assert set(folds)=={0,1,2}
    oof_previous=np.zeros_like(labels)
    coverage=np.zeros(len(labels),dtype=np.uint8)
    traces={}
    for fold in range(FOLDS):
        withheld=folds==fold
        test_idx=np.nonzero(turn_fold==fold)[0]
        keep=turn_fold!=fold
        file=cache/f'fold-{fold}.npz'
        if not file.exists():
            models,rec=fit_actions(gold_x[keep],correct_targets[keep])
            _,old=roll_edits(models,current,train.starts[withheld],train.lengths[withheld],offsets,width)
            write_cache(file,idx=test_idx,old=old[test_idx],metadata=np.array(json.dumps(rec)))
        with np.load(file,allow_pickle=False) as saved:
            assert np.array_equal(saved['idx'],test_idx)
            oof_previous[test_idx]=saved['old'];coverage[test_idx]+=1
            traces['fold'+str(fold)]={'fitDialogues':int((~withheld).sum()),'fitTurns':int(keep.sum()),
                'rollinDialogues':int(withheld.sum()),'rollinTurns':len(test_idx),'fit':json.loads(str(saved['metadata']))}
        print('Prepared out-of-fold training checkpoints '+str(fold+1)+'/3',file=sys.stderr,flush=True)
    assert np.all(coverage==1) and np.all(oof_previous[train.starts]==0)
    output={};previous={};fits={}
    for kind in ['goldUpdate','oofUpdate','oldCompact','linked']:
        file=cache/(kind+'.npz')
        if not file.exists():
            if kind in ('goldUpdate','oofUpdate'):
                old=true_previous if kind=='goldUpdate' else oof_previous
                targets=correct_targets if kind=='goldUpdate' else action_targets(labels,allowed,old)
                x=gold_x if kind=='goldUpdate' else prior.checkpoint(current,old,offsets,width)
                models,record=fit_actions(x,targets)
                p,prev=roll_edits(models,dev_text,dev.starts,dev.lengths,offsets,width)
            elif kind=='oldCompact':
                models,proof=prior.fit(gold_x,labels)
                assert proof==original['fittedWeightHashes']['compact'],'Original compact parameters differ'
                p,prev=prior.rollout(models,dev_text,dev,offsets,width)
                record={'weightsSha256':proof}
            else:
                models,proof=prior.fit(prior.features(tr_blocks,'linked'),labels)
                assert proof==original['fittedWeightHashes']['linked'],'Original linked parameters differ'
                p=prior.predict(models,prior.features(ev_blocks,'linked'))
                prev=np.roll(p,1,axis=0);prev[dev.starts]=0
                record={'weightsSha256':proof}
            write_cache(file,p=p,prev=prev,metadata=np.array(json.dumps(record)))
        with np.load(file,allow_pickle=False) as saved:
            output[kind]=saved['p'];previous[kind]=saved['prev'];fits[kind]=json.loads(str(saved['metadata']))
        if kind in ('goldUpdate','oofUpdate','oldCompact'):
            output['persistBefore'+kind[0].upper()+kind[1:]]=previous[kind]
        print('Evaluated '+kind,file=sys.stderr,flush=True)
    output['alwaysCarry']=np.zeros_like(output['oofUpdate'])
    traces['trainingCheckpointDisagreementsWithCanonicalPrevious']={
        'wrongSlots':int((oof_previous!=true_previous).sum()),'slotInputs':int(labels.size),
        'wrongRows':int((oof_previous!=true_previous).any(axis=1).sum()),'rows':len(labels)}
    return output,previous,{'foldFits':traces,'finalFits':fits}


def paired(a,b):
    delta=a.astype(np.int8)-b.astype(np.int8)
    n=len(delta);rng=np.random.default_rng(20261123)
    draws=np.concatenate([delta[rng.integers(n,size=(250,n))].mean(axis=1) for _ in range(40)]) if n else []
    return {'dialogues':n,'gainedOnly':int((delta>0).sum()),'lostOnly':int((delta<0).sum()),
            'difference':float(delta.mean()) if n else None,'pairedDialoguePercentile95':np.quantile(draws,[.025,.975]).tolist() if n else None}


def measure(dev,slots,maps,seen,preds,old):
    allowed,active,change,unseen,multi=prior.grading(dev,maps,seen)
    oks={k:(v[:,:,None]==allowed).any(axis=2) for k,v in preds.items()}
    joint={k:v.all(axis=1) for k,v in oks.items()}
    final=dev.final
    has=active[final].any(axis=1)
    domain_count=np.column_stack([active[final][:,[s.startswith(d+'-') for s in slots]].any(axis=1) for d in prior.DOMAINS]).sum(axis=1)
    report={'devDialogues':len(dev.ids),'devUserTurns':len(dev.user),'multivaluedTargets':multi,
            'slotTargetsWithoutAnyTrainSeenValue':int(unseen.sum()),'turnLevel':{},'final':{}}
    for k,p in preds.items():
        scores=prior.stats(oks[k],p,active,change,unseen,slots)
        if k in old:
            old_correct=(old[k][:,:,None]==allowed).any(axis=2)
            stable=active&(change==0)
            for key,mask in [('stablePresentPreviouslyWrong',stable&~old_correct),('stablePresentPreviouslyCorrect',stable&old_correct),
                             ('currentTargetNeedsRepair',~old_correct),('alreadyCorrectCurrentTarget',old_correct)]:
                correct=int(oks[k][mask].sum())
                scores[key]={'eligible':int(mask.sum()),'correctAfterReadingCurrent':correct,'rate':prior.ratio(correct,mask.sum())}
        report['turnLevel'][k]=scores
    for name,mask in [('primaryActive',has),('all',np.ones(len(has),dtype=bool)),('allEmpty',~has),
                      ('longMulti',(dev.lengths>=8)&(domain_count>=2))]:
        idx=final[mask]
        report['final'][name]={'dialogues':len(idx),'models':{k:{'jointCorrect':int(v[idx].sum()),'jointRate':prior.ratio(v[idx].sum(),len(idx))}
                                           for k,v in joint.items()},
                         'paired':{a+'Minus'+b[0].upper()+b[1:]:paired(joint[a][idx],joint[b][idx]) for a,b in PAIRS}}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['lock','run']);args=parser.parse_args()
    fixed=lock()
    if args.action=='lock': print(json.dumps(fixed,indent=2));return
    assert json.loads((HERE/'lock.json').read_text())==fixed
    manifest=json.loads((HERE.parent/'source.json').read_text());extra=json.loads((HERE/'source.json').read_text())
    assert manifest['commit']==extra['commit'] and not(set(manifest['files'])&set(extra['files']))
    schema_bytes=(prior.LOCAL/prior.PREFIX/'schema.json').read_bytes()
    assert prior.check(schema_bytes,manifest['files'][prior.PREFIX+'schema.json'])
    slots=prior.ontology(json.loads(schema_bytes));train=prior.load('train',manifest,slots);dev=prior.load('dev',extra,slots)
    test_ids=prior.load('test',manifest,slots).ids
    assert set(dev.ids).isdisjoint(train.ids) and set(dev.ids).isdisjoint(test_ids)
    raw=prior.canonical_train_labels(train,slots);maps=prior.encoders(raw,slots);seen=[set(x) for x in zip(*raw)]
    labels=np.array([[m[v] for m,v in zip(maps,r)] for r in raw],dtype=np.int16)
    allowed=prior.grading(train,maps,seen)[0]
    cache=HERE/'.local'/fixed['designHash'];cache.mkdir(parents=True,exist_ok=True)
    original=json.loads((HERE.parent/'results.json').read_text())
    with threadpool_limits(limits=1):
        predictions,previous,fits=learned(train,dev,labels,allowed,maps,cache,original)
        report=measure(dev,slots,maps,seen,predictions,previous)
    report.update(designHash=fixed['designHash'],originalStudy=original['designHash'],trainDialogues=len(train.ids),
                  trainUserTurns=len(train.user),slots=list(slots),training=fits,
                  updateRecipeTrainingRowPasses=8*3*len(train.user),singleFitRowPasses=8*len(train.user))
    prior.save(HERE/'results.json',report)


if __name__=='__main__':
    main()
