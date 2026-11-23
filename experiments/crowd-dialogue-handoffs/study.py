"""Causal dialogue-state tracking on the official MultiWOZ 2.2 train and test splits."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from fetch import HERE, LOCAL, check

PREFIX='data/MultiWOZ_2.2/'
EMPTY='<unset>'
DOMAINS=('hotel','restaurant','attraction')
MODELS=('local','two','linked','compact','linkedCompact')
CONTRASTS=(('linked','local'),('linked','two'),('compact','local'),('linked','compact'),
           ('linkedCompact','compact'),('linkedTrainLocalInput','local'))
WIDTH=8192


def digest(data):
    return sha256(data).hexdigest()


def save(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def lock():
    source=json.loads((HERE/'source.json').read_text())
    sources={k:digest((HERE/k).read_bytes()) for k in ('source.json','fetch.py','study.py','design.md','requirements.txt')}
    design={'sources':sources,'upstreamCommit':source['commit'],'domains':DOMAINS,'models':MODELS,
            'hashWidthPerRoleWindow':WIDTH,'oldExchangeDecay':0.8,'passes':8,'seed':41,
            'bootstrapSeed':20261123,'bootstrapSamples':10000,
            'packages':{'numpy':np.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__}}
    if design['packages']!={'numpy':'2.2.6','scipy':'1.15.3','scikit-learn':'1.6.1'}:
        raise ValueError('Install the pinned requirements before freezing or executing')
    # Round trip tuples into their canonical JSON representation.
    design=json.loads(json.dumps(design))
    return {'designHash':digest(json.dumps(design,sort_keys=True,separators=(',',':')).encode())[:16],'design':design}


def canonical(text):
    return ' '.join(text.casefold().split())


def ontology(schema):
    slots={s['name']:{canonical(v) for v in s['possible_values']}
           for service in schema if service['service_name'] in DOMAINS for s in service['slots'] if s['is_categorical']}
    if Counter(k.split('-')[0] for k in slots)!={'hotel':9,'restaurant':4,'attraction':2}:
        raise ValueError('Unexpected released categorical slot ontology')
    return dict(sorted(slots.items()))


def extract_dialogue(dialogue, slots):
    """Separate observable messages from labels. The current wizard reply is never included."""
    users=[]; preceding=[]; targets=[]
    prev_system=''
    for i,t in enumerate(dialogue['turns']):
        expected='USER' if i%2==0 else 'SYSTEM'
        if t['speaker']!=expected:
            raise ValueError('Nonalternating conversation')
        if expected=='SYSTEM':
            prev_system=t['utterance']
            continue
        users.append(t['utterance'])
        preceding.append(prev_system)
        labels={}
        for frame in t['frames']:
            for name,values in frame['state']['slot_values'].items():
                if name in slots:
                    if name in labels: raise ValueError('Duplicate service slot')
                    vals=tuple(sorted({canonical(v) for v in values if canonical(v)}))
                    if EMPTY in vals: raise ValueError('Reserved missing label appears in dataset')
                    if vals: labels[name]=vals
        targets.append(tuple(labels.get(k,(EMPTY,)) for k in slots))
    if not users: raise ValueError('Empty conversation')
    return users,preceding,targets


@dataclass
class Partition:
    user: list
    wizard: list
    targets: list
    ids: list
    starts: np.ndarray
    lengths: np.ndarray

    @property
    def final(self):
        return self.starts+self.lengths-1


def load(split,source,slots):
    users=[];wizard=[];targets=[];ids=[];starts=[];lengths=[]
    for key,meta in sorted(source['files'].items()):
        if not key.startswith(PREFIX+split+'/dialogues_'): continue
        blob=(LOCAL/key).read_bytes()
        if not check(blob,meta): raise ValueError('Incorrect source bytes: '+key)
        for d in json.loads(blob):
            u,w,g=extract_dialogue(d,slots)
            ids.append(d['dialogue_id']);starts.append(len(users));lengths.append(len(u))
            users.extend(u);wizard.extend(w);targets.extend(g)
    if len(ids)!=len(set(ids)) or not ids: raise ValueError('Missing or duplicate dialogue IDs')
    return Partition(users,wizard,targets,ids,np.array(starts),np.array(lengths))


def canonical_train_labels(part, slots):
    names=list(slots)
    return [[min(options,key=lambda v:(v not in slots[name],v)) for name,options in zip(names,turn)] for turn in part.targets]


def encoders(gold,slots):
    return [{v:i for i,v in enumerate([EMPTY,*sorted((set(col)|slots[name])-{EMPTY})])}
            for name,col in zip(slots,zip(*gold))]


def first_and_old(part):
    n=len(part.user)
    cur=[];prior=[];old_rows=[];old_cols=[];old_weight=[]
    for start,count in zip(part.starts,part.lengths):
        for t in range(count):
            i=start+t
            if t: cur.append(i);prior.append(i-1)
            for lag in range(2,t+1):
                old_rows.append(i);old_cols.append(i-lag);old_weight.append(.8**(lag-2))
    one=sparse.csr_matrix((np.ones(len(cur),dtype=np.float32),(cur,prior)),shape=(n,n))
    old=sparse.csr_matrix((np.array(old_weight,dtype=np.float32),(old_rows,old_cols)),shape=(n,n))
    return one,old


def text_blocks(part):
    vectorizer=HashingVectorizer(n_features=WIDTH,ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',
                                 binary=True,alternate_sign=False,norm='l2',dtype=np.float32)
    u=vectorizer.transform(part.user);w=vectorizer.transform(part.wizard)
    prev,old=first_and_old(part)
    return [u,w,prev@u,prev@w,normalize(old@u,copy=False),normalize(old@w,copy=False)]


def features(blocks, arm):
    limit=2 if arm in ('local','compact') else 4 if arm=='two' else 6
    used=blocks[:limit]
    if limit<6:
        used=[*used,sparse.csr_matrix((blocks[0].shape[0],WIDTH*(6-limit)),dtype=np.float32)]
    return sparse.hstack(used,format='csr',dtype=np.float32)


def checkpoint(matrix, previous, offsets, width):
    n,slots=previous.shape
    idx=(previous.astype(np.int32)+offsets[None,:]).ravel()
    pointers=np.arange(0,(n+1)*slots,slots,dtype=np.int32)
    values=sparse.csr_matrix((np.ones(len(idx),dtype=np.float32),idx,pointers),shape=(n,width))
    return sparse.hstack([matrix,values],format='csr',dtype=np.float32)


def fit(matrix,labels):
    models=[]
    h=sha256()
    for col in labels.T:
        unique=np.unique(col)
        if len(unique)==1:
            models.append(int(unique[0]));h.update(unique.tobytes())
        else:
            clf=SGDClassifier(loss='log_loss',alpha=.0001,max_iter=8,tol=None,random_state=41,average=True,n_jobs=1)
            clf.fit(matrix,col)
            models.append(clf)
            for fitted in (clf.classes_,clf.coef_,clf.intercept_): h.update(fitted.tobytes())
    return models,h.hexdigest()


def predict(models,matrix):
    return np.column_stack([np.full(matrix.shape[0],m,dtype=np.int16) if isinstance(m,int) else m.predict(matrix)
                            for m in models]).astype(np.int16)


def rollout(models,matrix,part,offsets,width):
    # Every active dialogue has exactly one decision evaluated at this wave.
    # Only model outputs enter the next wave. No annotated frame is available here.
    predictions=np.zeros((len(part.user),len(models)),dtype=np.int16)
    previous=np.zeros_like(predictions)
    for turn in range(max(part.lengths)):
        idx=part.starts[turn<part.lengths]+turn
        if turn: previous[idx]=predictions[idx-1]
        predictions[idx]=predict(models,checkpoint(matrix[idx],previous[idx],offsets,width))
    return predictions,previous


def train_and_predict(train,test,gold,maps,cache):
    train_blocks=text_blocks(train);test_blocks=text_blocks(test)
    previous=np.roll(gold,1,axis=0)
    previous[train.starts]=0
    sizes=[len(col) for col in maps]
    offsets=np.cumsum([0,*sizes[:-1]],dtype=np.int32)
    result={}; proofs={}
    for arm in MODELS:
        path=cache/(arm+'.npz')
        if not path.exists():
            x=features(train_blocks,arm)
            if arm in ('compact','linkedCompact'): x=checkpoint(x,previous,offsets,sum(sizes))
            models,proof=fit(x,gold)
            del x
            x=features(test_blocks,arm)
            if arm in ('compact','linkedCompact'):
                pred,past=rollout(models,x,test,offsets,sum(sizes))
            else: pred=predict(models,x)
            saveable={arm:pred,'weightsSha256':np.array(proof)}
            if arm=='compact': saveable['persistPreviousCompact']=past
            if arm=='linked': saveable['linkedTrainLocalInput']=predict(models,features(test_blocks,'local'))
            temp=path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**saveable);temp.replace(path)
            del models,x,saveable
        with np.load(path,allow_pickle=False) as data:
            proofs[arm]=str(data['weightsSha256'])
            for key in data.files:
                if key=='weightsSha256':continue
                assert data[key].shape==(len(test.user),len(maps))
                result[key]=data[key]
        print('Finished '+arm,file=sys.stderr,flush=True)
    result['allEmpty']=np.zeros_like(result['local'])
    modal=np.array([np.bincount(col).argmax() for col in gold.T])
    result['trainMode']=np.tile(modal,(len(test.user),1))
    return result,proofs


def grading(test,maps,training_values):
    n=len(test.user);s=len(maps)
    active=np.zeros((n,s),dtype=bool); change=np.zeros((n,s),dtype=np.int8)
    unseen=np.zeros((n,s),dtype=bool);multi=0
    allowed=[]
    for start,count in zip(test.starts,test.lengths):
        previous=[(EMPTY,)]*s
        for i in range(start,start+count):
            target=test.targets[i]
            coded=[]
            for k,(a,b) in enumerate(zip(previous,target)):
                active[i,k]=b!=(EMPTY,)
                multi+=int(len(b)>1)
                unseen[i,k]=not any(v in training_values[k] for v in b)
                coded.append(tuple(maps[k].get(v,-1) for v in b))
                if set(a).isdisjoint(b): change[i,k]=1 if a==(EMPTY,) else 3 if b==(EMPTY,) else 2
            allowed.append(coded);previous=target
    width=max(len(b) for a in allowed for b in a)
    array=np.full((n,s,width),-1,dtype=np.int16)
    for i,row in enumerate(allowed):
        for k,b in enumerate(row): array[i,k,:len(b)]=b
    return array,active,change,unseen,multi


def ratio(x,n):
    return float(x/n) if n else None


def stats(ok,pred,active,change,unseen,slots):
    joint=ok.all(axis=1)
    changed_turn=(change!=0).any(axis=1)
    out={'turns':len(joint),'jointCorrect':int(joint.sum()),'jointRate':ratio(joint.sum(),len(joint)),
         'updateTurns':int(changed_turn.sum()),'jointCorrectOnUpdateTurns':int(joint[changed_turn].sum()),
         'jointRateOnUpdateTurns':ratio(joint[changed_turn].sum(),changed_turn.sum()),'updates':{}}
    for name,mask in [('allUpdates',change!=0),('added',change==1),('replaced',change==2),('cleared',change==3),
                      ('unseenTargets',unseen)]:
        out['updates'][name]={'count':int(mask.sum()),'correct':int(ok[mask].sum()),'accuracy':ratio(ok[mask].sum(),mask.sum())}
    out['bySlot']={}
    for k,name in enumerate(slots):
        pos=active[:,k];neg=~pos
        tp=int(ok[pos,k].sum());false_positive=int((pred[neg,k]!=0).sum())
        out['bySlot'][name]={'present':int(pos.sum()),'presentCorrect':tp,'presentAccuracy':ratio(tp,pos.sum()),
                             'absent':int(neg.sum()),'falsePositives':false_positive,'absentFalsePositiveRate':ratio(false_positive,neg.sum())}
    return out


def paired(joint,idx):
    output={}
    for a,b in CONTRASTS:
        delta=joint[a][idx].astype(np.int8)-joint[b][idx].astype(np.int8)
        n=len(delta)
        rng=np.random.default_rng(20261123)
        draws=np.concatenate([delta[rng.integers(n,size=(250,n))].mean(axis=1) for _ in range(40)]) if n else []
        output[a+'Minus'+b[0].upper()+b[1:]]={'dialogues':n,'gainedOnly':int((delta>0).sum()),'lostOnly':int((delta<0).sum()),
            'difference':float(delta.mean()) if n else None,'pairedDialoguePercentile95':np.quantile(draws,[.025,.975]).tolist() if n else None}
    return output


def evaluate(test,slots,maps,train_values,predictions):
    allowed,active,change,unseen,multi=grading(test,maps,train_values)
    ok={k:(p[:,:,None]==allowed).any(axis=2) for k,p in predictions.items()}
    joint={k:v.all(axis=1) for k,v in ok.items()}
    final=test.final
    has=active[final].any(axis=1)
    domain_count=np.column_stack([active[final][:,[n.startswith(d+'-') for n in slots]].any(axis=1) for d in DOMAINS]).sum(axis=1)
    groups={'primaryActive':has,'all':np.ones(len(final),dtype=bool),'allEmpty':~has,'longMulti':(test.lengths>=8)&(domain_count>=2)}
    report={'testDialogues':len(final),'testUserTurns':len(test.user),'testMultivaluedSlotTargets':multi,
            'testSlotTargetsWithoutAnyTrainSeenValue':int(unseen.sum()),'slots':list(slots),'turnLevel':{},'final':{}}
    for model,p in predictions.items(): report['turnLevel'][model]=stats(ok[model],p,active,change,unseen,slots)
    for name,subset in groups.items():
        idx=final[subset]
        arms={k:{'jointCorrect':int(v[idx].sum()),'jointRate':ratio(v[idx].sum(),len(idx))} for k,v in joint.items()}
        report['final'][name]={'dialogues':len(idx),'models':arms,'paired':paired(joint,idx)}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['lock','run'])
    args=parser.parse_args()
    fixed=lock()
    if args.action=='lock': print(json.dumps(fixed,indent=2));return
    if json.loads((HERE/'lock.json').read_text())!=fixed: raise ValueError('Run differs from the frozen study')
    source=json.loads((HERE/'source.json').read_text())
    schema_bytes=(LOCAL/PREFIX/'schema.json').read_bytes()
    assert check(schema_bytes,source['files'][PREFIX+'schema.json'])
    slots=ontology(json.loads(schema_bytes))
    train=load('train',source,slots);test=load('test',source,slots)
    assert set(train.ids).isdisjoint(test.ids)
    canonical_rows=canonical_train_labels(train,slots);maps=encoders(canonical_rows,slots)
    gold=np.array([[m[v] for m,v in zip(maps,row)] for row in canonical_rows],dtype=np.int16)
    train_values=[set(col) for col in zip(*canonical_rows)]
    cache=HERE/'.local'/fixed['designHash'];cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        models,proof=train_and_predict(train,test,gold,maps,cache)
        results=evaluate(test,slots,maps,train_values,models)
    results.update(designHash=fixed['designHash'],trainDialogues=len(train.ids),trainUserTurns=len(train.user),
                   trainMultivaluedSlotTargets=sum(len(v)>1 for r in train.targets for v in r),
                   trainTargetClasses={s:len(v) for s,v in zip(slots,train_values)},fittedWeightHashes=proof)
    save(HERE/'results.json',results)


if __name__=='__main__':
    main()
