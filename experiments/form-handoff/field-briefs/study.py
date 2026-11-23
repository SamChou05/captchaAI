"""Learn extractive field-pair briefs from training applicants, then score frozen held-out routes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'
import numpy as np
import sklearn
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from evidence import Document, FIELDS, OPTIONS, evidence, merge, oracle, supports

HERE=Path(__file__).resolve().parent
FORM=HERE.parent
sys.path.insert(0,str(FORM))
from narrative_coverage import REVISION,BLOBS,pinned_text

BUDGETS=(10,20,30,50)
JOBS=tuple(tuple(range(i,min(i+2,len(FIELDS)))) for i in range(0,len(FIELDS),2))
METHODS=('lead','selector','oracle','full')
HASHER=FeatureHasher(n_features=8192,input_type='dict',alternate_sign=False)


def digest(b):return sha256(b).hexdigest()


def lock():
    previous=json.loads((FORM/'design.json').read_text()); shared=json.loads((FORM/'results/qwen-pruned/design.json').read_text())
    assigned=json.loads((FORM/'assigned-fields/design.json').read_text())
    assert previous['designHash']==shared['originalHash']=='06b452c018a75fcd' and assigned['designHash']=='3efb562e6fb5fdf7'
    assert assigned['design']['train']==previous['design']['split']['train']
    sources={k:digest((FORM/k).read_bytes()) for k in ('field-briefs/design.md','field-briefs/evidence.py','field-briefs/study.py',
        'narrative_coverage.py','grade.py','design.json','assigned-fields/design.json','followup-cases.cjs','results/qwen-pruned/design.json')}
    design={'originalStudy':shared['originalHash'],'assignedStudy':assigned['designHash'],'revision':REVISION,'blobs':BLOBS,
        'train':previous['design']['split']['train'],'publicHeldOut':previous['design']['split']['test'],'syntheticHeldOut':shared['cohort'],
        'budgets':list(BUDGETS),'sourceHashes':sources,'fields':list(FIELDS),'positionBins':10,'contextRadius':5,
        'model':'L2 logistic regression, balanced class weights, C=1, seed=7, liblinear, 1000 iterations',
        'featureHashSize':8192,'numpy':np.__version__,'sklearn':sklearn.__version__}
    assert np.__version__=='2.2.6' and sklearn.__version__=='1.6.1'
    return {'designHash':digest(json.dumps(design,sort_keys=True,separators=(',',':')).encode())[:16],'design':design}


def load_cases(design):
    root=FORM/'.local/formfactory'/REVISION/'data'
    answers=json.loads(pinned_text(root,'data1/real_estate_rental_applications.json'))
    texts=re.split(r'^(\d+)\.\s+',pinned_text(root,'data2/real_estate_rental_applications.txt'),flags=re.MULTILINE)
    assert list(map(int,texts[1::2]))==list(range(1,len(answers)+1))
    views={i:Document(texts[2*i].strip()) for i in design['train']+design['publicHeldOut']}
    refs={i:answers[i-1] for i in views}
    # Use the released fictional records without changing the model experiment.
    src="""const m=require('./followup-cases.cjs'), r=m.getFollowupReferences();
      const st=require('./results/qwen-pruned/design.json').cohort;
      const hash=s=>require('node:crypto').createHash('sha256').update(s).digest('hex');
      const cs=m.getFollowupCases().filter(c=>c.id>=1001);
      for(const c of cs){const d=st.find(d=>d.caseId===c.id);
        if(hash(c.document)!==d.documentHash||hash(JSON.stringify(r.get(c.id)))!==d.referenceHash)throw Error('Cohort mismatch');}
      console.log(JSON.stringify(cs.map(c=>[c.id,c.document,r.get(c.id),c.template])));"""
    synth=json.loads(subprocess.check_output(['node','-e',src],cwd=FORM))
    templates={}
    for i,doc,gold,layout in synth:
        assert i not in views
        views[i]=Document(doc);refs[i]=gold;templates[i]=layout
    assert set(templates)=={c['caseId'] for c in design['syntheticHeldOut']}
    assert set(design['train']).isdisjoint(design['publicHeldOut'])
    for r in refs.values():assert set(r)==set(FIELDS)
    return views,refs,templates


def shape(word):
    key=re.sub(r'[A-Z]','A',word);key=re.sub(r'[a-z]','a',key);key=re.sub(r'[0-9]','0',key)
    return re.sub(r'(.)\1+',r'\1',key)[:18]


def features(doc):
    cleaned=[w.casefold().strip('.,;:\"()!?[]') for w in doc.words]
    rows=[]
    for i,word in enumerate(doc.words):
        feat={f'position={min(9,i*10//len(doc.words))}':1,'shape='+shape(word):1}
        for offset in range(-5,6):
            j=i+offset
            if 0<=j<len(doc.words):
                feat[f'{offset}/word='+cleaned[j]]=1
                feat[f'{offset}/shape='+shape(doc.words[j])]=1
        rows.append(feat)
    return rows


def fit(train,views,refs):
    feats=[];labels=[[] for _ in FIELDS];anchors=[0]*len(FIELDS)
    for i in train:
        doc=views[i];feats.extend(features(doc))
        for f,name in enumerate(FIELDS):
            gold=evidence(doc,f,refs[i][name])
            tagged={(a+b-1)//2 for a,b in gold.ranges}
            anchors[f]+=len(tagged)
            labels[f].extend(int(t in tagged) for t in range(len(doc.words)))
    x=HASHER.transform(feats);models=[]
    for y in labels:
        if len(set(y))<2: models.append(None);continue
        clf=LogisticRegression(solver='liblinear',C=1,class_weight='balanced',random_state=7,max_iter=1000)
        clf.fit(x,y);models.append(clf)
    return models,dict(zip(FIELDS,anchors))


def choose(scores,requested,budget):
    n=scores.shape[0];each=min(n,budget//len(requested))
    excerpts=[]
    for f in requested:
        # Convolution sums each eligible contiguous window. argmax prefers
        # the earliest exact tie; overlapping selections share source words.
        sums=np.convolve(scores[:,f],np.ones(each),mode='valid')
        start=int(np.argmax(sums));excerpts.append((start,start+each))
    return merge(excerpts)


def route(models,doc):
    x=HASHER.transform(features(doc))
    scores=np.column_stack([np.ones(len(doc.words)) if m is None else m.predict_proba(x)[:,1] for m in models])
    return {(pair,b):choose(scores,fs,b) for pair,fs in enumerate(JOBS) for b in BUDGETS}


def distribution(seq):
    arr=np.asarray(seq)
    return {'n':len(seq),'min':int(arr.min()),'mean':float(arr.mean()),'median':float(np.median(arr)),
            'p90NearestRank':int(np.sort(arr)[int(np.ceil(.9*len(arr)))-1]),'max':int(arr.max())}


def clustered(differences):
    d=np.asarray(differences,dtype=float);rng=np.random.default_rng(71203)
    boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
    return {'difference':float(d.mean()),'pairedApplicantPercentile95':np.quantile(boot,[.025,.975]).tolist()}


def evaluate(ids,views,refs,routes):
    all_stats={}; source_counts=defaultdict(Counter); full_by_case={}
    for b in BUDGETS:
        records={m:[] for m in METHODS}
        for i in ids:
            doc=views[i]
            cases=[evidence(doc,f,refs[i][s]) for f,s in enumerate(FIELDS)]
            if b==BUDGETS[0]:
                for f,e in enumerate(cases):
                    ctr=source_counts[FIELDS[f]]
                    ctr['references']+=1;ctr[e.status]+=1
                    ctr['anyFlaggedLookalike']+=bool(e.flagged)
                    ctr['multipleEligibleOccurrences']+=e.eligible_anchors>1
            for pair,fs in enumerate(JOBS):
                ev=[cases[f] for f in fs]
                chosen={'lead':[(0,min(b,len(doc.words)))],'selector':routes[i][pair,b],
                        'oracle':oracle(ev,b),'full':[(0,len(doc.words))]}
                overhead=sum(len(FIELDS[f].split())+sum(len(o.split()) for o in OPTIONS.get(f,())) for f in fs)
                for method,ranges in chosen.items():
                    words=sum(t-s for s,t in ranges)
                    if method!='full':assert len(ranges)<=2 and words<=b
                    hits=[supports(e,ranges) for e in ev]
                    records[method].append((i,pair,fs,hits,words,overhead))
                full_by_case[i,pair]=all(records['full'][-1][3])
                assert sum(records['oracle'][-1][3])>=sum(records['selector'][-1][3])
                assert sum(records['oracle'][-1][3])>=sum(records['lead'][-1][3])
        per_method={}
        for name,raw in records.items():
            pairs=[r for r in raw if len(r[2])==2]
            sing=[r for r in raw if len(r[2])==1]
            available=[r for r in pairs if full_by_case[r[0],r[1]]]
            paired_full=sum(all(r[3]) for r in pairs)
            byfield=Counter();bypair=defaultdict(Counter)
            for _,pair,fs,hits,_,_ in raw:
                bypair[pair]['jobs']+=1;bypair[pair]['allRequestedPresent']+=all(hits)
                for f,hit in zip(fs,hits):byfield[FIELDS[f]]+=hit
            per_method[name]={'twoFieldJobs':len(pairs),'bothPresent':paired_full,'bothFraction':paired_full/len(pairs),
                'bothAvailableInFull':len(available),'bothFractionWhenAvailableInFull':paired_full/len(available) if available else None,
                'singleFieldJobs':len(sing),'singletonPresent':sum(r[3][0] for r in sing),'allRequestedFieldValues':sum(len(r[3]) for r in raw),
                'presentFieldValues':sum(sum(r[3]) for r in raw),'sourceWordsPerJob':distribution([r[4] for r in raw]),
                'labelAndOptionWordsPerJob':distribution([r[5] for r in raw]),'visibleWordsPerJob':distribution([r[4]+r[5] for r in raw]),
                'fieldHits':dict(byfield),'pairResults':[{'labels':[FIELDS[f] for f in fs],**bypair[p]} for p,fs in enumerate(JOBS)]}
        s={'methods':per_method}
        if b==30:
            per={m:{i:sum(all(r[3]) for r in recs if r[0]==i and len(r[2])==2)/9 for i in ids} for m,recs in records.items()}
            s['pairedApplicants']={a+'Minus'+z.title():clustered([per[a][i]-per[z][i] for i in ids])
                                     for a,z in [('selector','lead'),('oracle','selector')]}
        all_stats[str(b)]=s
    return {'applicants':len(ids),'sourceCoverageByField':dict(source_counts),'results':all_stats}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['lock','run']);args=parser.parse_args()
    fixed=lock()
    if args.action=='lock':print(json.dumps(fixed,indent=2));return
    assert json.loads((HERE/'lock.json').read_text())==fixed
    d=fixed['design'];views,refs,templates=load_cases(d)
    with threadpool_limits(limits=1):
        models,anchors=fit(d['train'],views,refs)
        hold=d['publicHeldOut']+sorted(templates)
        # Complete all held-out routes with source text alone before scoring any.
        routes={i:route(models,views[i]) for i in hold}
        output={'designHash':fixed['designHash'],'trainingApplicants':len(d['train']),'trainingAnchorWords':anchors,
                'publicHeldOut':evaluate(d['publicHeldOut'],views,refs,routes),
                'syntheticHeldOut':evaluate(sorted(templates),views,refs,routes),'syntheticLayoutAt30':{}}
        for layout in sorted(set(templates.values())):
            ids=[i for i in templates if templates[i]==layout]
            g=evaluate(ids,views,refs,routes)['results']['30']['methods']
            output['syntheticLayoutAt30'][layout]={m:{k:v for k,v in r.items() if k in ('twoFieldJobs','bothPresent','bothFraction','sourceWordsPerJob')}
                                                   for m,r in g.items()}
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
