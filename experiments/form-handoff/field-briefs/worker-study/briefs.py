"""Rebuild published ranges for dispatch, and score answer support only after inference."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import study
from evidence import Document, FIELDS, evidence, supports


def load_sources(design):
    data = study.FORM/'.local/formfactory'/study.REVISION/'data'
    raw = study.pinned_text(data,'data2/real_estate_rental_applications.txt')
    chunks = re.split(r'^(\d+)\.\s+',raw,flags=re.MULTILINE)
    assert list(map(int,chunks[1::2])) == list(range(1,51))
    ids = design['train'] + design['publicHeldOut']
    docs = {i:Document(chunks[2*i].strip()) for i in ids}
    payload = "console.log(JSON.stringify(require('./followup-cases.cjs').getFollowupCases().filter(c=>c.id>=1001)))"
    synthetic = json.loads(subprocess.check_output(['node','-e',payload],cwd=study.FORM))
    templates = {}
    for case, frozen in zip(synthetic,design['syntheticHeldOut'],strict=True):
        i = case['id']
        assert i == frozen['caseId'] and i not in docs
        assert study.digest(case['document'].encode()) == frozen['documentHash']
        docs[i] = Document(case['document'])
        templates[i] = case['template']
    # The upstream JSON serializes every reference in one file. Only training
    # entries cross this loader boundary for the unchanged selector fit.
    source = json.loads(study.pinned_text(data,'data1/real_estate_rental_applications.json'))
    train_refs = {i:source[i-1] for i in design['train']}
    return docs,train_refs,templates


def display(doc,ranges):
    return '\n\n…\n\n'.join(doc.text[doc.starts[a]:doc.ends[b-1]] for a,b in ranges)


def choose_briefs(design):
    docs,train_refs,templates = load_sources(design)
    with study.threadpool_limits(limits=1):
        models,anchors = study.fit(design['train'],docs,train_refs)
        assert anchors == json.loads((HERE.parent/'results.json').read_text())['trainingAnchorWords']
        out = []
        for i in [*design['publicHeldOut'], *templates]:
            doc = docs[i]
            routes = study.route(models,doc)
            assignments=[]
            for pair in range(10):
                ranges=routes[pair,30]
                count=sum(b-a for a,b in ranges)
                text=display(doc,ranges)
                assert 1 <= len(ranges) <= 2 and count <= 30
                assert len(text.split()) == count+len(ranges)-1
                assignments.append({'ranges':ranges,'sourceWords':count,'text':text})
            out.append({'caseId':i,'cohort':'synthetic' if i in templates else 'public','template':templates.get(i),
                        'document':doc.text,'assignments':assignments})
    return out


def measure_support(design,routed):
    docs,refs,_ = study.load_cases(design)
    old = json.loads((HERE.parent/'results.json').read_text())
    answer={}
    for c in routed:
        i=c['caseId'];doc=docs[i]
        assert c['document']==doc.text
        halves={'full':[],'brief':[]}
        for pair,fs in enumerate(study.JOBS):
            rs=c['assignments'][pair]['ranges']
            assert display(doc,rs)==c['assignments'][pair]['text']
            for f in fs:
                e=evidence(doc,f,refs[i][FIELDS[f]])
                halves['full'].append(supports(e,[(0,len(doc.words))]))
                halves['brief'].append(supports(e,rs))
        answer[i]=halves
    for cohort,key in [('public','publicHeldOut'),('synthetic','syntheticHeldOut')]:
        for arm,src in [('brief','selector'),('full','full')]:
            cs=[answer[c['caseId']][arm] for c in routed if c['cohort']==cohort]
            expected=old[key]['results']['30']['methods'][src]
            assert [sum(x[i] for x in cs) for i in range(19)]==[expected['fieldHits'][f] for f in FIELDS]
            assert sum(x[i] and x[i+1] for x in cs for i in range(0,18,2))==expected['bothPresent']
    return answer


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation',choices=['route','support'])
    ap.add_argument('route_file',nargs='?',type=Path)
    args=ap.parse_args()
    locked=json.loads((HERE.parent/'lock.json').read_text())
    assert study.lock()==locked and locked['designHash']=='84a149c4c9fcf5fb'
    if args.operation=='route':result=choose_briefs(locked['design'])
    else:result=measure_support(locked['design'],json.loads(args.route_file.read_text()))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
