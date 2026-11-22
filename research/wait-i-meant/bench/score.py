"""Score archived first decisions and constrained edit selections. Standard library only."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys
import timeit

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from rule import decide
PILOT=ROOT.parent/'pilot'
RAW=ROOT/'raw'
ALL_MODES=('text','screen')
MODELS=('qwen2','gemma4','qwen9')


def lines(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


def choice(token):
    return {'A':'accept','B':'correct','C':'unsure','Wait':'correct'}.get(token.strip(),'invalid')


def final_edit(r):
    return dict(zip('AB',r['options'])).get(r['token'])


def evaluate(cases,key,answers,repairs=None):
    assert set(cases)==set(key)==set(answers)
    grouped=defaultdict(list)
    by_scene=defaultdict(list)
    metrics=Counter(correct=0,false_accept=0,false_wait=0,unsure=0,invalid=0)
    if repairs is not None:
        metrics.update(dict(intended=0,wrong_edit=0,paused=0,direct_menu_intended=0))
    for id,answer in answers.items():
        case=cases[id]
        target=key[id]['intended_edit']
        assert key[id]['answer']==('accept' if target==case['proposal'] else 'correct')
        hit=answer==key[id]['answer']
        if hit:metrics['correct']+=1
        elif answer=='accept':metrics['false_accept']+=1
        elif answer=='correct':metrics['false_wait']+=1
        else:metrics[answer]+=1
        grouped[case['title'],case['proposal']].append(hit)
        by_scene[case['title']].append(hit)
        if repairs is not None:
            repair=repairs[id]
            assert target in repair['options'] and case['proposal'] in repair['options']
            direct=final_edit(repair)
            metrics['direct_menu_intended']+=direct==target
            edit={'accept':case['proposal'],'correct':direct}.get(answer)
            outcome='paused' if edit is None else ('intended' if edit==target else 'wrong_edit')
            metrics[outcome]+=1
    assert len(grouped)==24 and all(len(g)==2 for g in grouped.values())
    return dict(n=len(answers),**metrics,reversal_pairs=sum(all(a) for a in grouped.values()),
                complete_scenes=sum(all(a) for a in by_scene.values()),
                scene_correct={k:sum(v) for k,v in sorted(by_scene.items())})


def score():
    cases={r['id']:r for r in lines(PILOT/'blind/questions.jsonl')}
    with (PILOT/'key.csv').open() as f:
        key={r['id']:r for r in csv.DictReader(f)}
    assert len(cases)==48
    forms=json.loads((PILOT/'content.js').read_text().split('=',1)[1].strip().rstrip(';'))['forms']
    result={}
    for model in MODELS:
        rows=lines(RAW/(model+'.jsonl'))
        assert len(rows)==192
        for mode in ALL_MODES:
            review={r['id']:r for r in rows if r['mode']==mode and r['stage']=='review'}
            repair={r['id']:r for r in rows if r['mode']==mode and r['stage']=='repair'}
            answers={i:choice(q['token']) for i,q in review.items()}
            metrics=evaluate(cases,key,answers,repair)
            ms=[r['latency_ms'] for r in review.values()]
            metrics['median_ms']=round(statistics.median(ms),2)
            metrics['p90_ms']=round(statistics.quantiles(ms,n=10,method='inclusive')[8],2)
            metrics['max_ms']=max(ms)
            metrics['correct_within_2400ms']=sum(answers[i]==key[i]['answer'] and q['latency_ms']<=2400
                                                   for i,q in review.items())
            bad=[r['token_probability'] for i,r in review.items() if answers[i]!=key[i]['answer']]
            metrics['median_probability_on_misses']=round(statistics.median(bad),3) if bad else None
            result[model+'_'+mode]=metrics
    all_readers=[]
    for i in range(4):
        rows=lines(RAW/f'reader{i}.jsonl')
        assert [r['id'] for r in rows]==forms[i]
        assert len({cases[r['id']]['title'] for r in rows})==12
        all_readers.extend(rows)
    result['codex_screen']=evaluate(cases,key,{r['id']:r['choice'] for r in all_readers})
    result['codex_screen'].update(confidence_min=min(r['confidence'] for r in all_readers),
                                  confidence_median=statistics.median(r['confidence'] for r in all_readers))
    result['template_rule']=evaluate(cases,key,{i:decide(r) for i,r in cases.items()})
    result['always_accept']=evaluate(cases,key,{i:'accept' for i in cases})
    assert all(r['correct']+r['false_wait']+r['false_accept']+r['unsure']+r['invalid']==48 for r in result.values())
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,r in result.items():
        print(k,{kk:v for kk,v in r.items() if kk not in ('scene_correct','n')})
    times=timeit.repeat(lambda:[decide(r) for r in cases.values()],number=100,repeat=5)
    print('Template rule median run microseconds per case',statistics.median(times)*1e6/(100*48))


if __name__=='__main__':
    score()
