"""CPU-only audit of matched batch payloads, exact prompt tokens, displays, native grades and intervals."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FORM = HERE.parents[2]
sys.path.insert(0, str(FORM))
import model
from mlx_lm.utils import load_tokenizer


def read(p):
    return json.loads(p.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def canonical(o, sorted_keys=False):
    return json.dumps(o,ensure_ascii=False,separators=(',',':'),sort_keys=sorted_keys).encode()


def confidence(deltas):
    rng=random.Random(19031)
    n=len(deltas)
    draws=sorted(sum(deltas[int(rng.random()*n)] for _ in range(n))/(9*n) for _ in range(10_000))
    def q(i):
        x=(len(draws)-1)*i
        return draws[math.floor(x)]*(1-(x%1))+draws[math.ceil(x)]*(x%1)
    return [q(.025),q(.975)]


def supported_cell(s,c):
    return ('supported' if s else 'unsupported')+('Correct' if c else 'Wrong')


def main():
    lock=read(HERE.parent/'lock.json')
    raw=FORM/'.local/brief-worker-study'/lock['hash']
    summary=read(HERE/'summary.json')
    assert summary['hash']==lock['hash']
    jobs=read(raw/'jobs.json')['jobs']
    routed=read(raw/'routes.json')
    assert digest(canonical(jobs))==lock['jobsSha256']
    assert digest(canonical(routed))==lock['routesSha256']
    by_id={r['caseId']:r for r in routed}
    assert len(by_id)==47
    grades=read(raw/'grades.json')
    scored={c['caseId']:c for c in grades}
    assert set(scored)==set(by_id)
    path=FORM/'../flight-handoff/.local/language-models'/lock['teacher']['revision']
    tokenizer=load_tokenizer(path,eos_token_ids=read(path/'config.json').get('eos_token_id'))
    costs={arm:Counter() for arm in ('brief','full')}
    counts={arm:Counter() for arm in ('brief','full')}
    all_outputs=read(raw/'outputs.json')['batches']
    assert len(all_outputs)==314
    n_fields=0
    for seq,batch in enumerate(all_outputs):
        index=seq//2
        arm=('full','brief')[(seq%2+index%2)%2]
        assert (batch['arm'],batch['batch'])==(arm,index)
        assert read(raw/'worker-batches'/f'{index:03}-{arm}.json')==batch
        assert batch['lock']==lock['hash']
        for k in ('model','revision','max_value_tokens'):assert batch['teacher'][k]==lock['teacher'][k]
        expected=jobs[arm][3*index:3*index+3]
        assert digest(canonical(expected,True))==batch['inputSha256']
        for inp,out in zip(expected,batch['jobs'],strict=True):
            assert out['jobId']==inp['jobId']
            i,pair=map(int,inp['jobId'].split('/'))
            c=by_id[i];g=scored[i]['arms'][arm]
            doc=c['document']
            tokens=list(re.finditer(r'\S+',doc))
            if arm=='brief':
                ranges=c['assignments'][pair]['ranges']
                parts=[doc[tokens[a].start():tokens[b-1].end()] for a,b in ranges]
                expected_panel='\n\n…\n\n'.join(parts)
                source=sum(b-a for a,b in ranges)
            else:
                expected_panel=doc
                source=len(tokens)
            assert inp['goal']==expected_panel
            overhead=sum(len(f['label'].split())+sum(len(o.split()) for o in f['options']) for f in inp['fields'])
            assert g['sourceWords'][pair]==source and g['visibleWords'][pair]==len(expected_panel.split())+overhead
            assert len(tokenizer.encode(expected_panel,add_special_tokens=False))==out['narrativeTokens']
            for field,prediction in zip(inp['fields'],out['outputs'],strict=True):
                assert prediction['field']==field['name']
                context={'goal':expected_panel,'observation':{'fields':[field]},'history':[]}
                msgs=model.value_prompt(context,field)
                ids=model.FormWorker.prompt_tokens(SimpleNamespace(tokenizer=tokenizer),msgs)
                assert len(ids)==prediction['promptTokens']
                assert digest(canonical(ids))==prediction['promptTokensSha256']
                n_fields+=1
                costs[arm][c['cohort']]+=len(ids);counts[arm][c['cohort']]+=1
    assert n_fields==1786
    for arm in costs:
        for cohort,k in costs[arm].items():
            assert summary['inference'][arm]['cohorts'][cohort]=={'prompts':counts[arm][cohort],'promptTokens':k}
    # Reconstruct qualified source evidence against independent graded records.
    cpu=FORM/'../human-action-history/.local/venv/bin/python'
    supports=json.loads(subprocess.check_output([str(cpu),str(HERE.parent/'briefs.py'),'support',str(raw/'routes.json')]))
    for id,c in scored.items():
        for arm in costs:assert c['arms'][arm]['supportByField']==supports[str(id)][arm]
    for cohort,r in summary['cohorts'].items():
        cs=sorted((x for x in grades if x['cohort']==cohort),key=lambda x:x['caseId'])
        deltas=[]
        totals=Counter()
        cells={a:Counter() for a in costs}
        matched=Counter()
        for c in cs:
            flags={}
            for arm in costs:
                data=c['arms'][arm];correct=data['exactByField'];support=data['supportByField']
                assert len(correct)==len(support)==19
                totals[arm,'exact']+=sum(correct)
                totals[arm,'native']+=data['nativeSubmit']
                totals[arm,'complete']+=data['nativeSubmit'] and all(correct)
                flags[arm]=[all(correct[k:k+2]) for k in range(0,18,2)]
                totals[arm,'pairs']+=sum(flags[arm])
                for k,ok in zip(range(0,18,2),flags[arm]):cells[arm][supported_cell(all(support[k:k+2]),ok)]+=1
            deltas.append(sum(flags['brief'])-sum(flags['full']))
            for f,b in zip(flags['full'],flags['brief']):
                matched['bothCorrect' if f and b else 'fullOnly' if f else 'briefOnly' if b else 'neitherCorrect']+=1
        for arm in costs:
            a=r['arms'][arm]
            assert r['primary'][arm+'Correct']==totals[arm,'pairs']
            assert a['exactFields']==totals[arm,'exact']
            assert a['nativeAcceptedExplicitSubmits']==totals[arm,'native']
            assert a['complete']==totals[arm,'complete']
            assert Counter(a['lexicalSupportVsCorrectTwoFieldJobs'])==cells[arm]
        assert Counter(r['primary']['pairedJobOutcomes'])==matched
        assert math.isclose(sum(deltas)/(9*len(cs)),r['primary']['briefMinusFull']['difference'],abs_tol=1e-12)
        assert all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(
            confidence(deltas),r['primary']['briefMinusFull']['pairedApplicantPercentile95'],strict=True))
    native=json.loads(subprocess.check_output(['node',str(HERE/'verify-native.cjs'),str(raw)]))
    assert native=={'nativeEpisodes':94,'verifiedEdits':1786}
    receipt=HERE/'coordination.json'
    if receipt.exists():
        coordination=read(receipt)
        assert coordination['briefStudyHash']==lock['hash']
        assert coordination['briefSummarySha256']==digest((HERE/'summary.json').read_bytes())
        assert coordination['flight']['verified']
    print(json.dumps({'verified':True,'sourceWordsAndDisplays':940,'batches':314,'tokenizedFieldPrompts':n_fields,
                      **native,'summarySha256':digest((HERE/'summary.json').read_bytes())}))


if __name__=='__main__':main()
