"""Publish aggregate and applicant-paired assigned-field results without any applicant text."""

import argparse
from collections import Counter
import gzip
import importlib.util
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FORM = HERE.parent
spec = importlib.util.spec_from_file_location('rental_analysis', FORM / 'analyze-followup.py')
rental = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rental)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def scored(rows, ids):
    assert [r['caseId'] for r in rows] == ids
    results = {}
    for r in rows:
        assert r['fields'] == len(r['fieldScores']) == 19
        assert r['exactFields'] == sum(v['exact'] for v in r['fieldScores'].values())
        native = r['modelSubmitted'] and r['nativeSubmitted']
        assert r['fullSuccess'] == (native and r['exactFields'] == 19)
        results[r['caseId']] = {'fullSuccess': r['fullSuccess'], 'nativeSubmit': native,
                                 'fieldFraction': r['exactFields']/19, 'exactFields': r['exactFields']}
    return results


def full_pair(left, right, ids, fits):
    result = rental.paired_comparison([left[i]['fullSuccess'] for i in ids],[right[i]['fullSuccess'] for i in ids],fits)
    return {'applicants': len(ids), 'controlExact': result['wholeExact'], 'assignedExact': result['relayExact'],
            'assignedOnly':result['relayOnly'], 'controlOnly':result['wholeOnly'], 'difference':result['difference'],
            'simultaneousLower95': result['simultaneousLower95']}


def collection(source, lock, destination):
    d=lock['design']
    ids=d['train']
    raw=read(source/'collection.json')
    assigned=scored(raw['perCase'],ids)
    with gzip.open(FORM/'results/qwen-rental/scores.jsonl.gz','rt') as f:
        old=[json.loads(line) for line in f]
    old_by_arm={arm:scored([r for r in old if r['phase']=='collection' and r['policy']==arm],ids)
                for arm in ('whole','relay')}
    expert=read(FORM/'expert-control/results/teacher.json')
    assert expert['designHash']==d['expertStudy']
    privileged={r['caseId']:{'fullSuccess':r['fullSuccess'],'nativeSubmit':r['nativeSubmitted'],
                'fieldFraction':r['exactFields']/19,'exactFields':r['exactFields']} for r in expert['perApplicant']}
    controls={**old_by_arm,'privilegedExpert':privileged}
    all_arms={**controls,'assigned':assigned}
    cohort={k:{'applicants':len(v),'fullSuccess':sum(r['fullSuccess'] for r in v.values()),
               'nativeSubmits':sum(r['nativeSubmit'] for r in v.values()),
               'exactFields':sum(r['exactFields'] for r in v.values()),'fields':len(v)*19} for k,v in all_arms.items()}
    by_case={r['caseId']:r for r in raw['perCase']}
    assert len(raw['jobs'])==len(ids)*10
    controls_by_case={}
    by_field={}
    by_job=[]
    for j in raw['jobs']:
        case_id,pair=map(int,j['jobId'].split('/'))
        if case_id not in controls_by_case:
            trace=read(source/'collect-assigned'/f'{case_id}.json')
            assert trace['caseId']==case_id
            controls_by_case[case_id]={s['name']:s['label'] for s in trace['schema']}
        expected_controls=list(controls_by_case[case_id])[2*pair:2*pair+2]
        assert [s['field'] for s in j['decisions']]==expected_controls
        for s in j['decisions']:
            c=by_field.setdefault(s['field'],Counter())
            c['outputs']+=1
            c['fullInputPromptTokens']+=s['promptTokens']
            c['blanks']+=s['blank']
            c['nativeRejectedOnAssignedForm']+=not s['accepted']
            c['visibleChangeOnAssignedForm']+=s['changed']
            label=controls_by_case[case_id][s['field']]
            c['exactAfterAssembly']+=by_case[case_id]['fieldScores'][label]['exact']
        by_job.append({k:j[k] for k in ('jobId','documentWords','controlWords','visibleJobWords','narrativeTokens')} |
                      {'assignedFields':expected_controls,'fullInputPromptTokens':sum(s['promptTokens'] for s in j['decisions'])})
    assert sum(c['outputs'] for c in by_field.values())==437
    assert sum(c['exactAfterAssembly'] for c in by_field.values())==cohort['assigned']['exactFields']
    assert sum(j['fullInputPromptTokens'] for j in by_job)==raw['work']['fullValuePromptTokens']
    assert sum(j['visibleJobWords'] for j in by_job)==raw['work']['visibleWordsAcrossAllAssignments']
    comp={}
    for name,baseline in controls.items():
        comp[name]={'fullSuccessAssignedMinusControl':full_pair(baseline,assigned,ids,len(controls)),
                    'meanExactFieldFractionDifference':mean(assigned[i]['fieldFraction']-baseline[i]['fieldFraction'] for i in ids)}
    out={k:raw[k] for k in ('teacher','labelHash','dispatchHash','outputsHash','work','allocation')}
    out.update(designHash=lock['designHash'],collection=cohort,comparedWith=comp,byField=by_field,byJob=by_job,
               perApplicant=[{'caseId':i,**{k:v[i] for k,v in all_arms.items()}} for i in ids])
    write(destination/'collection.json',out)


def downstream(source, lock, destination):
    d=lock['design']
    fresh=read(source/'summary.json')
    assert fresh['designHash']==lock['designHash']
    shared=read(FORM/'.local/followups'/('main-'+d['comparisonStudy'])/'summary.json')
    privileged=read(FORM/'.local/expert-control'/d['expertStudy']/'summary.json')
    assert shared['designHash']==d['comparisonStudy'] and privileged['designHash']==d['expertStudy']
    for results in (fresh,shared,privileged):
        for k in ('model','revision','max_value_tokens'):
            assert results['student'][k]==d['student'][k]
    ids=[c['caseId'] for c in d['cohort']]
    templates={c['caseId']:c['template'] for c in d['cohort']}
    seeds=d['seeds']
    policies={'base':scored(shared['perCaseEvaluation']['base'],ids)}
    names=['assigned-'+str(seed) for seed in seeds]
    for seed,name in zip(seeds,names):
        for arm,run,raw in [('assigned',fresh,fresh['perCase']),('expert',privileged,privileged['perCase']),
                            ('whole',shared,shared['perCaseEvaluation']),('relay',shared,shared['perCaseEvaluation'])]:
            idx=f'{arm}-{seed}'
            assert run['fits'][idx]['seed']==seed and run['fits'][idx]['updates']==d['updatesPerFit']
            policies[idx]=scored(raw[idx],ids)
    comparisons={}
    for arm in ('base','whole','relay','expert'):
        pairs=[('base' if arm=='base' else f'{arm}-{s}',f'assigned-{s}') for s in seeds]
        comparisons[arm]={'fullSuccessBySeed':{s:full_pair(policies[left],policies[right],ids,len(seeds))
                                                for s,(left,right) in zip(seeds,pairs)},
                          'pairedExactFieldFraction':rental.paired_fields(policies,pairs,templates)}
    checked={k:rental.get_cases(source,k,fresh['perCase'][k],templates) for k in names}
    report={'designHash':lock['designHash'],'student':fresh['student'],'fits':fresh['fits'],
            'perAssignedPolicy':{k:rental.pool(list(v.values())) for k,v in checked.items()},
            'allPolicyCompletionAndFields':{k:{'episodes':len(v),'fullSuccess':sum(r['fullSuccess'] for r in v.values()),
                'nativeSubmits':sum(r['nativeSubmit'] for r in v.values()),'exactFields':sum(r['exactFields'] for r in v.values())}
                for k,v in policies.items()},'assignedMinusControl':comparisons}
    write(destination/'summary.json',report)
    lines=[json.dumps({'policy':k,**v[i]},separators=(',',':')) for k,v in checked.items() for i in ids]
    (destination/'scores.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode(),mtime=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-only',action='store_true')
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    lock=read(HERE/'design.json')
    source=FORM/'.local/assigned-fields'/lock['designHash']
    assert read(source/'design.json')==lock['design']
    args.out.mkdir(parents=True,exist_ok=True)
    collection(source,lock,args.out)
    if not args.collection_only:
        downstream(source,lock,args.out)


if __name__=='__main__':
    main()
