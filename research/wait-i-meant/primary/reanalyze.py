"""Reanalyze the CHI 2025 anonymized release. Python 3 + NumPy, curl."""
import csv
from datetime import datetime
import io
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ('https://raw.githubusercontent.com/RichardHGL/CHI2025_Plan-then-Execute_LLMAgent/'
        '3c478386823d98f4dee93ed6eff86bb1539177e9/data_analysis/')
OPTIONAL = {
    'test-149': {'bank_account_login','check_balance'},
    'test-200': {'search_card','bank_account_login','check_credit_card_bills'},
    'test-388': set(),
    'test-497': {'search_flight'},
    'test-675': {'travel_itinerary_planner'},
    'test-859': {'obtain_user_info','search_service_provider','select_service_provider'},
}
TASKS = list(OPTIONAL)
rng = np.random.default_rng(10826)


def fetch(rel):
    if len(sys.argv)>1:
        return (Path(sys.argv[1])/Path(rel).name).read_text()
    return subprocess.check_output(['curl','-fsSL','--compressed','--retry','2','--max-time','240',
                                    BASE+rel]).decode()


def table(file):
    return csv.DictReader(io.StringIO(fetch('anonymized_data/'+file)))


def matches(call,expected):
    if call['tool_name']!=expected['tool_name']:
        return False
    for k,v in expected['tool_input'].items():
        val=call['tool_input'].get(k)
        if isinstance(v,list):
            if val not in v:
                return False
        elif str(val)!=str(v):
            return False
    return True


def ignored(call):
    if call['tool_name'] in ('Agent Finish','Final Answer'):
        return True
    for k,v in call['tool_input'].items():
        if k!='user_id' and (v=='' or isinstance(v,dict) and 'description' in v):
            return True
    return False


def passed(seq, task, refs):
    # Match the authors' ACC_e: sequential exact match of required fields,
    # allowing task-specific harmless extra calls and ignoring invalid templates.
    idx=0
    for call in seq:
        if idx<len(refs) and matches(call,refs[idx]):
            idx+=1
        elif call['tool_name'] not in OPTIONAL[task] and not ignored(call):
            return False
    return idx==len(refs)


def get_steps(events):
    step=[]
    for ev in events:
        if ev['action_event']=='Next Step':
            if step:yield step
            step=[]
        else:step.append(ev)
    if step:yield step


def executed(events):
    out=[]
    proposed=None
    done=None
    proceed=False
    for event in events:
        kind=event['action_event']
        params=event['action_parameters']
        if kind=='execute_action':
            done=params
        elif kind=='Proceed':
            proceed=True
        elif kind=='action_prediction':
            proposed=params
        elif kind=='Next Step' and done is not None:
            out.append(done)
            done=proposed=None
            proceed=False
    if done is not None:
        out.append(done)
    elif proposed is not None and proceed:
        out.append(proposed)
    return out


def alarm_before_execution(events,refs):
    # On each step, examine its first proposal and first actual decision before execution.
    # Correctness here means matching any required alarm call, independent of call order.
    for step in get_steps(events):
        proposal=None
        for e in step:
            name=e['action_event']
            if name=='action_prediction':
                if proposal is not None:break
                proposal=e['action_parameters']
            if name=='execute_action':break
            if proposal is None or name not in ('Proceed','Specify Action','Feedback before execution'):
                continue
            if proposal['tool_name'] in ('create_alarm','cancel_alarm'):
                valid=any(matches(proposal,x) for x in refs)
                yield ('reference_call' if valid else 'other_call')+'_'+('accept' if name=='Proceed' else 'intervene')
            break


def extract():
    ref={v['task_id']:v['ground_truth'] for v in json.loads(fetch('code/ground_truth.json'))}
    info={r['user_id']:r for r in table('userinfo.csv')}
    groups={u:r['user_group'] for u,r in info.items()}
    confidence={}
    stamps={}
    for r in table('usertask.csv'):
        if r['task_id']!='test-388':continue
        uid=r['user_id']
        stamps[uid,r['answer_type']]=datetime.fromisoformat(r['created_time'])
        if r['answer_type']=='confidence_execution':
            confidence[uid]=r['choice']
    users={u:{} for u in groups}
    alarms=Counter()
    confidence_summary=Counter()
    for r in table('userfeedback.csv'):
        task=r['task_id']
        if task not in TASKS or r['feedback_type']!='action':continue
        user=r['user_id']
        events=json.loads(r['user_feedback'])
        ok=passed(executed(events),task,ref[task])
        users[user][task]=int(ok)
        if task=='test-388' and groups[user].endswith('UE'):
            alarms.update(alarm_before_execution(events,ref[task]))
            certain=confidence[user] in ('confident','somewhat confident')
            confidence_summary[('success' if ok else 'failure')+('_confident' if certain else '_other')]+=1
    assert len(users)==248 and all(set(v)==set(TASKS) for v in users.values())
    summaries={}
    for key in ['all_reviewers','alarm_first_reviewers']:
        panel=[u for u,r in info.items() if groups[u].endswith('UE') and
               (key=='all_reviewers' or r['task_order_str'].split('|')[0]=='test-388')]
        seconds=[(stamps[u,'confidence_execution']-stamps[u,'confidence_planning']).total_seconds()
                 for u in panel]
        assert min(seconds)>0
        summaries[key]=dict(n=len(panel),pass_count=sum(users[u]['test-388'] for u in panel),
                            rating_gap_quartiles_seconds=np.quantile(seconds,[.25,.5,.75]).tolist())
    return {g:np.array([[users[u][t] for t in TASKS] for u in sorted(users) if groups[u]==g])
            for g in sorted(set(groups.values()))},alarms,confidence_summary,summaries


def weights(scores):
    # Review exactly one of six complete tasks. Split tied maxima uniformly.
    best=np.isclose(scores,scores.max(axis=-1,keepdims=True))
    return best/best.sum(axis=-1,keepdims=True)


def run_policy(x,y,n):
    # Estimate auto and reviewed full-sequence success probabilities by task.
    # The oracle user simulator fixes every error, hence ranks tasks by 1-p_auto.
    # The fitted simulator uses actual reviewed outcomes. All assumptions identical
    # except its conditional success if humans are invited to supervise the task.
    idx=np.argsort(rng.random((1000,len(x))),axis=1)
    jdx=np.argsort(rng.random((1000,len(y))),axis=1)
    a=x[idx[:, :n]].mean(1)
    h=y[jdx[:, :n]].mean(1)
    test_a=x[idx[:,n:]].mean(1)
    test_h=y[jdx[:,n:]].mean(1)
    # No other observations from calibration participants enter test.
    rules={'uniform':np.full_like(a,1/6),'perfect_reviewer':weights(1-a),'human_outcomes':weights(h-a)}
    # Author-rated plan quality in the automatic planning arms (Table 3).
    # Added as a post-hoc structural comparator, with privileged quality labels.
    good=np.array([False,False,True,True,True,False])
    rules['perfect_review_good_plan']=weights(np.where(good,1-a,-np.inf))
    res={}
    for name,w in rules.items():
        res[name]=float(np.mean(test_a+(test_h-test_a)*w))
    res['human_minus_perfect_pp']=100*(res['human_outcomes']-res['perfect_reviewer'])
    diff=(rules['human_outcomes']-rules['perfect_reviewer'])*(test_h-test_a)
    res['human_minus_perfect_split_95_range_pp']=np.quantile(100*diff.mean(1),[.025,.975]).tolist()
    return res


def main():
    results,alarms,confidence,time=extract()
    report=dict(tasks=TASKS,arms={g:dict(n=len(v),pass_counts=v.sum(0).tolist(),
                                        mean_success=float(v.mean())) for g,v in results.items()},
                alarm_first_decision_by_reference_match=alarms,
                alarm_post_task_confidence=confidence,alarm_review_timing=time,
                policy={n:run_policy(results['AP-AE'],results['AP-UE'],n) for n in (4,8,16,32)})
    text=json.dumps(report,indent=2)+'\n'
    (ROOT/'results.json').write_text(text)
    print(text)


if __name__=='__main__':
    main()
