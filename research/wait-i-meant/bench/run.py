"""Run a zero-shot, one-token decision per case on a local llama.cpp instance."""
import argparse
import base64
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parent
BLIND = ROOT.parent / 'pilot' / 'blind'
REVIEW = 'Answer with one letter only. A = Go ahead. B = Wait. C = Unsure.'
REPAIR = ('Which edit did you mean? Choose the draft that satisfies your goal. '
          'Answer with one letter only. A = first edit. B = second edit. C = Leave paused.')


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prompt(case, stage, mode, options, media):
    instructions = (BLIND/'instructions.txt').read_text().strip()
    if stage == 'repair':
        instructions = ('Read your goal and the current details. Treat the details as complete '
                        'and every item outside the proposed edit as untouched.')
    output = REVIEW if stage == 'review' else REPAIR
    if mode == 'screen':
        path = media / ('screens' if stage == 'review' else 'revisions') / (case['id'] + '.png')
        encoded = base64.b64encode(path.read_bytes()).decode()
        return [{'type':'text','text':instructions},
                {'type':'image_url','image_url':{'url':'data:image/png;base64,' + encoded}},
                {'type':'text','text':output}]
    parts = [instructions, case['domain'], case['title'], 'Your goal', case['goal'], case['context']]
    if stage == 'review':
        parts.extend(['Assistant draft', case['proposal']])
    else:
        parts.extend(options)
    parts.append(output)
    return [{'type':'text','text':'\n'.join(parts)}]


def infer(connection, content):
    query = dict(messages=[dict(role='user',content=content)], max_tokens=1, temperature=0,
                 logprobs=True,top_logprobs=12,cache_prompt=False,seed=623)
    body = json.dumps(query).encode()
    start = time.perf_counter()
    connection.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
    response=connection.getresponse()
    reply=response.read()
    latency_ms=(time.perf_counter()-start)*1000
    if response.status != 200:
        raise RuntimeError(reply[:300])
    message=json.loads(reply)
    choice=message['choices'][0]
    logits=choice['logprobs']['content'][0]
    # First-token probabilities from the server over the full vocabulary.
    probs={v['token']:math.exp(v['logprob']) for v in logits['top_logprobs']}
    token=choice['message']['content']
    return dict(request_sha256=hashlib.sha256(body).hexdigest(),token=token,
                token_probability=math.exp(logits['logprob']),
                letter_probabilities={k:probs.get(k) for k in 'ABC'},
                prompt_tokens=message['usage']['prompt_tokens'],
                latency_ms=round(latency_ms,2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--profile',choices=['qwen2','gemma4','qwen9'],required=True)
    parser.add_argument('--media',default=ROOT/'.work',type=Path)
    args=parser.parse_args()
    cases=lines(BLIND/'questions.jsonl')
    options={r['id']:r['options'] for r in lines(args.media/'revision_options.jsonl')}
    conn=http.client.HTTPConnection('127.0.0.1',args.port,timeout=60)
    infer(conn,[dict(type='text',text='Output the single letter A.')])
    jobs=[(q,stage,mode) for q in cases for stage in ['review','repair'] for mode in ['screen','text']]
    random.Random(687).shuffle(jobs)
    raw=ROOT/'raw'
    raw.mkdir(exist_ok=True)
    with (raw/(args.profile+'.jsonl')).open('w') as f:
        for case,stage,mode in jobs:
            trial=case['id']
            content=prompt(case,stage,mode,options[trial],args.media)
            result=infer(conn,content)
            record=dict(id=trial,stage=stage,mode=mode,**result)
            if stage=='repair':
                record['options']=options[trial]
            f.write(json.dumps(record,separators=(',',':'))+'\n')
            f.flush()
    print(args.profile,len(jobs),'completed')


if __name__=='__main__':
    main()
