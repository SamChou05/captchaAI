"""Run stateless native field-value inference on explicitly assigned rental controls."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model


class AssignedWorker(model.FormWorker):
    def choose(self, prompts, counts, temperature):
        # FormWorker.infer otherwise generates a field-choice decision. Every
        # example here has exactly one field already assigned by the scheduler.
        if all(system == model.FORM_INSTRUCTION for system, _ in prompts):
            if not all(n == 2 for n in counts):
                raise ValueError('An assigned example must have exactly one field and Submit')
            return [0] * len(prompts)
        if not all(system == model.CHOICE_INSTRUCTION for system, _ in prompts):
            raise ValueError('Unexpected model choice context')
        return super().choose(prompts, counts, temperature)


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def generate(worker, jobs):
    examples = []
    records = []
    for job in jobs:
        if set(job) != {'jobId', 'goal', 'fields'} or not 1 <= len(job['fields']) <= 2:
            raise ValueError('Unexpected worker payload')
        narrative_tokens = len(worker.tokenizer.encode(job['goal'], add_special_tokens=False))
        records.append({'jobId': job['jobId'], 'narrativeTokens': narrative_tokens, 'outputs': []})
        for field in job['fields']:
            # Each original value prompt sees only this narrative, one named
            # field and its own visible options. No generated answer is reused.
            example = {'goal': job['goal'], 'observation': {'fields': [field]}, 'history': []}
            examples.append(example)
            prompt = worker.prompt_tokens(model.value_prompt(example, field))
            records[-1]['outputs'].append({'field': field['name'], 'promptTokens': len(prompt),
                                            'promptTokensSha256': fingerprint(prompt)})
    start = monotonic()
    result = worker.infer({'adapter': 'base', 'seed': 413, 'temperature': 0, 'examples': examples})
    duration = monotonic() - start
    out = [o for r in records for o in r['outputs']]
    if len(result['actions']) != len(out):
        raise ValueError('Incomplete assigned batch')
    for target, answer in zip(out, result['actions']):
        if target['field'] != answer['field'] or not isinstance(answer['value'], str):
            raise ValueError('Wrong field or non-string value')
        target['value'] = answer['value']
    return {'jobs': records, 'generationSeconds': duration}


def write(file, obj):
    temp = file.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False) + '\n')
    temp.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    jobs = json.loads((args.directory / 'jobs.json').read_text())
    if len(jobs) != 230 or len({j['jobId'] for j in jobs}) != len(jobs):
        raise ValueError('Expected the complete 23-applicant dispatch')
    replies = []
    worker = metadata = None
    out = args.directory / 'worker-batches'
    out.mkdir(exist_ok=True)
    # Batches are fixed by dispatch position, including after an interruption.
    # Three assignments yield at most six independent prompts per GPU batch.
    for start in range(0, len(jobs), 3):
        batch = jobs[start:start+3]
        digest = fingerprint(batch)
        file = out / f'{start:03d}.json'
        if file.exists():
            reply = json.loads(file.read_text())
        else:
            if worker is None:
                worker = AssignedWorker(args.directory / 'unused-adapters', 'teacher')
                metadata = worker.dispatch({'op':'ping'})
            reply = {'batch':start, 'inputSha256':digest, 'model':metadata, **generate(worker,batch)}
            write(file, reply)
        if reply['batch'] != start or reply['inputSha256'] != digest:
            raise ValueError('Cached worker payload differs')
        if metadata is None:
            metadata = reply['model']
        if reply['model'] != metadata or [r['jobId'] for r in reply['jobs']] != [j['jobId'] for j in batch]:
            raise ValueError('Cached collector or assignment order differs')
        replies.append(reply)
        if start % 30 == 0 or start+3 >= len(jobs):
            print(f'Assigned value generation {min(start+3,len(jobs))}/{len(jobs)} jobs',file=sys.stderr,flush=True)
    write(args.directory / 'outputs.json', {'model': metadata, 'batches': replies})


if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        main()
