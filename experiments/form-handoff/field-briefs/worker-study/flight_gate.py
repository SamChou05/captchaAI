"""Optional local queue for running brief workers after a specific flight replication."""
import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FORM = HERE.parents[1]
FLIGHT = FORM.parent / 'flight-handoff'
FLIGHT_RUNNER = FLIGHT / 'multi-collection/run.cjs'
FLIGHT_RELATIVE = 'experiments/flight-handoff/multi-collection/run.cjs'
LOCAL = FORM / '.local/brief-worker-queue'
RELEASE = FLIGHT / 'results/qwen-flight-multi-collection'


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write_json(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(file.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(file)


def process_info(pid):
    if pid <= 0:
        raise ValueError('Expected a positive process ID')
    # Capture start time to distinguish the original process from a reused PID.
    ps = subprocess.run(['ps', '-p', str(pid), '-o', 'lstart=', '-o', 'command='],
                        capture_output=True, text=True, check=False, env={**os.environ, 'LC_ALL':'C'})
    if ps.returncode == 1 and not ps.stdout.strip():
        return None
    ps.check_returncode()
    fields = ps.stdout.strip().split(None, 5)
    if len(fields) != 6:
        raise RuntimeError('Unable to identify the flight process')
    return {'pid':pid, 'started':' '.join(fields[:5]), 'command':fields[5]}


def flight_process(info):
    if not info:
        return False
    executable, separator, args = info['command'].partition(' ')
    if not separator or Path(executable).name != 'node':
        return False
    # These are the project-root and absolute invocations of the flight runner.
    return args.strip() in (FLIGHT_RELATIVE+' --run', str(FLIGHT_RUNNER)+' --run')


def wait_for_release(identity, pause=time.sleep):
    while process_info(identity['pid']) == identity or not all(
            (RELEASE / f).is_file() for f in ('summary.json', 'scores.jsonl.gz')):
        pause(30)


def verify_release():
    verifier = FLIGHT / 'multi-collection/verify.py'
    verifier_sha = digest(verifier)
    report = json.loads(subprocess.check_output([sys.executable, str(verifier), '--release', str(RELEASE)]))
    if report.get('verified') is not True or (report.get('policies'), report.get('episodes')) != (25,16025):
        raise RuntimeError('Unexpected replication completeness')
    if (report['publicScoreFileSha256'] != digest(RELEASE/'scores.jsonl.gz') or
        report['summarySha256'] != digest(RELEASE/'summary.json') or digest(verifier) != verifier_sha):
        raise RuntimeError('Flight verification input changed')
    return {**report, 'verifierSha256':verifier_sha, 'flightLockSha256':digest(FLIGHT/'multi-collection/design.lock.json')}


def run_queue(pid):
    lock = json.loads((HERE/'lock.json').read_text())
    identity_file = LOCAL/f'flight-process-{pid}.json'
    live = process_info(pid)
    if flight_process(live):
        identity = live
        write_json(identity_file,identity)
    elif identity_file.is_file():
        identity = json.loads(identity_file.read_text())
        if identity.get('pid') != pid or not flight_process(identity) or live == identity:
            raise RuntimeError('Stored flight identity is invalid')
    else:
        raise RuntimeError('The supplied PID must identify the live flight replication on first attachment')
    print(f"Waiting for flight PID {pid} ({identity['command']}, started {identity['started']}) "
          f"and its verified release for brief study {lock['hash']}",flush=True)
    wait_for_release(identity)
    receipt = {'briefStudyHash':lock['hash'], 'flightProcess':identity, 'verifiedAt':now(),
               'flight':verify_release()}
    write_json(LOCAL/'verified-flight.json',receipt)
    subprocess.run(['node',str(HERE/'run.cjs'),'--run'],check=True)
    result = HERE/'results/summary.json'
    if json.loads(result.read_text()).get('hash') != lock['hash']:
        raise RuntimeError('Cannot attach a queue receipt to a different brief study')
    # Operational metadata is separate from the byte-identical scientific export.
    command = identity['command']
    public = {**receipt, 'flightProcess':{'pid':pid, 'started':identity['started'],
              'entryPoint':FLIGHT_RELATIVE+' --run'}, 'briefSummarySha256':digest(result), 'completedAt':now()}
    write_json(HERE/'results/coordination.json',public)
    print(f"Brief worker export complete after {command}",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wait-pid',required=True,type=int,help='PID of the live timed flight replication')
    args = ap.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'worker-queue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_queue(args.wait_pid)


if __name__ == '__main__':main()
