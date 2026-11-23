"""Run the worker comparison only after the completed timed flight replication."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
FORM=HERE.parents[1]
FLIGHT=FORM.parent/'flight-handoff'
LOCAL=FORM/'.local/brief-worker-queue'
TIMED_PID=19531


def pid_alive(pid):
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True


def ready(pid_exists,summary_exists,scores_exist):
    return not pid_exists and summary_exists and scores_exist


def ensure_gate(wait,verify=True):
    release=FLIGHT/'results/qwen-flight-multi-collection'
    while not ready(pid_alive(TIMED_PID),(release/'summary.json').is_file(),(release/'scores.jsonl.gz').is_file()):
        if not wait:
            raise RuntimeError('The named flight process must have exited and its completed export must exist')
        time.sleep(30)
    if not verify:return None
    report=json.loads(subprocess.check_output([sys.executable,str(FLIGHT/'multi-collection/verify.py'),'--release',str(release)]))
    if not report['verified'] or report['policies']!=25 or report['episodes']!=16025:
        raise RuntimeError('Unexpected replication completeness')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    if args.check:
        print(json.dumps(ensure_gate(False)));return
    with (LOCAL/'worker-queue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=json.loads((HERE/'lock.json').read_text())
        print(f"Waiting for flight PID {TIMED_PID} and its verified release for brief study {lock['hash']}",flush=True)
        ensure_gate(True,verify=False)
        subprocess.run(['node',str(HERE/'run.cjs'),'--run'],check=True)
        print('Brief worker export complete',flush=True)


if __name__=='__main__':main()
