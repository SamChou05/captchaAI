"""Bounded multi-publisher HTTP exercise. Always starts its own disposable Cutroom database."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import itertools
import json
import os
from pathlib import Path
import re
import secrets
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def run(run_count, clients):
    with closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    secret = secrets.token_urlsafe(32)
    def request(path, body=None, **headers):
        data = None if body is None else json.dumps(body).encode()
        if data is not None:
            headers['Content-Type'] = 'application/json'
        with urlopen(Request(base+path,data=data,headers=headers),timeout=15) as resp:
            raw = resp.read()
            return json.loads(raw) if resp.headers.get_content_type() == 'application/json' else raw
    auth = {'Authorization':'Bearer '+secret}
    with TemporaryDirectory(prefix='cutroom-traffic-') as temp:
        env = {**os.environ,'RELAY_PUBLIC_ORIGIN':base,'RELAY_ADMIN_TOKEN':secret,'RELAY_SEED_RUN':'0',
               'RELAY_LEASE_SECONDS':'300'}
        process = subprocess.Popen([sys.executable,str(ROOT/'service.py'),'--port',str(port),'--data-dir',temp],
                                   env=env,stdout=subprocess.DEVNULL)
        try:
            for _ in range(120):
                try:
                    request('/healthz')
                    break
                except OSError:
                    time.sleep(.05)
            publishers = [request('/api/operator/publishers',{'name':f'Test {n}','origin':f'https://test-{n}.example'},**auth)
                          for n in range(3)]
            for i in range(run_count):
                request('/api/operator/runs',{'title':f'Isolated test {i+1}'},**auth)
            overview = request('/api/operator/overview',**auth)
            expected = sum(r['total'] for r in overview['runs'])
            clock = time.monotonic()
            ids = itertools.count()
            def visit(_):
                i = next(ids)
                pub = publishers[i % len(publishers)]
                page = request('/widget?publisher='+pub['id'],Referer=pub['origin']+'/')
                grant = re.search(rb'name="relay-widget-ticket" content="([^"]+)"',page)[1].decode()
                headers = {'X-Relay-Widget':grant,'Origin':base}
                pid = {'participant':secrets.token_hex(12),'publisher':pub['id']}
                start = time.monotonic()
                a = request('/api/claim',pid,**headers)['assignment']
                latency = (time.monotonic()-start)*1000
                if a:
                    state = a['input']
                    if a['kind']=='trim':
                        result = {'in_ms':0,'out_ms':1000}
                    elif a['kind']=='compare':
                        result = {'candidate_id':state['candidates'][0]['id']}
                    elif a['kind']=='sequence':
                        result = {'order':[c['id'] for c in state['clips']]}
                    else:
                        result = {'decision':'approve','note':''}
                    request('/api/submit',{**pid,'token':a['token'],'result':result,
                                           'events':[{'type':'submit','at_ms':0}]},**headers)
                return a is not None, latency
            accepted, latencies = 0, []
            with ThreadPoolExecutor(max_workers=clients) as pool:
                while accepted < expected and time.monotonic()-clock < 120:
                    batch = list(pool.map(visit, range(min(clients, expected-accepted))))
                    accepted += sum(done for done,_ in batch)
                    latencies.extend(lat for _,lat in batch)
            totals = request('/api/operator/overview',**auth)['totals']
            assert totals['completed_runs'] == run_count and totals['submissions'] == accepted == expected
            assert totals['active_leases'] == 0
            return {'complete_runs':run_count, 'workers':clients, 'accepted':accepted,'widget_loads':totals['offers'],
                    'elapsed_s':round(time.monotonic()-clock,2),
                    'claim_p95_ms':round(statistics.quantiles(latencies,n=100,method='inclusive')[94],1)}
        finally:
            process.terminate()
            process.wait(timeout=8)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=int,default=20,choices=range(1,101),metavar='1..100')
    p.add_argument('--clients',type=int,default=8,choices=range(1,33),metavar='1..32')
    args = p.parse_args()
    print(json.dumps(run(args.runs,args.clients),indent=2))
