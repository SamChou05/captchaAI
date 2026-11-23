"""Boundaries between an external publisher, a visitor and the private studio."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from wsgiref.util import setup_testing_defaults

if __package__:
    from .service import App
else:
    from service import App

ORIGIN = 'http://127.0.0.1:8796'
PARTNER = 'https://workshop.example'
ADMIN = 'private-test-credential-at-least-24'


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = App(Path(tmp.name), ORIGIN, ADMIN)

    def call(self, path, body=None, *, auth=False, **headers):
        env = {}
        setup_testing_defaults(env)
        env['PATH_INFO'], _, env['QUERY_STRING'] = path.partition('?')
        env.update(HTTP_HOST='127.0.0.1:8796', REMOTE_ADDR='127.0.0.1')
        if auth:
            env['HTTP_AUTHORIZATION'] = 'Bearer ' + ADMIN
        if body is not None:
            payload = json.dumps(body).encode()
            env.update(REQUEST_METHOD='POST', CONTENT_TYPE='application/json',
                       CONTENT_LENGTH=str(len(payload)), HTTP_ORIGIN=ORIGIN)
            env['wsgi.input'] = io.BytesIO(payload)
        env.update(headers)
        response = {}
        def start(status, fields):
            response['status'] = int(status.split()[0])
            response['headers'] = dict(fields)
        response['data'] = b''.join(self.app(env, start))
        return response

    def test_operator_and_publishers(self):
        self.assertEqual(self.call('/api/operator/overview')['status'],401)
        self.assertEqual(self.call('/api/operator/runs',{'title':'x'},auth=True,HTTP_ORIGIN=PARTNER)['status'],403)
        invalid = {'name':'bad','origin':PARTNER+'/path'}
        self.assertEqual(self.call('/api/operator/publishers',invalid,auth=True)['status'],400)
        data = {'name':'Editorial','origin':PARTNER}
        registered = self.call('/api/operator/publishers',data,auth=True)
        self.assertEqual(registered['status'],201)
        partner = json.loads(registered['data'])['id']
        self.assertEqual(self.call('/api/operator/publishers',data,auth=True)['status'],409)
        path = '/widget?publisher='+partner
        self.assertEqual(self.call(path, HTTP_REFERER='https://unrelated.example/')['status'],403)
        page = self.call(path, HTTP_REFERER=PARTNER+'/')
        self.assertEqual(page['status'],200)
        self.assertIn('frame-ancestors '+PARTNER,page['headers']['Content-Security-Policy'])
        ticket = re.search(rb'name="relay-widget-ticket" content="([^"]+)"',page['data'])[1].decode()
        claim = {'publisher':partner,'participant':'test-visitor-one'}
        self.assertEqual(self.call('/api/claim',claim)['status'],403)
        auth = {'HTTP_X_RELAY_WIDGET':ticket}
        assignment = json.loads(self.call('/api/claim',claim,**auth)['data'])['assignment']
        self.assertEqual(self.call('/api/claim',{**claim,'participant':'other-person'},**auth)['status'],403)
        self.assertEqual(self.call('/api/claim',{**claim,'publisher':'demo'},**auth)['status'],403)
        self.assertEqual(self.call('/api/skip',{**claim,'token':assignment['token']},**auth)['status'],200)
        overview = json.loads(self.call('/api/operator/overview',auth=True)['data'])
        self.assertEqual(overview['totals']['offers'],1)
        self.assertEqual(overview['totals']['skips'],1)
        trace = self.call('/api/operator/runs/'+assignment['run_id']+'/trace.json',auth=True)['data']
        for sensitive in (assignment['token'],ticket,claim['participant']):
            self.assertNotIn(sensitive.encode(),trace)

    def test_media_ranges_and_open_work(self):
        src = self.app.manifest['clips'][0]['src']
        result = self.call(src, HTTP_RANGE='bytes=0-7')
        self.assertEqual((result['status'],len(result['data'])),(206,8))
        for invalid in ('bytes=-0','bytes=200-12','bytes=0-2,4-6'):
            self.assertEqual(self.call(src, HTTP_RANGE=invalid)['status'],416)
        self.assertEqual(self.call('/api/operator/runs/'+self.app.overview()['runs'][0]['id']+'/film.mp4',auth=True)['status'],409)
        self.assertEqual(self.call('/demo-poster.jpg')['status'],200)
        self.assertEqual(self.call('/media/../service.py')['status'],404)

    def test_gate_ticket_binds_the_format_and_exposes_only_offered_frames(self):
        visitor = {'publisher':'demo', 'participant':'arcade-player'}
        def ticket(presentation):
            page = self.call('/widget?publisher=demo&presentation='+presentation, HTTP_REFERER=ORIGIN+'/')
            self.assertEqual(page['status'], 200)
            return re.search(rb'name="relay-widget-ticket" content="([^"]+)"', page['data'])[1].decode()

        studio = ticket('studio')
        gate = ticket('gate')
        for wrong in (studio, 'g.'+studio, gate.removeprefix('g.')):
            self.assertEqual(self.call('/api/claim', {**visitor, 'presentation':'gate'},
                                       HTTP_X_RELAY_WIDGET=wrong)['status'], 403)
        result = self.call('/api/claim', visitor, HTTP_X_RELAY_WIDGET=gate)
        job = json.loads(result['data'])['assignment']
        frame = job['input']['gate']['options'][0]['thumbnail']
        image = self.call(frame)
        self.assertEqual((image['status'], image['headers']['Content-Type']), (200, 'image/jpeg'))
        self.assertEqual(image['data'][:2], b'\xff\xd8')
        self.assertEqual(self.call(frame.rsplit('/', 1)[0]+'/3.jpg')['status'], 404)

    def test_solo_invite_boundaries(self):
        rec = json.loads(self.call('/api/operator/solo', {'title':'Control'},auth=True)['data'])
        self.assertIn('/solo#',rec['url'])
        self.assertEqual(self.call('/api/solo/'+rec['invite'])['status'],200)
        for private_path in ('/api/operator/overview','/api/operator/solo/'+rec['id']+'/trace.json'):
            self.assertNotIn(rec['invite'].encode(),self.call(private_path,auth=True)['data'])

    def sandbox_ticket(self):
        page = self.call('/widget?publisher=demo&presentation=gate&sandbox=1', HTTP_REFERER=ORIGIN+'/demo')
        self.assertEqual(page['status'], 200)
        return re.search(rb'name="relay-widget-ticket" content="([^"]+)"', page['data'])[1].decode()

    def test_checkpoint_repeats_are_isolated_persistent_and_inspectable(self):
        initial = self.app.overview()
        participant = {'publisher':'demo', 'participant':'same-browser', 'presentation':'gate'}
        options, task_ids = [], []
        for n in range(10):
            ticket = self.sandbox_ticket()
            self.assertTrue(ticket.startswith('s.'))
            auth = {'HTTP_X_RELAY_WIDGET':ticket}
            def claim():
                return json.loads(self.call('/api/claim', participant, **auth)['data'])['assignment']
            if n == 0:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    attempts = list(pool.map(lambda _: claim(), range(4)))
                job = attempts[0]
                self.assertEqual(attempts, [job]*4)
            else:
                job = claim()
            choice = job['input']['gate']['options'][n % 3]
            if n == 0:
                self.assertEqual(self.call(choice['thumbnail'])['headers']['Content-Type'], 'image/jpeg')
            options.append(job['input']['clip']['id'])
            task_ids.append(job['task_id'])
            data = {**participant, 'token':job['token']}
            events = [{'type':'open','at_ms':0}, {'type':'choose','value':choice['id'],'at_ms':400}]
            route = '/api/skip' if n % 2 else '/api/submit'
            if route == '/api/submit':
                data.update(result=choice['result'], events=events)
            receipt = self.call(route, data, **auth)
            self.assertEqual(receipt['status'], 200)
            self.assertEqual(json.loads(self.call(route, data, **auth)['data']), json.loads(receipt['data']))
            self.assertEqual(claim()['task_id'], job['task_id'])
        self.assertEqual(len(set(task_ids)), 10)
        self.assertEqual(options[:3], [c['id'] for c in self.app.manifest['clips']])
        self.assertEqual(options[3:6], options[:3])
        self.app = App(self.app.data, ORIGIN, ADMIN)
        overview = self.app.overview()
        self.assertEqual(overview['totals'], initial['totals'])
        self.assertEqual(overview['publishers'], initial['publishers'])
        self.assertEqual(overview['runs'], initial['runs'])
        collection, = overview['sandbox_runs']
        self.assertEqual((collection['completed'],collection['total']), (5,10))
        path = '/api/operator/sandbox/'+collection['id']+'/trace.json'
        self.assertEqual(self.call(path)['status'], 401)
        response = self.call(path, auth=True)
        self.assertIn('attachment', response['headers']['Content-Disposition'])
        trace = json.loads(response['data'])
        self.assertEqual(trace['source'], 'sandbox')
        self.assertEqual([t['id'] for t in trace['tasks']], task_ids)
        self.assertEqual([t['status'] for t in trace['tasks']], ['done','skipped']*5)
        self.assertEqual({a['visitor'] for a in trace['attempts']}, {'tester-1'})
        self.assertEqual(trace['attempts'][0]['selected_option_id'], 'beginning')
        for private in (ticket, job['token'], participant['participant']):
            self.assertNotIn(private.encode(), response['data'])
        self.assertEqual(self.call('/api/operator/runs/'+collection['id'], auth=True)['status'], 404)

    def test_test_panels_from_one_browser_can_overlap_and_are_scope_bound(self):
        props = {'publisher':'demo','participant':'same-browser','presentation':'gate'}
        first, second = self.sandbox_ticket(), self.sandbox_ticket()
        def claim(ticket):
            response = self.call('/api/claim', props, HTTP_X_RELAY_WIDGET=ticket)
            return json.loads(response['data'])['assignment']
        with ThreadPoolExecutor(max_workers=2) as pool:
            job1, job2 = pool.map(claim, [first,second])
        self.assertNotEqual(job1['task_id'], job2['task_id'])
        self.assertNotEqual(job1['input']['clip']['id'], job2['input']['clip']['id'])
        skip = {**props,'token':job1['token']}
        self.assertEqual(self.call('/api/skip', skip, HTTP_X_RELAY_WIDGET=second)['status'], 404)
        self.assertEqual(self.call('/api/skip', skip, HTTP_X_RELAY_WIDGET=first)['status'], 200)
        self.assertEqual(self.call('/api/claim', props, HTTP_X_RELAY_WIDGET='g.'+first[2:])['status'], 403)
        self.assertEqual(self.call('/api/claim', props, HTTP_X_RELAY_WIDGET=first, REMOTE_ADDR='198.51.100.10')['status'], 403)
        path = '/widget?publisher=demo&presentation=gate&sandbox=1'
        self.assertEqual(self.call(path, HTTP_REFERER=ORIGIN, HTTP_FORWARDED='for=elsewhere')['status'],403)
        self.assertEqual(self.call(path, HTTP_REFERER='https://elsewhere.example')['status'],403)
        self.assertEqual(self.call(path+'&sandbox=0', HTTP_REFERER=ORIGIN)['status'],400)
        outside = self.app.new_publisher({'name':'Outside','origin':'https://external.example'})
        self.assertEqual(self.call(path.replace('=demo','='+outside['id']),
                                   HTTP_REFERER=outside['origin'])['status'],403)


if __name__ == '__main__':
    unittest.main()
