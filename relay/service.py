"""HTTP transport for Cutroom. Use the threaded runner locally or Gunicorn in production."""
import argparse
from contextlib import closing
import csv
import fcntl
import hashlib
import hmac
from http import HTTPStatus
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import threading
import time
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlsplit
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

if __package__:
    from .engine import DomainError, Engine, require
    from .gate_media import gate_frame
    from .media import MediaError, load_manifest, render_film
    from .sandbox import CheckpointSandbox
    from .solo import Solo
else:
    from engine import DomainError, Engine, require
    from gate_media import gate_frame
    from media import MediaError, load_manifest, render_film
    from sandbox import CheckpointSandbox
    from solo import Solo

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / 'static'
LOCAL_HOSTS = {'localhost', '127.0.0.1', '::1'}
ASSET_NAMES = {'console.js', 'console.css', 'widget.js', 'widget.css', 'embed.js', 'demo.css', 'demo.js',
               'solo.js', 'solo.css', 'gate.css', 'gate.js', 'gate-host.css'}
JSON_LIMIT = 65536
PUBLIC_ID = re.compile(r'[a-zA-Z0-9_-]{1,96}')
PUBLIC_COLUMNS = ('id', 'name', 'origin', 'offers', 'claims', 'submissions', 'skips', 'expired')


def origin(value):
    require(isinstance(value, str) and 0 < len(value) < 512, 'Enter a website origin')
    try:
        u = urlsplit(value)
        host = u.hostname
        port = u.port
    except ValueError as exc:
        raise DomainError('Invalid website origin') from exc
    require(host and (host == '::1' or re.fullmatch(r'[a-z0-9.-]+', host)), 'Invalid website host')
    require(u.username is None and u.password is None and u.path in ('', '/') and not u.query and not u.fragment,
            'Enter the website origin without a path, credentials, or query')
    require(u.scheme == 'https' or u.scheme == 'http' and host in LOCAL_HOSTS,
            'Use HTTPS for publisher websites, or HTTP on localhost')
    authority = '[' + host + ']' if ':' in host else host
    if port is not None and port != (443 if u.scheme == 'https' else 80):
        authority += ':' + str(port)
    return u.scheme + '://' + authority


def json_body(env):
    require(env.get('CONTENT_TYPE', '').split(';')[0].strip() == 'application/json', 'Use application/json', 415)
    try:
        size = int(env.get('CONTENT_LENGTH') or '0')
    except ValueError as exc:
        raise DomainError('Invalid content length') from exc
    require(0 < size <= JSON_LIMIT, 'Missing or oversized request body', 413)
    try:
        body = json.loads(env['wsgi.input'].read(size))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise DomainError('Invalid JSON document') from exc
    require(isinstance(body, dict), 'Expected a JSON object')
    return body


def file_chunks(path, start, length):
    with path.open('rb') as stream:
        stream.seek(start)
        while length:
            data = stream.read(min(length, 128 * 1024))
            if not data:
                break
            yield data
            length -= len(data)


class App:
    def __init__(self, data_dir, public_origin, admin_token=None, manifest_path=None, media_dir=None, seed=True):
        self.data = Path(data_dir).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data / 'cutroom.sqlite3'
        self.public_origin = origin(public_origin)
        self.local = urlsplit(self.public_origin).hostname in LOCAL_HOSTS
        require(self.local or admin_token and len(admin_token) >= 24,
                'Set a RELAY_ADMIN_TOKEN of at least 24 characters for a network deployment')
        self.admin_token = admin_token
        self.media_dir = Path(media_dir or STATIC / 'media').resolve()
        self.manifest = load_manifest(manifest_path or ROOT / 'manifest.json', self.media_dir)
        with (self.data / '.init.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lease_seconds = int(os.environ.get('RELAY_LEASE_SECONDS', '300'))
            self.engine = Engine(self.db_path, self.manifest, lease_seconds)
            self.sandbox = (CheckpointSandbox(self.data / 'checkpoint-tests.sqlite3', self.manifest, lease_seconds)
                            if self.local else None)
            self.solo = Solo(self.db_path, self.manifest)
            with closing(self.db()) as db, db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS publishers (
                        id TEXT PRIMARY KEY, name TEXT NOT NULL, origin TEXT NOT NULL UNIQUE
                    );
                    CREATE TABLE IF NOT EXISTS publisher_offers (
                        publisher TEXT, day TEXT, offers INTEGER NOT NULL, PRIMARY KEY(publisher,day)
                    );
                    CREATE TABLE IF NOT EXISTS http_config (id INTEGER PRIMARY KEY, secret BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS widget_grants (
                        digest TEXT PRIMARY KEY, actor TEXT NOT NULL, ends_at INTEGER NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS grant_expiry ON widget_grants(ends_at);
                """)
                db.execute('INSERT OR IGNORE INTO http_config VALUES(1,?)', (secrets.token_bytes(32),))
                self.secret = db.execute('SELECT secret FROM http_config WHERE id=1').fetchone()[0]
                db.execute('INSERT OR IGNORE INTO publishers VALUES(?,?,?)', ('demo', 'Built-in preview', self.public_origin))
                db.execute("UPDATE publishers SET name='Built-in preview' WHERE id='demo' AND name='Cutroom demo'")
                db.execute("UPDATE publishers SET origin=? WHERE id='demo'", (self.public_origin,))
                empty = db.execute('SELECT 1 FROM runs LIMIT 1').fetchone() is None
            if empty and seed:
                self.engine.create_run(self.manifest['title'])

    def db(self):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def publisher(self, key):
        require(isinstance(key, str) and PUBLIC_ID.fullmatch(key), 'Unknown publisher', 404)
        with closing(self.db()) as db:
            row = db.execute('SELECT * FROM publishers WHERE id=?', (key,)).fetchone()
        require(row is not None, 'Unknown publisher', 404)
        return dict(row)

    def authorize_operator(self, env):
        if self.admin_token:
            expected = ('Bearer ' + self.admin_token).encode()
            require(hmac.compare_digest(env.get('HTTP_AUTHORIZATION', '').encode(), expected),
                    'Enter the operator access token', 401)
        else:
            # A reverse proxy pointing to loopback must never inherit local operator access.
            require(self.direct_local_request(env),
                    'Operator access is local. Configure a token for remote access.', 403)

    def direct_local_request(self, env):
        return (self.local and env.get('REMOTE_ADDR') in LOCAL_HOSTS
                and env.get('HTTP_HOST', '').lower() == urlsplit(self.public_origin).netloc.lower()
                and not any(env.get(h) for h in ('HTTP_FORWARDED','HTTP_X_FORWARDED_FOR','HTTP_X_FORWARDED_HOST')))

    def grant(self, publisher, expiry, nonce, scope='studio'):
        prefix = {'gate':'g.', 'studio':'', 'sandbox':'s.'}[scope]
        msg = f'{prefix}widget/v1|{publisher}|{expiry}|{nonce}'.encode()
        sig = hmac.new(self.secret, msg, hashlib.sha256).hexdigest()
        return f'{prefix}{expiry}.{nonce}.{sig}'

    def visitor_body(self, env):
        data = json_body(env)
        publisher = self.publisher(data.get('publisher'))
        ticket = env.get('HTTP_X_RELAY_WIDGET', '')
        parts = re.fullmatch(r'(?:[gs]\.)?([0-9]{1,12})\.([a-f0-9]{24})\.[a-f0-9]{64}', ticket)
        scope = {'g.':'gate', 's.':'sandbox'}.get(ticket[:2], 'studio')
        require(parts and int(parts[1]) >= time.time()
                and hmac.compare_digest(ticket, self.grant(publisher['id'], int(parts[1]), parts[2], scope)),
                'Refresh the contribution panel to continue', 403)
        if scope == 'sandbox':
            require(self.direct_local_request(env), 'Checkpoint testing is local only', 403)
        pid = data.get('participant')
        require(isinstance(pid, str) and re.fullmatch(r'[A-Za-z0-9_-]{8,128}', pid),
                'Invalid browser session')
        actor = publisher['id'] + '/' + pid
        actor_hash = hmac.new(self.secret, actor.encode(), hashlib.sha256).hexdigest()
        digest = hashlib.sha256(ticket.encode()).hexdigest()
        with closing(self.db()) as db, db:
            db.execute('DELETE FROM widget_grants WHERE ends_at<?', (int(time.time()),))
            db.execute('INSERT OR IGNORE INTO widget_grants VALUES(?,?,?)', (digest, actor_hash, int(parts[1])))
            owner = db.execute('SELECT actor FROM widget_grants WHERE digest=?', (digest,)).fetchone()
            require(owner and hmac.compare_digest(owner[0], actor_hash), 'This panel already belongs to another session', 403)
        return data, publisher['id'], actor, scope, digest

    def new_publisher(self, data):
        name = data.get('name')
        require(isinstance(name, str) and 1 <= len(name.strip()) <= 100, 'Use a site name of 1–100 characters')
        site_origin = origin(data.get('origin'))
        record = {'id': 'pub_' + secrets.token_hex(8), 'name': name.strip(), 'origin': site_origin}
        with closing(self.db()) as db, db:
            try:
                db.execute('INSERT INTO publishers VALUES(:id,:name,:origin)', record)
            except sqlite3.IntegrityError as exc:
                raise DomainError('This website origin is already registered', 409) from exc
        return record

    def overview(self):
        result = self.engine.overview()
        metrics = {p['id']:p for p in result['publishers']}
        with closing(self.db()) as db:
            sites = db.execute("""SELECT p.*, COALESCE(SUM(o.offers),0) offers FROM publishers p
                LEFT JOIN publisher_offers o ON p.id=o.publisher GROUP BY p.id ORDER BY p.name""").fetchall()
        result['publishers'] = [{**dict.fromkeys(('claims','submissions','skips','expired','active_leases'),0),
                                 **dict(p), **metrics.get(p['id'], {})} for p in sites]
        result['totals']['offers'] = sum(p['offers'] for p in result['publishers'])
        result.update(manifest=self.manifest, public_origin=self.public_origin, stats=result['totals'], solo=self.solo.list(),
                      sandbox_runs=self.sandbox.collections() if self.sandbox else [])
        return result

    def __call__(self, env, start_response):
        path = env.get('PATH_INFO', '/')
        method = env['REQUEST_METHOD']
        headers = {'X-Content-Type-Options':'nosniff','Cache-Control':'no-store',
                   'Referrer-Policy':'strict-origin-when-cross-origin',
                   'Permissions-Policy':'camera=(), microphone=(), geolocation=()'}
        ancestors = "'none'"

        def reply(value, mime='application/json; charset=utf-8', status=200):
            if mime.startswith('application/json'):
                value = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            elif isinstance(value, str):
                value = value.encode()
            headers['Content-Type'] = mime
            if isinstance(value, bytes):
                headers['Content-Length'] = str(len(value))
            headers['Content-Security-Policy'] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; media-src 'self' blob:; frame-src 'self'; "
                "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors " + ancestors)
            start_response(f'{status} {HTTPStatus(status).phrase}', list(headers.items()))
            if method == 'HEAD':
                return []
            return [value] if isinstance(value, bytes) else value

        def serve_file(file, cache=False):
            require(file.is_file(), 'File unavailable', 404)
            size = file.stat().st_size
            start, end, code = 0, size - 1, 200
            headers['Accept-Ranges'] = 'bytes'
            if cache:
                headers['Cache-Control'] = 'public, max-age=86400'
            if env.get('HTTP_RANGE'):
                m = re.fullmatch(r'bytes=(\d{0,18})-(\d{0,18})', env['HTTP_RANGE'])
                if m and any(m.groups()):
                    first, last = m.groups()
                    start = int(first) if first else max(0, size - int(last))
                    end = min(size - 1, int(last)) if first and last else size - 1
                if not m or not any(m.groups()) or not 0 <= start <= end < size:
                    headers['Content-Range'] = f'bytes */{size}'
                    return reply(b'', 'text/plain', 416)
                code = 206
                headers['Content-Range'] = f'bytes {start}-{end}/{size}'
            length = max(0, end - start + 1)
            headers['Content-Length'] = str(length)
            return reply(file_chunks(file,start,length), mimetypes.guess_type(file.name)[0] or 'application/octet-stream', code)

        try:
            require(method in ('GET','HEAD','POST'), 'Method not supported', 405)
            read = method in ('GET','HEAD')
            if not read and env.get('HTTP_ORIGIN'):
                require(env['HTTP_ORIGIN'] == self.public_origin, 'Cross-origin request refused', 403)
            if path == '/healthz' and read:
                with closing(self.db()) as db:
                    db.execute('SELECT 1 FROM runs LIMIT 1').fetchone()
                return reply({'status':'ok'})
            if path in ('/', '/demo','/solo','/contribute') and read:
                return serve_file(STATIC / {'/':'index.html','/demo':'demo.html','/solo':'solo.html',
                                            '/contribute':'contribute.html'}[path])
            if path == '/demo-poster.jpg' and read:
                return serve_file(self.media_dir / Path(self.manifest['clips'][0]['poster']).name)
            name = path.removeprefix('/static/').lstrip('/')
            if name in ASSET_NAMES and read:
                if name in ('embed.js','gate-host.css'):
                    headers['Cross-Origin-Resource-Policy'] = 'cross-origin'
                return serve_file(STATIC / name)
            if path.startswith('/media/') and read:
                name = path[7:]
                require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,160}\.(mp4|jpg|jpeg|webp|png)', name),
                        'Unknown media',404)
                media = (self.media_dir / name).resolve()
                require(media.parent == self.media_dir, 'Unknown media', 404)
                return serve_file(media, True)
            frame = re.fullmatch(r'/gate-frame/([a-f0-9]{64})/([0-9]{1,10})\.jpg', path)
            if frame and read:
                milliseconds = int(frame[2])
                try:
                    clip = self.engine.gate_frame_source(frame[1], milliseconds)
                except DomainError as exc:
                    if exc.status != 404 or not self.direct_local_request(env):
                        raise
                    clip = self.sandbox.gate_frame_source(frame[1], milliseconds)
                return serve_file(gate_frame(clip, milliseconds, self.media_dir, self.data/'gate-frames'), True)
            if path == '/widget' and read:
                query = parse_qs(env.get('QUERY_STRING',''), keep_blank_values=True)
                key = query.get('publisher',[''])[0]
                presentation = query.get('presentation',['studio'])[0]
                require(presentation in ('studio','gate'), 'Unknown panel format')
                publisher = self.publisher(key)
                require('sandbox' not in query or query['sandbox'] == ['1'], 'Unknown checkpoint testing mode')
                testing = 'sandbox' in query
                if testing:
                    require(presentation == 'gate' and self.direct_local_request(env)
                            and urlsplit(publisher['origin']).hostname in LOCAL_HOSTS,
                            'Checkpoint testing is available on local publisher sites only', 403)
                ancestors = publisher['origin']
                ref = urlsplit(env.get('HTTP_REFERER',''))
                require(ref.scheme and f'{ref.scheme}://{ref.netloc}' == publisher['origin'],
                        'Open this contribution panel on its registered publisher website', 403)
                ticket = self.grant(key, int(time.time()) + 14400, secrets.token_hex(12),
                                    'sandbox' if testing else presentation)
                if method == 'GET' and not testing:
                    with closing(self.db()) as db, db:
                        db.execute("""INSERT INTO publisher_offers VALUES(?,?,1)
                           ON CONFLICT(publisher,day) DO UPDATE SET offers=offers+1""",
                                   (key,time.strftime('%Y-%m-%d',time.gmtime())))
                html = (STATIC / ('gate.html' if presentation == 'gate' else 'widget.html')).read_text()
                marker = '<meta name="relay-widget-ticket" content="' + ticket + '">'
                return reply(html.replace('</head>', marker + '</head>', 1), 'text/html; charset=utf-8')
            if path in ('/api/claim','/api/submit','/api/skip') and method == 'POST':
                data, pub_id, visitor, scope, panel = self.visitor_body(env)
                testing = scope == 'sandbox'
                presentation = 'gate' if testing else scope
                queue = self.sandbox if testing else self.engine
                if path == '/api/claim':
                    require(data.get('presentation', presentation) == presentation, 'Panel format mismatch', 403)
                    job = (queue.open_panel(pub_id, visitor, panel) if testing
                           else queue.claim(pub_id, visitor, presentation=presentation))
                    return reply({'assignment': job})
                owner = panel if testing else visitor
                if path == '/api/skip':
                    return reply(queue.skip(data.get('token'), owner))
                return reply(queue.submit(data.get('token'), owner, data.get('result'), data.get('events')))
            solo_invite = re.fullmatch(r'/api/solo/([A-Za-z0-9_-]{32,128})', path)
            if solo_invite:
                headers['Referrer-Policy'] = 'no-referrer'
                if read:
                    return reply(self.solo.public(solo_invite[1]))
                data = json_body(env)
                return reply(self.solo.submit(solo_invite[1],data.get('timeline'),data.get('events')))
            if path.startswith('/api/operator/'):
                self.authorize_operator(env)
                if path == '/api/operator/overview' and read:
                    return reply(self.overview())
                test_run = re.fullmatch(r'/api/operator/sandbox/([a-f0-9]{24})(/trace\.json)?', path)
                if test_run and read and self.sandbox:
                    if test_run[2]:
                        headers['Content-Disposition'] = f'attachment; filename="{test_run[1]}-test-trace.json"'
                    return reply(self.sandbox.export(test_run[1]))
                if path == '/api/operator/runs' and method == 'POST':
                    return reply(self.engine.create_run(json_body(env).get('title')),status=201)
                if path == '/api/operator/solo' and method == 'POST':
                    control = self.solo.create(json_body(env).get('title'))
                    return reply({**control, 'url':self.public_origin+'/solo#'+control['invite']},status=201)
                if path == '/api/operator/publishers' and method == 'POST':
                    return reply(self.new_publisher(json_body(env)),status=201)
                if path == '/api/operator/publishers.csv' and read:
                    stream = io.StringIO()
                    writer = csv.writer(stream)
                    writer.writerow(PUBLIC_COLUMNS)
                    for pub in self.overview()['publishers']:
                        # Text cells stay text when the CSV is opened in a spreadsheet.
                        writer.writerow([("'" + str(pub[k])) if str(pub[k]).lstrip().startswith(('=','+','-','@'))
                                         else pub[k] for k in PUBLIC_COLUMNS])
                    headers['Content-Disposition'] = 'attachment; filename="publisher-activity.csv"'
                    return reply(stream.getvalue(), 'text/csv; charset=utf-8')
                m = re.fullmatch(r'/api/operator/(runs|solo)/([a-f0-9]{24})(?:/(trace\.json|edit\.json|film\.mp4|bundle\.zip))?', path)
                if m and read:
                    group, run_id, artifact = m.groups()
                    record = (self.solo if group == 'solo' else self.engine).export(run_id)
                    if artifact:
                        headers['Content-Disposition'] = f'attachment; filename="{run_id}-{artifact}"'
                    if artifact in ('film.mp4','edit.json','bundle.zip'):
                        require(record['run']['status'] == 'complete', 'The edit is awaiting approval', 409)
                        if artifact == 'film.mp4':
                            return serve_file(render_film(record,self.media_dir,self.data/'renders'))
                        if artifact == 'bundle.zip':
                            if __package__:
                                from .delivery import bundle
                            else:
                                from delivery import bundle
                            return serve_file(bundle(record,self.media_dir,self.data/'renders'))
                        return reply({'schema':'cutroom-edit/1','run':run_id,'manifest':record['manifest'],
                                      'timeline':record['timeline'],'review':record['review']})
                    return reply(record)
            raise DomainError('Route not found',404)
        except DomainError as exc:
            return reply({'error':str(exc)},status=exc.status)
        except MediaError as exc:
            logging.warning('Media operation failed: %s', exc)
            return reply({'error':'Could not render this film. Check the source media and FFmpeg installation.'},status=503)
        except sqlite3.OperationalError:
            logging.exception('Data service unavailable')
            return reply({'error':'Busy. Please retry.'},status=503)
        except Exception:
            logging.exception('Unexpected request failure')
            return reply({'error':'Unexpected service error'},status=500)


_default_app = None
_init_lock = threading.Lock()


def application(env, start_response):
    global _default_app
    if _default_app is None:
        with _init_lock:
            if _default_app is None:
                _default_app = App(os.getenv('RELAY_DATA_DIR', ROOT / '.state'),
                                   os.getenv('RELAY_PUBLIC_ORIGIN','http://127.0.0.1:8796'),
                                   os.getenv('RELAY_ADMIN_TOKEN'), os.getenv('RELAY_MANIFEST'),
                                   os.getenv('RELAY_MEDIA_DIR'), os.getenv('RELAY_SEED_RUN','1') != '0')
    return _default_app(env,start_response)


class ThreadServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class QuietRequestHandler(WSGIRequestHandler):
    def log_message(self, fmt, *args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the Cutroom pilot')
    parser.add_argument('--port',type=int,default=8796)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--data-dir',default=os.getenv('RELAY_DATA_DIR',str(ROOT / '.state')))
    args = parser.parse_args()
    os.environ['RELAY_DATA_DIR'] = args.data_dir
    os.environ.setdefault('RELAY_PUBLIC_ORIGIN',f'http://127.0.0.1:{args.port}')
    if args.host not in LOCAL_HOSTS and (not os.getenv('RELAY_ADMIN_TOKEN') or len(os.environ['RELAY_ADMIN_TOKEN']) < 24):
        sys.exit('Set RELAY_PUBLIC_ORIGIN and a RELAY_ADMIN_TOKEN of at least 24 characters for a network listener.')
    with make_server(args.host,args.port,application,server_class=ThreadServer,handler_class=QuietRequestHandler) as http:
        print(f'Cutroom is listening at {os.environ["RELAY_PUBLIC_ORIGIN"]}',flush=True)
        http.serve_forever()
