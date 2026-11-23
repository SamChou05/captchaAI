"""Run an independent, loopback publisher website using the actual Captcha AI embed."""
import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

STATIC = Path(__file__).resolve().parent / 'static'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8797)
    parser.add_argument('--service', default='http://127.0.0.1:8796')
    args = parser.parse_args()
    base = args.service.rstrip('/')
    if urlsplit(base).hostname not in {'localhost','127.0.0.1','::1'}:
        parser.error('Use a loopback Captcha AI service for this local publisher.')
    site = 'http://localhost:' + str(args.port)
    headers = {'Content-Type':'application/json', 'Origin':base}
    if os.getenv('RELAY_ADMIN_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['RELAY_ADMIN_TOKEN']

    def api(path, payload=None):
        body = json.dumps(payload).encode() if payload else None
        with urlopen(Request(base+'/api/operator/'+path,data=body,headers=headers),timeout=5) as response:
            return json.load(response)

    # Bind before enrolling. A port collision should leave the distributor untouched.
    class Page(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                # The host supplies its own page and loads the embed across origins.
                html = (STATIC/'demo.html').read_text().replace(
                    'src="/embed.js" data-publisher="demo"',
                    'src="'+escape(base)+'/embed.js" data-publisher="'+escape(partner['id'])+'"')
                body = html.encode()
                mime = 'text/html'
            elif path in ('/demo.css','/demo.js'):
                body = (STATIC/path[1:]).read_bytes()
                mime = mimetypes.guess_type(path)[0]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','strict-origin-when-cross-origin')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1',args.port), Page) as http:
        try:
            partner = api('publishers',{'name':'Local test page','origin':site})
        except HTTPError as e:
            if e.code != 409:
                raise
            partner = next(p for p in api('overview')['publishers'] if p['origin'] == site)
        print('Independent publisher at '+site+'/',flush=True)
        http.serve_forever()


if __name__ == '__main__':
    main()
