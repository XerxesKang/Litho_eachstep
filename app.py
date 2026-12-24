"""Local browser GUI for the Abbe simulator."""
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from abbe import export_data, optics, FRINGE, Settings, simulate, source


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/':
            return self.send_error(404)
        html = Path(__file__).with_name('index.html').read_text(encoding='utf8')
        html = html.replace("__FRINGE__", json.dumps(FRINGE))
        self.reply(html.replace('__DEFAULTS__', json.dumps(asdict(Settings()))).encode(),
                   'text/html; charset=utf-8')

    def do_POST(self):
        if self.path not in ('/simulate', '/optics', '/export') or self.headers.get_content_type() != 'application/json':
            return self.send_error(400)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 8388608:
                raise ValueError('请求长度无效')
            body = json.loads(self.rfile.read(size))
            if self.path == '/export':
                payload = export_data(Settings(**body['params']), body['kind'], body['fmt'])
                mime = 'application/octet-stream'
                if body['kind'] == 'all':
                    mime = 'application/zip'
                elif body['fmt'] == 'txt':
                    mime = 'text/plain; charset=utf-8'
                return self.reply(payload, mime)
            p = Settings(**body)
            if self.path == '/optics':
                maps, rays = optics(p)
                payload = maps.astype('<f4').tobytes() + rays.astype('<f4').tobytes()
                return self.reply(payload, 'application/octet-stream')
            result = simulate(p)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return self.reply(json.dumps({'error': str(exc)}).encode(), status=400)
        self.reply(len(source(p)).to_bytes(4, 'little')+result.astype('<f4').tobytes(),
                   'application/octet-stream')


if __name__ == '__main__':
    print('浏览器打开 http://127.0.0.1:8765', flush=True)
    HTTPServer(('127.0.0.1', 8765), Handler).serve_forever()
