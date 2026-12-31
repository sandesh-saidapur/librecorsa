"""Receives frames the game page posts (localhost only) into refs/game/<name>.png; also serves poses.json"""
import http.server, os, re
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'refs', 'game'); os.makedirs(R, exist_ok=True)


class H(http.server.BaseHTTPRequestHandler):
    def _h(self, n=0): self.send_response(200); self.send_header('Access-Control-Allow-Origin', 'http://localhost:3123'); self.send_header('Access-Control-Allow-Headers', '*'); self.send_header('Content-Length', str(n)); self.end_headers()
    def do_OPTIONS(self): self._h()
    def do_GET(self): b = open(f'{R}/poses.json', 'rb').read(); self._h(len(b)); self.wfile.write(b)
    def do_POST(self):
        n = re.sub(r'[^\w.-]', '', self.path[1:]) or 'x'; d = self.rfile.read(int(self.headers['Content-Length'])); open(f'{R}/{n}.png', 'wb').write(d); self._h()
    def log_message(self, *a): pass


http.server.ThreadingHTTPServer(('127.0.0.1', 3199), H).serve_forever()
