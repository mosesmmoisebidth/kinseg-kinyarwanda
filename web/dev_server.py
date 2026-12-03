"""Local preview of the Vercel demo:  python web/dev_server.py  then open http://localhost:8790"""
import importlib.util
import os
import sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

WEB = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("segment_api", os.path.join(WEB, "api", "segment.py"))
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class Handler(api.handler, SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        SimpleHTTPRequestHandler.__init__(self, *a, directory=WEB, **kw)

    def do_GET(self):
        if self.path.startswith("/api/segment"):
            return api.handler.do_GET(self)
        return SimpleHTTPRequestHandler.do_GET(self)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
    print(f"http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
