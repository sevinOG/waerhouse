#!/usr/bin/env python3
"""Tiny Waerhouse stand-in for the Android shell screenshots.

Serves GET /api/v1/health and a one-page web app at /.
The emulator reaches it through `adb reverse tcp:8765 tcp:8765`.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = 8765

PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waerhouse</title>
</head>
<body style="margin:0;background:#0f1117;color:#f4f4f8;font-family:sans-serif" data-ready="yes">
<main id="app" style="padding:32px">
<h1 id="ready" style="font-size:32px;margin:0 0 8px">Waerhouse</h1>
<p style="color:#85869a;font-size:16px">Mobile web app</p>
</main>
<script>document.body.dataset.ready = "yes";</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/v1/health":
            body = b'{"ok":true,"version":"stub"}'
            self._send(200, "application/json", body)
        elif path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print("stub listening on http://%s:%s" % (HOST, PORT), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
