"""Local, loopback-only development server. Deployment uses streamlit_app.py."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from inference import Lab, MAX_BYTES

WEB = Path(__file__).parent / "web"
ASSETS = {"/" + p.name: p for p in WEB.iterdir() if p.is_file() and p.suffix in (".js", ".css", ".html")}
ASSETS["/"] = WEB / "index.html"


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        content = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self.reply({"run": self.server.engine.model.run_name})
        if path not in ASSETS:
            return self.reply({"error": "Unknown path."}, 404)
        file = ASSETS[path]
        mime = {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}[file.suffix]
        self.reply(file.read_bytes(), mime=mime + "; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/analyze" or self.headers.get_content_type() != "application/json":
            return self.reply({"error": "Expected a JSON analysis request."}, 400)
        if self.headers.get("Host") not in {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}:
            return self.reply({"error": "Local requests only."}, 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= MAX_BYTES * 4 // 3 + 8192:
                return self.reply({"error": "Choose a smaller image."}, 413)
            packet = json.loads(self.rfile.read(n))
            result = self.server.engine.upload(packet)
        except (ValueError, RecursionError):
            return self.reply({"error": "Check the answers and select a JPEG or PNG up to 6 MiB and 16 MP."}, 400)
        except Exception:
            return self.reply({"error": "Inference failed. Check the model environment and try again."}, 500)
        self.reply(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=7861, type=int)
    parser.add_argument("--ckpt")
    args = parser.parse_args()
    model = Lab(args.ckpt)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = model
        print(f"Lesion Lab with {model.model.run_name} at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
