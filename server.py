"""Run the Obscura dashboard and quantum research API locally."""
from wsgiref.simple_server import WSGIServer, make_server
from backend.app import application
import os

class ExclusiveWSGIServer(WSGIServer):
    allow_reuse_address = False

if __name__ == "__main__":
    host, port = "127.0.0.1", int(os.environ.get("PORT", "4173"))
    for candidate in range(port, port + 21):
        try:
            httpd = make_server(host, candidate, application, server_class=ExclusiveWSGIServer)
            port = candidate
            break
        except OSError as error:
            if getattr(error, "winerror", None) != 10048 and getattr(error, "errno", None) not in (48, 98, 10048):
                raise
    else:
        raise RuntimeError(f"No free local port in {port}..{port + 20}")
    print(f"Obscura available at http://{host}:{port}")
    httpd.serve_forever()
