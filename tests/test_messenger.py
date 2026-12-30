import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from factory.messenger import Messenger


def test_alert_is_sent_again_until_somebody_takes_it():
    taken = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            taken.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(503 if len(taken) == 1 else 200)
            self.end_headers()

        def log_message(self, *words):
            """Do not write into the output of the tests."""

    server = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert Messenger(f"http://127.0.0.1:{server.server_port}", waits=(0, 0)).deliver({"kind": "slow"}) is True
    finally:
        server.shutdown()
        server.server_close()
    assert taken == [{"kind": "slow"}] * 2
    assert Messenger(f"http://127.0.0.1:{server.server_port}", waits=(0,)).deliver({}) is False      # nobody is there any more


def test_wrong_address():
    with pytest.raises(SystemExit):
        Messenger("file:///etc/passwd")
