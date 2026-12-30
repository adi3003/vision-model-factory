"""Send new alerts to another program, for example a chat room. Only used if ALERT_WEBHOOK is set."""
import json
import queue
import threading
import time
import urllib.request

WAITS = (0, 5, 30)                   # seconds before each try


class Messenger(threading.Thread):
    """Sends in its own thread, because a slow receiver must not stop the answers."""

    def __init__(self, address: str, waits=WAITS):
        super().__init__(daemon=True, name="messenger")
        self.address, self.waits, self.waiting = address, waits, queue.Queue(maxsize=100)
        if not address.startswith(("http://", "https://")):
            raise SystemExit("ALERT_WEBHOOK must start with http:// or https://.")

    def send(self, message: dict):
        try:
            self.waiting.put_nowait(message)
        except queue.Full:
            print("An alert was not sent: too many of them are waiting.")

    def run(self):
        while True:
            self.deliver(self.waiting.get())

    def deliver(self, message: dict) -> bool:
        request = urllib.request.Request(self.address, json.dumps(message).encode(), {"Content-Type": "application/json"})
        for wait in self.waits:
            time.sleep(wait)
            try:
                with urllib.request.urlopen(request, timeout=5):
                    return True
            except OSError:          # no connection, no answer, or an answer that says no
                continue
        print("An alert could not be sent. It is still in the list of alerts.")
        return False
