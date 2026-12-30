"""Vision model factory: label photos, train a model, test it honestly, use it, and watch its quality.

    python main.py                 starts the factory and opens the page
    python main.py --port 9000     on another port
    python main.py --no-browser    without opening the browser
"""
import argparse
import os
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn

from factory.api import make_app
from factory.library import Library
from factory.messenger import Messenger
from factory.model import Model
from factory.service import Service
from factory.settings import Settings
from factory.store import Store
from factory.trainer import WORKER, Trainer

PORT = 9304


def build(folder: Path, command=WORKER, load=Model):
    """Put all parts together. Everything they save is in this folder.

    `command` starts a training and `load` opens a trained model. Tests put simple stand-ins there.
    """
    store = Store(folder)
    settings = Settings(store)
    library = Library(store, settings, folder)
    address = os.environ.get("ALERT_WEBHOOK", "")
    messenger = Messenger(address) if address else None
    if messenger:
        messenger.start()
    trainer = Trainer(store, library, settings, folder, command=command)
    service = Service(store, library, settings, trainer, messenger, load)
    trainer.on_ready = service.on_ready
    return make_app(library, trainer, service), library, trainer, service


def main():
    parser = argparse.ArgumentParser(description="Vision model factory")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    arguments = parser.parse_args()
    with socket.socket() as test:                  # two running copies would work on the same database
        if test.connect_ex(("127.0.0.1", arguments.port)) == 0:
            raise SystemExit(f"Port {arguments.port} is in use. Is the factory already running? Or start it with --port.")
    app, library, _, _ = build(Path(os.environ.get("DATA_DIR") or Path(__file__).parent / "data"))
    url = f"http://127.0.0.1:{arguments.port}"
    if not arguments.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=arguments.port, log_level="warning", timeout_graceful_shutdown=3)
    library.store.close()


if __name__ == "__main__":
    main()
