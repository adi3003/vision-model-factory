"""The queue of trainings. One after the other, because two at the same time would only take the memory from each other."""
import json
import shutil
import subprocess
import sys
import threading
import traceback
from pathlib import Path

from factory.library import Library
from factory.problem import Problem
from factory.settings import Settings
from factory.store import Store, now

ROOT = Path(__file__).resolve().parent.parent
WORKER = [sys.executable, "-m", "factory.worker"]


class Trainer(threading.Thread):
    def __init__(self, store: Store, library: Library, settings: Settings, folder: Path, on_ready=lambda model: None, command=WORKER):
        """`on_ready(model)` is called when a model was trained and tested. Tests use another `command`, so nothing is really trained."""
        super().__init__(daemon=True, name="trainer")
        self.store, self.library, self.settings, self.folder, self.on_ready, self.command = store, library, settings, folder / "models", on_ready, command
        self.folder.mkdir(parents=True, exist_ok=True)
        self.closing, self.new_work, self.stop_now = threading.Event(), threading.Event(), set()

    # ---------- What the page can do ----------

    def add(self, project: int) -> dict:
        """Freeze the labels and put a training into the queue."""
        values = self.settings.values()
        if self.store.row("SELECT id FROM models WHERE project = ? AND state IN ('waiting', 'training')", (project,)):
            raise Problem("There is already a training for this project.", 409)
        version = self.library.freeze(project, values["least_train"], values["least_test"])
        live = self.library.project(project)["live_model"]
        if values["start"] == "live model" and not live:
            raise Problem("There is no live model yet. Choose another start in the settings.", 409)
        options = {name: values[name] for name in ("start", "epochs", "patience", "size")}
        last = self.store.row("SELECT MAX(number) AS number FROM models WHERE project = ?", (project,))["number"]
        number = self.store.insert("models", project=project, version=version["id"], number=(last or 0) + 1, state="waiting", options=json.dumps(options), created=now())
        self.new_work.set()
        return self.model(number)

    def stop(self, number: int) -> dict:
        model = self.model(number)
        if model["state"] == "waiting":
            self.finish(number, "stopped", "Stopped before it began.")
        elif model["state"] == "training":
            self.stop_now.add(number)
        else:
            raise Problem("This training is already over.", 409)
        return self.model(number)

    def model(self, number: int) -> dict:
        row = self.store.row("SELECT * FROM models WHERE id = ?", (number,))
        if not row:
            raise Problem("There is no such model.", 404)
        return {**row, **{name: json.loads(row[name]) for name in ("options", "progress", "result")}}

    def weights(self, number: int) -> Path:
        return self.folder / str(number) / "best.pt"

    def delete_files(self, number: int):
        shutil.rmtree(self.folder / str(number), ignore_errors=True)

    # ---------- The work ----------

    def run(self):
        for row in self.store.rows("SELECT id FROM models WHERE state = 'training'"):
            self.finish(row["id"], "failed", "The program was closed during the training. Please start it again.")
        while not self.closing.is_set():
            row = self.store.row("SELECT id FROM models WHERE state = 'waiting' ORDER BY id LIMIT 1")
            if not row:
                self.new_work.wait(1)
                self.new_work.clear()
                continue
            try:
                self.train(self.model(row["id"]))
            except Exception as error:             # one broken training must not stop the queue
                traceback.print_exc()
                self.finish(row["id"], "failed", f"{type(error).__name__}: {str(error)[:200]}")

    def write_job(self, model: dict, folder: Path):
        options, live = model["options"], self.library.project(model["project"])["live_model"]
        live = self.model(live) if live else None
        start = str(self.weights(live["id"])) if options["start"] == "live model" and live else options["start"]
        job = {
            "version": str(self.library.versions / f"{model['version']}.json"), "photos": str(self.library.photos), "start": start,
            "seed": model["number"],               # another one for every model. So a second training with the same labels shows how much is only luck
            "epochs": options["epochs"], "patience": options["patience"], "size": int(options["size"]),
            "live": live and {"number": live["number"], "weights": str(self.weights(live["id"])), "limit": live["result"]["limit"], "size": live["result"]["size"]},
        }
        (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")

    def train(self, model: dict):
        number, folder = model["id"], self.folder / str(model["id"])
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        self.write_job(model, folder)
        self.store.run("UPDATE models SET state = 'training' WHERE id = ?", (number,))
        with open(folder / "log.txt", "w", encoding="utf-8") as log:
            process = subprocess.Popen([*self.command, str(folder)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if number in self.stop_now or self.closing.is_set():
                        break
                    self.show_progress(number, folder)
                    self.closing.wait(0.5)
            finally:                       # also if something goes wrong here, no training may stay behind
                process.kill()
                process.wait(20)
        self.show_progress(number, folder)
        if number in self.stop_now:
            self.stop_now.discard(number)
            self.finish(number, "stopped", "Stopped by a person.")
        elif self.closing.is_set():
            self.finish(number, "failed", "The program was closed during the training. Please start it again.")
        elif process.returncode or not (folder / "result.json").exists():
            lines = [line for line in (folder / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
            self.finish(number, "failed", (lines[-1] if lines else "The training stopped without a message.")[:300])
        else:
            self.store.run("UPDATE models SET result = ? WHERE id = ?", ((folder / "result.json").read_text(encoding="utf-8"), number))
            self.finish(number, "ready", "")
            self.on_ready(self.model(number))

    def show_progress(self, number: int, folder: Path):
        try:
            text = (folder / "progress.json").read_text(encoding="utf-8")
        except OSError:                    # not there yet, or the training is writing it right now
            return
        self.store.run("UPDATE models SET progress = ? WHERE id = ?", (text, number))

    def finish(self, number: int, state: str, message: str):
        self.store.run("UPDATE models SET state = ?, message = ?, finished = ? WHERE id = ?", (state, message, now(), number))

    def close(self):
        self.closing.set()
        self.new_work.set()
        if self.is_alive():
            self.join(25)
