"""The live model: answer photos of users, remember every answer, and watch the quality."""
import json
import threading
import time
from datetime import datetime, timedelta

from PIL import Image

from factory.library import Library
from factory.model import Model, doubt
from factory.photos import describe, read_photo
from factory.problem import Problem
from factory.settings import Settings
from factory.store import TIME, Store, now
from factory.trainer import Trainer
from factory.watch import JUDGED, check

CHECK_EVERY = 10                     # answers
DOUBTFUL = 0.3                       # a photo with more doubt than this is worth a look of a person


class Service:
    def __init__(self, store: Store, library: Library, settings: Settings, trainer: Trainer, messenger=None, load=Model):
        self.store, self.library, self.settings, self.trainer, self.messenger, self.load = store, library, settings, trainer, messenger, load
        self.lock, self.loaded = threading.Lock(), (None, None)          # number of the model that is in the memory, and the model itself
        self.sorting = {}                                                # project -> how far the sorting of its new photos is

    # ---------- Which model answers ----------

    def go_live(self, number: int) -> dict:
        """From now on this model answers. An older one can be taken again in the same way."""
        model = self.trainer.model(number)
        if model["state"] != "ready" or not self.trainer.weights(number).exists():
            raise Problem("Only a model that was trained and tested can go live.", 409)
        self.store.run("UPDATE projects SET live_model = ? WHERE id = ?", (number, model["project"]))
        self.store.run("UPDATE alerts SET ended = ? WHERE project = ? AND ended = ''", (now(), model["project"]))      # they were about the old model
        return model

    def on_ready(self, model: dict):
        """A training is done. The first model goes live, and a better one too if the settings allow it."""
        live, verdict = self.library.project(model["project"])["live_model"], model["result"].get("compare", {}).get("verdict")
        if not live or (verdict == "better" and self.settings.values()["auto_live"]):
            self.go_live(model["id"])

    def live_model(self, project: int) -> dict:
        number = self.library.project(project)["live_model"]
        if not number:
            raise Problem("This project has no live model yet. Train one first.", 409)
        return self.trainer.model(number)

    def ask(self, model: dict, image) -> list[dict]:
        """Only one photo at a time, and only one model in the memory."""
        with self.lock:
            if self.loaded[0] != model["id"]:
                self.loaded = model["id"], self.load(self.trainer.weights(model["id"]), model["result"]["size"])
            return self.loaded[1].find(image)

    # ---------- Answers for users ----------

    def answer(self, project: int, content: bytes, name: str = "The photo") -> dict:
        model, image = self.live_model(project), read_photo(content, name)
        began = time.perf_counter()
        found = self.ask(model, image)
        ms, limit = 1000 * (time.perf_counter() - began), model["result"]["limit"]
        sure = [item for item in found if item["score"] >= limit]
        number = self.store.insert(
            "answers", project=project, model=model["id"], at=now(), ms=round(ms, 1), objects=len(sure),
            score=round(sum(item["score"] for item in sure) / len(sure), 4) if sure else None, **describe(image),
        )
        unsure = doubt(found, limit)
        if unsure > DOUBTFUL:
            self.keep_for_labelling(project, content, name, found, limit, unsure)
        if number % CHECK_EVERY == 0:
            self.check_quality(project)
        classes = self.library.project(project)["classes"]
        return {"answer": number, "model": model["number"], "ms": round(ms, 1), "doubt": unsure, "width": image.width, "height": image.height, "things": [{"name": classes[item["class"]], **item} for item in sure]}

    def keep_for_labelling(self, project: int, content: bytes, name: str, found: list[dict], limit: float, unsure: float):
        """Such photos always go to the training side. They were chosen because they are difficult, so they would make the test unfair."""
        values = self.settings.values()
        today = self.store.row("SELECT COUNT(*) AS n FROM photos WHERE project = ? AND source = 'used' AND added >= ?", (project, now()[:10]))["n"]
        if not values["keep_doubtful"] or today >= values["doubtful_per_day"]:
            return
        saved = self.library.add_photo(project, content, name, "used", "train")
        if saved["result"] == "added":
            self.suggest(saved["id"], found, limit, unsure)
        elif saved["result"] == "moved":           # it looks like a test photo, so the training must not see it
            self.library.remove_photo(saved["id"])

    def judge(self, number: int, verdict: str) -> dict:
        if verdict not in ("right", "wrong"):
            raise Problem("The verdict is right or wrong.")
        row = self.store.row("SELECT * FROM answers WHERE id = ?", (number,))
        if not row:
            raise Problem("There is no such answer.", 404)
        self.store.run("UPDATE answers SET verdict = ? WHERE id = ?", (verdict, number))
        self.check_quality(row["project"])
        return {"answer": number, "verdict": verdict}

    # ---------- Quality ----------

    def check_quality(self, project: int) -> dict[str, str]:
        """Open new alerts, and close those that are not true any more."""
        model, values = self.live_model(project), self.settings.values()
        answers = self.store.rows("SELECT * FROM answers WHERE model = ? ORDER BY id DESC LIMIT ?", (model["id"], values["window"]))
        verdicts = [row["verdict"] for row in self.store.rows("SELECT verdict FROM answers WHERE model = ? AND verdict != '' ORDER BY id DESC LIMIT ?", (model["id"], JUDGED))]
        wanted = check(model["result"].get("normal", {}), answers, verdicts, values)
        with self.store.lock:
            open_now = {row["kind"]: row["id"] for row in self.store.rows("SELECT id, kind FROM alerts WHERE project = ? AND ended = ''", (project,))}
            for kind, number in open_now.items():
                if kind in wanted:
                    self.store.run("UPDATE alerts SET text = ? WHERE id = ?", (wanted[kind], number))
                else:
                    self.store.run("UPDATE alerts SET ended = ? WHERE id = ?", (now(), number))
            new = {kind: text for kind, text in wanted.items() if kind not in open_now}
            for kind, text in new.items():
                self.store.insert("alerts", project=project, model=model["id"], kind=kind, at=now(), text=text)
        if self.messenger:
            for kind, text in new.items():
                self.messenger.send({"project": self.library.project(project)["name"], "kind": kind, "at": now(), "text": text})
        return wanted

    def forget_old(self) -> int:
        limit = (datetime.now() - timedelta(days=self.settings.values()["keep_days"])).strftime(TIME)
        return self.store.run("DELETE FROM answers WHERE at < ?", (limit,))

    # ---------- Help with labelling ----------

    def suggest(self, photo: int, found: list[dict], limit: float, unsure: float):
        boxes = [{"class": item["class"], "box": item["box"]} for item in found if item["score"] >= limit]
        self.store.run("UPDATE photos SET suggested = ?, doubt = ? WHERE id = ? AND state = 'new'", (json.dumps(boxes), unsure, photo))

    def look_at_photo(self, number: int):
        """Let the live model draw boxes on a new photo. A person then only corrects them."""
        photo = self.library.photo(number)
        model = self.live_model(photo["project"])
        with Image.open(self.library.photos / photo["file"]) as image:
            found = self.ask(model, image.convert("RGB"))
        self.suggest(number, found, model["result"]["limit"], doubt(found, model["result"]["limit"]))

    def sort_photos(self, project: int) -> dict:
        """Look at all new photos in the background. Then the most difficult training photo comes first."""
        self.live_model(project)
        if self.sorting.get(project, {}).get("running"):
            raise Problem("The photos are already being sorted.", 409)
        numbers = [row["id"] for row in self.store.rows("SELECT id FROM photos WHERE project = ? AND state = 'new'", (project,))]
        state = self.sorting[project] = {"running": True, "done": 0, "all": len(numbers), "problem": ""}

        def work():
            try:
                for number in numbers:
                    try:
                        self.look_at_photo(number)
                    except Problem:                # the photo was deleted in the meantime
                        pass
                    state["done"] += 1
            except Exception as error:
                state["problem"] = f"The sorting stopped: {type(error).__name__}"
            state["running"] = False

        threading.Thread(target=work, daemon=True, name="sorting").start()
        return state
