"""The measurements behind the numbers in the README. They use the real parts of the factory, not copies of them.

A miss is a wrong or unexpected answer. It is printed as input, expected, got, and it is part of the numbers. A problem is an error in the program.
"""
import io
import json
import os
import queue
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageEnhance, ImageFilter

import cells_data
from factory.formats import yolo_files
from factory.metrics import add, compare, counts, judge, scores
from factory.model import Model
from factory.photos import describe
from factory.trainer import WORKER
from factory.watch import SIGNS, check
from factory.worker import FOR_THE_CURVE
from factory.worker import test as test_model
from main import build

ROOT = Path(__file__).resolve().parent.parent
FIRST, MORE = 40, 40                 # labelled photos at the beginning, and photos that are labelled in the next round
WINDOW = 50                          # photos of users that are compared, the default of the settings
IN_SAMPLE = {"train": 32, "val": 10, "test": 14}
NEW_IN_SAMPLE = 8
misses, problems, writing = [], [], threading.Lock()


def say(text: str):
    with writing:                    # two trainings write at the same time
        print(text, flush=True)


def miss(source: str, expected, got):
    misses.append({"input": source, "expected": expected, "got": got})
    say(f"  MISS | input: {source} | expected: {expected} | got: {got}")


def percent(part: float, whole: float) -> float | None:
    return round(100 * part / whole, 1) if whole else None


# ---------- A factory with the public photos ----------

class Cells:
    """A factory in a temporary folder with all photos of BCCD. The true labels are also kept here, to play the person who labels."""

    def __init__(self, name: str = "", gpu: int = 0):
        self.name, self.folder = name, Path(tempfile.mkdtemp(prefix="vision-factory-"))
        command = WORKER if os.name == "nt" else ["env", f"CUDA_VISIBLE_DEVICES={gpu}", *WORKER]
        _, self.library, self.trainer, self.service = build(self.folder, command=command)
        self.store = self.library.store
        self.project = self.library.add_project("Blood cells", [])["id"]
        self.imported = self.library.add_archive(self.project, cells_data.archive())
        rows = self.store.rows("SELECT id, side, boxes FROM photos")
        self.truth = {row["id"]: json.loads(row["boxes"]) for row in rows}
        self.sides = {side: [row["id"] for row in rows if row["side"] == side] for side in ("train", "val", "test")}
        self.trainer.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.trainer.close()
        self.store.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def train(self, what: str) -> dict:
        """Start a training like a click on the page, and wait for its end."""
        number, last = self.trainer.add(self.project)["id"], None
        while (model := self.trainer.model(number))["state"] in ("waiting", "training"):
            epoch = model["progress"].get("epoch", 0)
            if epoch != last and epoch % 5 == 0 and epoch:
                last = epoch
                say(f"{self.name}, {what}: round {epoch} of at most {model['progress']['epochs']}, AP50 on val {model['progress']['rounds'][-1]['map50']:.3f}")
            time.sleep(1)
        if model["state"] != "ready":
            raise RuntimeError(f"{self.name}, {what}: {model['message']}\n{(self.trainer.folder / str(number) / 'log.txt').read_text(encoding='utf-8', errors='replace')[-3000:]}")
        time.sleep(2)                # the model goes live right after it is ready
        say(f"{self.name}, {what}: F1 on the test photos {model['result']['test']['f1']}, after {model['result']['seconds']} seconds. {json.dumps(model['result'].get('compare'))}")
        return model

    def label(self, numbers: list[int]) -> dict:
        """Give the true labels to these photos. Returns how much of the suggestions had to be changed."""
        self.store.run("DELETE FROM label_work")
        for number in numbers:
            self.library.save_labels(number, self.truth[number])
        return self.store.row("SELECT COUNT(*) AS photos, SUM(kept) AS kept, SUM(changed) AS changed, SUM(deleted) AS deleted, SUM(added) AS added FROM label_work")

    def forget_labels(self, numbers: list[int], suggested: dict[int, str]):
        for number in numbers:
            self.store.run("UPDATE photos SET state = 'new', boxes = '[]', suggested = ? WHERE id = ?", (suggested.get(number, ""), number))

    def version_photos(self, side: str) -> list[dict]:
        content = self.library.content(self.library.freeze(self.project)["id"])
        return [photo for photo in content["photos"] if photo["side"] == side]


# ---------- 1. Import, split, and writing and reading of a version ----------

def check_import() -> dict:
    began = time.time()
    with Cells("import") as cells:
        seconds, store = time.time() - began, cells.store
        families = store.rows("SELECT family, COUNT(*) AS photos, COUNT(DISTINCT side) AS sides FROM photos GROUP BY family")
        for family in families:
            if family["sides"] > 1:
                problems.append(f"import: the family {family['family']} is on {family['sides']} sides")
        # Write everything as a YOLO dataset, read this one again, and compare every box.
        content, target = cells.library.content(cells.library.freeze(cells.project)["id"]), cells.folder / "again.zip"
        with ZipFile(target, "w", ZIP_STORED) as archive:
            for name, source in yolo_files(content, cells.library.photos):
                archive.writestr(name, source) if isinstance(source, str) else archive.write(source, name)
        copy = cells.library.add_project("Copy", [])["id"]
        report, same, boxes = cells.library.add_archive(copy, target), 0, 0
        again = {int(row["name"].split(".")[0]): (row["side"], json.loads(row["boxes"])) for row in store.rows("SELECT name, side, boxes FROM photos WHERE project = ?", (copy,))}
        for photo in content["photos"]:
            side, got = again.get(photo["id"], ("missing", []))
            boxes += len(photo["boxes"])
            right = sum(one["class"] == other["class"] and max(abs(a - b) for a, b in zip(one["box"], other["box"])) < 0.0001 for one, other in zip(photo["boxes"], got))
            same += right
            if side != photo["side"] or right != len(photo["boxes"]) or len(got) != right:
                miss(f"photo {photo['id']}, written as YOLO and read again", f"{photo['side']}, {len(photo['boxes'])} boxes", f"{side}, {right} equal boxes of {len(got)}")
        result = {
            "photos": len(cells.truth), "seconds": round(seconds, 1), "import": cells.imported, "sides": {side: len(numbers) for side, numbers in cells.sides.items()},
            "families_with_more_than_one_photo": sum(family["photos"] > 1 for family in families), "families_on_two_sides": sum(family["sides"] > 1 for family in families),
            "written_and_read_again": {"report": report, "boxes": boxes, "equal": same},
        }
    if same != boxes:
        problems.append("import: some boxes are different after writing and reading")
    say(str(result))
    return result


# ---------- 2. Trainings: the sample model, the gate, and which photos to label next ----------

def full_chain(gpu: int, quick: bool) -> dict:
    """All labels, then the same with another seed, then wrong labels. Does the gate make the right decisions?"""
    with Cells("all photos", gpu) as cells:
        cells.service.settings.save({"epochs": 6 if quick else 50, "patience": 15, "size": "640", "auto_live": True})
        first = cells.train("true labels")
        save_sample(cells, first)
        second = cells.train("true labels, another seed")
        live = cells.library.project(cells.project)["live_model"]
        spoiled = spoil_labels(cells)
        third = cells.train("wrong labels")
        now_live = cells.library.project(cells.project)["live_model"]
        verdict = third["result"]["compare"]["verdict"]
        if verdict != "worse" or now_live != live:
            miss(f"model trained with {spoiled['wrong_percent']}% wrong or missing labels", "worse, and it does not go live", f"{verdict}, live is model {now_live}")
        if second["result"]["compare"]["verdict"] != "not clear":
            miss("the same labels with another seed", "not clear", second["result"]["compare"])
        photos = cells.version_photos("test")         # the test labels were never spoiled
        per_photo = []
        for model in (first, second):
            judged = test_model(Model(cells.trainer.weights(model["id"]), model["result"]["size"]), photos, cells.library.photos)
            per_photo.append([counts(one, model["result"]["limit"]) for one in judged])
        return {
            "sample_model": {**{name: first["result"][name] for name in ("limit", "size", "device", "rounds", "seconds", "test")}, "megabytes": round(cells.trainer.weights(first["id"]).stat().st_size / 1e6, 1)},
            "another_seed": second["result"]["compare"], "wrong_labels": {**spoiled, **third["result"]["compare"], "went_live": now_live == third["id"]}, "gate": check_gate(*per_photo, 100 if quick else 400),
        }


def spoil_labels(cells: Cells, seed: int = 0) -> dict:
    """Every third training label is lost, and every fifth one of the others gets the wrong class. Val and test stay as they are."""
    chance, classes, total, wrong = random.Random(seed), len(cells.library.project(cells.project)["classes"]), 0, 0
    for number in cells.sides["train"]:
        boxes = []
        for item in cells.truth[number]:
            total += 1
            if chance.random() < 1 / 3:
                wrong += 1
                continue
            if chance.random() < 0.2:
                wrong += 1
                item = {**item, "class": (item["class"] + chance.randrange(1, classes)) % classes}
            boxes.append(item)
        cells.library.save_labels(number, boxes)
    return {"labels": total, "wrong_percent": percent(wrong, total)}


def check_gate(one: list, other: list, rounds: int) -> dict:
    """How often is the gate wrong? The two models had the same labels, so nobody is really better.

    Equal models: for every test photo, a coin decides which model answers for "old" and which one for "new". The right verdict is always "not clear".
    Worse models: the same model, but a part of its right answers is taken away. The right verdict is "worse".
    """
    chance, result = random.Random(0), {"rounds": rounds}
    verdicts = Counter()
    for _ in range(rounds):
        pairs = [(a, b) if chance.random() < 0.5 else (b, a) for a, b in zip(one, other)]
        verdicts[compare([pair[0] for pair in pairs], [pair[1] for pair in pairs])["verdict"]] += 1
    result["equal_models_called_better_percent"] = percent(verdicts["better"], rounds)
    result["equal_models_called_worse_percent"] = percent(verdicts["worse"], rounds)
    result["worse_models_noticed"] = []
    for lost in (0.01, 0.02, 0.03, 0.05, 0.1):
        noticed = 0
        for _ in range(rounds):
            weaker = []
            for right, wrong, missed in one:
                gone = sum(chance.random() < lost for _ in range(right))
                weaker.append((right - gone, wrong, missed + gone))
            noticed += compare(one, weaker)["verdict"] == "worse"
        result["worse_models_noticed"].append({"answers_taken_away_percent": round(100 * lost), "called_worse_percent": percent(noticed, rounds)})
    say(str(result))
    return result


def one_repeat(repeat: int, gpu: int, quick: bool) -> dict:
    """Label 40 photos and train. Then label 40 more: the most doubtful ones, or 40 by chance. Which model is better?"""
    with Cells(f"repeat {repeat + 1}", gpu) as cells:
        cells.service.settings.save({"epochs": 5 if quick else 30, "patience": 30, "size": "480"})
        chance = random.Random(repeat)
        order = chance.sample(cells.sides["train"], len(cells.sides["train"]))
        cells.forget_labels(order[FIRST:], {})
        start = cells.train(f"{FIRST} photos")
        cells.service.sort_photos(cells.project)
        while (state := cells.service.sorting[cells.project])["running"]:
            time.sleep(0.5)
        if state["problem"] or state["done"] != len(order) - FIRST:
            raise RuntimeError(f"sorting: {state}")
        suggested = {row["id"]: row["suggested"] for row in cells.store.rows("SELECT id, suggested FROM photos WHERE state = 'new'")}
        doubtful = [row["id"] for row in cells.store.rows("SELECT id FROM photos WHERE state = 'new' ORDER BY doubt DESC, id LIMIT ?", (MORE,))]
        if cells.library.next_photo(cells.project) != doubtful[0]:
            miss("which photo is labelled next", doubtful[0], cells.library.next_photo(cells.project))
        by_chance = chance.sample(order[FIRST:], MORE)
        answer = {"repeat": repeat + 1, "in_both_groups": len({*doubtful} & {*by_chance}), "start": start["result"]["test"]}
        for name, numbers in (("doubtful", doubtful), ("by_chance", by_chance)):
            work = cells.label(numbers)
            answer[name] = {"test": cells.train(f"{FIRST} photos and {MORE} {name.replace('_', ' ')}")["result"]["test"], "label_work": work}
            cells.forget_labels(numbers, suggested)
        return answer


def learn(quick: bool) -> dict:
    """All trainings. With two graphics cards, two of them run at the same time."""
    import torch
    from ultralytics import YOLO

    for name in ("yolo26s.pt", "yolo26n.pt"):         # once and before all others, or two trainings would write the same file
        YOLO(name)
    cards = queue.Queue()
    for number in range(max(1, torch.cuda.device_count())):
        cards.put(number)

    def run(name: str, work, *values):
        card = cards.get()
        try:
            return work(*values, card, quick)
        except Exception as error:
            traceback.print_exc()
            problems.append(f"{name}: {type(error).__name__}: {str(error)[:300]}")
        finally:
            cards.put(card)

    with ThreadPoolExecutor(cards.qsize()) as pool:
        chain = pool.submit(run, "all photos", full_chain)
        repeats = [pool.submit(run, f"repeat {repeat + 1}", one_repeat, repeat) for repeat in range(1 if quick else 3)]
        chain, repeats = chain.result(), [answer for repeat in repeats if (answer := repeat.result())]
    result = {"trainings_with_all_photos": chain, "repeats": repeats}
    if repeats:
        result["average_f1"] = {name: round(statistics.mean((answer[name] if name == "start" else answer[name]["test"])["f1"] or 0 for answer in repeats), 4) for name in ("start", "doubtful", "by_chance")}
        for group in ("doubtful", "by_chance"):
            work = Counter()
            for answer in repeats:
                work.update({name: value or 0 for name, value in answer[group]["label_work"].items()})
            boxes = work["kept"] + work["changed"] + work["added"]
            result[f"label_work_{group}"] = {**work, "boxes": boxes, "nothing_to_do_percent": percent(work["kept"], boxes)}
    say(str({name: value for name, value in result.items() if name != "trainings_with_all_photos"}))
    return result


def save_sample(cells: Cells, model: dict):
    """The files for "Load the sample": photos with labels, a few without, and the trained model."""
    samples, weights, chance = ROOT / "samples", ROOT / "weights", random.Random(0)
    for folder in (samples, weights):
        folder.mkdir(exist_ok=True)
    shutil.copyfile(cells.trainer.weights(model["id"]), weights / "blood-cells.pt")
    result = {**{name: value for name, value in model["result"].items() if name != "compare"}, "worst": []}       # the numbers of the photos are not the same there
    (weights / "blood-cells.json").write_text(json.dumps(result), encoding="utf-8")
    content = cells.library.content(model["version"])
    photos = {side: chance.sample([photo for photo in content["photos"] if photo["side"] == side], len(cells.sides[side])) for side in IN_SAMPLE}
    chosen = {**content, "photos": [photo for side, count in IN_SAMPLE.items() for photo in photos[side][:count]]}
    with ZipFile(samples / "blood-cells.zip", "w", ZIP_STORED) as archive:
        for name, source in yolo_files(chosen, cells.library.photos):
            archive.writestr(name, source) if isinstance(source, str) else archive.write(source, name)
    # The model has not learned from the val photos. So its suggestions for them are as good as for photos of your own, and not better.
    with ZipFile(samples / "blood-cells-new.zip", "w", ZIP_STORED) as archive:
        for photo in photos["val"][IN_SAMPLE["val"]:][:NEW_IN_SAMPLE]:
            archive.write(cells.library.photos / photo["file"], f"images/train/{photo['id']}.jpg")
    (samples / "BCCD-LICENSE.txt").write_bytes(cells_data.licence())


# ---------- 3. Does the factory notice when the photos of the users change? ----------

CHANGES = {
    "no change": lambda image: image,
    "10% darker": lambda image: ImageEnhance.Brightness(image).enhance(0.9),
    "20% darker": lambda image: ImageEnhance.Brightness(image).enhance(0.8),
    "40% darker": lambda image: ImageEnhance.Brightness(image).enhance(0.6),
    "20% less contrast": lambda image: ImageEnhance.Contrast(image).enhance(0.8),
    "a little blurred": lambda image: image.filter(ImageFilter.GaussianBlur(1)),
    "much blurred": lambda image: image.filter(ImageFilter.GaussianBlur(3)),
    "no colours": lambda image: image.convert("L").convert("RGB"),
    "zoomed out to a half": lambda image: smaller(image),
}


def smaller(image: Image.Image) -> Image.Image:
    """The same photo in half the size, in the middle of a plain ground. As if the camera was moved away."""
    ground = Image.new("RGB", image.size, tuple(int(value) for value in image.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))))
    half = image.resize((image.width // 2, image.height // 2))
    ground.paste(half, (image.width // 4, image.height // 4))
    return ground


def moved_boxes(boxes: list[dict]) -> list[dict]:
    return [{**item, "box": [0.25 + value / 2 for value in item["box"]]} for item in boxes]


def check_watching(rounds: int) -> dict:
    """The model has never learned from the val and test photos. We draw 50 of them again and again, and say that these are the photos of the users.
    All others are the normal photos. Then we change the 50 photos. An alert without a change is a false alarm."""
    result, weights = {}, ROOT / "weights/blood-cells.pt"
    about = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    model, limit, rows, points = Model(weights, about["size"]), about["limit"], {}, {}
    with Cells("watching") as cells:
        photos = cells.version_photos("val") + cells.version_photos("test")
        for name, change in CHANGES.items():
            rows[name], judged = [], []
            for photo in photos:
                with Image.open(cells.library.photos / photo["file"]) as image:
                    changed = change(image.convert("RGB"))
                found = model.find(changed, FOR_THE_CURVE)
                sure = [item["score"] for item in found if item["score"] >= limit]
                rows[name].append({**describe(changed), "objects": len(sure), "score": sum(sure) / len(sure) if sure else None, "ms": 0})
                if photo["side"] == "test":
                    judged.append(judge(found, moved_boxes(photo["boxes"]) if name.startswith("zoomed") else photo["boxes"]))
            points[name] = scores(*add(counts(one, limit) for one in judged))["f1"]
    chance, values = random.Random(0), {"window": WINDOW, "slow_ms": 1e9, "wrong_percent": 100}
    for name in CHANGES:
        noticed = 0
        for _ in range(rounds):
            order = chance.sample(range(len(photos)), len(photos))
            normal = {sign: [value for place in order[WINDOW:] if (value := rows["no change"][place][sign]) is not None] for sign in SIGNS}
            noticed += bool(check(normal, [rows[name][place] for place in order[:WINDOW]], [], values))
        result[name] = {"f1_on_the_test_photos": points[name], "windows": rounds, "alerts_percent": percent(noticed, rounds)}
        say(f"{name}: {result[name]}")
    return {"photos": len(photos), "changes": result}


# ---------- 4. The running program ----------

class App:
    """The real program in its own process. Its database is in a temporary folder."""

    def __init__(self, port: int = 9304, **env):
        import httpx

        self.port, self.data, self.env = port, Path(tempfile.mkdtemp(prefix="vision-factory-")), env
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300)

    def __enter__(self):
        self.server = subprocess.Popen([sys.executable, "main.py", "--no-browser", "--port", str(self.port)], cwd=ROOT, env={**os.environ, "DATA_DIR": str(self.data), **self.env})
        for _ in range(120):
            if self.server.poll() is not None:
                raise RuntimeError("the program stopped while starting. Its error is printed above.")
            try:
                self.client.get("/api/health")
                return self
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("the program did not answer within 60 seconds")

    def __exit__(self, *_):
        self.server.terminate()
        try:
            self.server.wait(30)
        except subprocess.TimeoutExpired:
            self.server.kill()
        self.client.close()
        shutil.rmtree(self.data, ignore_errors=True)

    def ask(self, method: str, path: str, **options):
        reply = self.client.request(method, f"/api/{path}", **options)
        if reply.status_code not in (200, 201):
            raise RuntimeError(f"{method} {path}: {reply.status_code}: {reply.text[:300]}")
        return reply.json()

    def predict(self, project: int, photo: bytes) -> dict:
        return self.ask("POST", f"projects/{project}/predict", files={"file": ("photo.jpg", photo)})


def check_answers(count: int) -> dict:
    """How long does an answer take on a computer without a graphics card? It is measured from outside, like another program sees it."""
    with App(CUDA_VISIBLE_DEVICES="") as app:
        project, times, inside, things = app.ask("POST", "sample")["id"], [], [], 0
        photos = cells_data.photos("test")[:count]
        began = time.perf_counter()
        app.predict(project, photos[0])                # the first answer also loads the model
        loading = time.perf_counter() - began
        for photo in photos:
            began = time.perf_counter()
            reply = app.predict(project, photo)
            times.append(1000 * (time.perf_counter() - began))
            inside.append(reply["ms"])
            things += len(reply["things"])
    if not things:
        problems.append("answers: the live model found nothing on all photos")
    result = {
        "photos": len(photos), "things_found": things, "first_answer_seconds": round(loading, 1), "middle_ms": round(statistics.median(times)),
        "19_of_20_are_faster_than_ms": round(sorted(times)[int(0.95 * (len(times) - 1))]), "model_alone_middle_ms": round(statistics.median(inside)),
    }
    say(str(result))
    return result


def darker(photo: bytes, share: float = 0.55) -> bytes:
    output = io.BytesIO()
    ImageEnhance.Brightness(Image.open(io.BytesIO(photo)).convert("RGB")).enhance(share).save(output, "JPEG", quality=92)
    return output.getvalue()


def save_misses(folder: Path):
    (folder / "misses.json").write_text(json.dumps(misses, indent=1), encoding="utf-8")
