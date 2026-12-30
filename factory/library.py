"""Projects, photos, labels and versions."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from factory import formats
from factory.metrics import overlap
from factory.photos import as_jpg, describe, fingerprint, read_photo
from factory.problem import Problem
from factory.settings import Settings
from factory.sides import SHARES, find_relative, furthest_behind
from factory.store import Store, now

MOST_BOXES = 500
SMALLEST = 0.002                     # of the photo. A smaller box is a slip of the mouse
UNCHANGED = 0.9                      # a suggestion that shares at least this much with the final box was good enough


class Library:
    def __init__(self, store: Store, settings: Settings, folder: Path):
        self.store, self.settings, self.photos, self.versions = store, settings, folder / "photos", folder / "versions"
        for place in (self.photos, self.versions):
            place.mkdir(parents=True, exist_ok=True)

    # ---------- Projects ----------

    def add_project(self, name: str, classes: list[str]) -> dict:
        if not isinstance(name, str) or not re.fullmatch(r"\w[\w .\-]{0,59}", name.strip()):
            raise Problem("A project name has 1 to 60 letters, digits, spaces, dots or dashes.")
        if self.store.row("SELECT id FROM projects WHERE name = ?", (name.strip(),)):
            raise Problem("There is already a project with this name.", 409)
        return self.project(self.store.insert("projects", name=name.strip(), classes=json.dumps(check_classes(classes))))

    def project(self, number: int) -> dict:
        row = self.store.row("SELECT * FROM projects WHERE id = ?", (number,))
        if not row:
            raise Problem("There is no such project.", 404)
        return {**row, "classes": json.loads(row["classes"])}

    def add_classes(self, project: int, names: list[str]) -> list[str]:
        """New classes go to the end. So the numbers in old labels and old models stay right."""
        old = self.project(project)["classes"]
        classes = check_classes([*old, *(name for name in names if name not in old)])
        self.store.run("UPDATE projects SET classes = ? WHERE id = ?", (json.dumps(classes), project))
        return classes

    def delete_project(self, number: int):
        self.project(number)
        photos = self.store.rows("SELECT file FROM photos WHERE project = ?", (number,))
        versions = self.store.rows("SELECT id FROM versions WHERE project = ?", (number,))
        with self.store.together():
            for table in ("answers", "models", "projects"):       # models point to versions, so they must go first
                self.store.run(f"DELETE FROM {table} WHERE {'id' if table == 'projects' else 'project'} = ?", (number,))
        for path in [*(self.photos / row["file"] for row in photos), *(self.versions / f"{row['id']}.json" for row in versions)]:
            path.unlink(missing_ok=True)

    # ---------- Photos ----------

    def photo(self, number: int) -> dict:
        row = self.store.row("SELECT * FROM photos WHERE id = ?", (number,))
        if not row:
            raise Problem("There is no such photo.", 404)
        return {**row, "boxes": json.loads(row["boxes"]), "suggested": json.loads(row["suggested"] or "[]"), "looked_at": bool(row["suggested"])}

    def add_photo(self, project: int, content: bytes, name: str, source: str = "upload", side: str | None = None, boxes: list | None = None, family_of: int | None = None) -> dict:
        """Save a photo and choose its side. Returns {"id", "result"}: added, double, or moved if the wished side was not possible.

        `family_of` is a photo of the same video or place, so both must be on the same side.
        """
        image = read_photo(content, name)
        data, mark = as_jpg(image), fingerprint(image)
        file = f"{project}-{hashlib.sha256(data).hexdigest()[:32]}.jpg"      # the same photo always gets the same name
        with self.store.lock:
            known = self.store.rows("SELECT id, file, fingerprint, family, side, state FROM photos WHERE project = ?", (project,))
            same = next((photo for photo in known if photo["file"] == file), None)
            if same and same["state"] != "removed":
                return {"id": same["id"], "result": "double"}
            relative = find_relative(mark, known) if self.settings.values()["look_alike"] else None
            leader = same or relative or next((photo for photo in known if photo["id"] == family_of), None)
            chosen = leader["side"] if leader else side or furthest_behind(Counter(photo["side"] for photo in known if photo["state"] != "removed"))
            if same:                       # it was removed before. An old model may have learned from it, so it comes back to its old side
                number = same["id"]
                self.store.run("UPDATE photos SET state = 'new', boxes = '[]', suggested = '' WHERE id = ?", (number,))
            else:
                (self.photos / file).write_bytes(data)
                number = self.store.insert(
                    "photos", project=project, file=file, name=name[:200], width=image.width, height=image.height, fingerprint=mark, family=0,
                    side=chosen, source=source, added=now(), **describe(image),
                )
                self.store.run("UPDATE photos SET family = ? WHERE id = ?", (leader["family"] if leader else number, number))
            if boxes is not None:
                self.store.run("UPDATE photos SET boxes = ?, state = 'labelled' WHERE id = ?", (json.dumps(boxes), number))
        return {"id": number, "result": "moved" if side and side != chosen else "added"}

    def add_archive(self, project: int, file) -> dict:
        """Add all photos of a ZIP file, with their labels if there are some."""
        report = Counter()
        with formats.open_archive(file) as archive:
            content = formats.read_archive(archive)
            if content.classes:
                numbers = {name: place for place, name in enumerate(self.add_classes(project, content.classes))}
            for item in content.items:
                boxes = None
                if item.boxes is not None:
                    boxes = [box for name, corners in item.boxes if (box := clean_box({"class": numbers[name], "box": corners}))]
                try:
                    report[self.add_photo(project, formats.photo_bytes(archive, item.path), item.path.rsplit("/", 1)[-1], "import", item.side, boxes)["result"]] += 1
                except Problem:
                    report["not readable"] += 1    # one broken photo must not stop the import of a thousand
        return {"form": content.form, **report}

    def remove_photo(self, number: int):
        """A photo that an old version uses stays on the disk, or nobody could repeat that training. It is not used any more."""
        photo = self.photo(number)
        if photo["frozen"]:
            self.store.run("UPDATE photos SET state = 'removed' WHERE id = ?", (number,))
        else:
            self.store.run("DELETE FROM photos WHERE id = ?", (number,))
            (self.photos / photo["file"]).unlink(missing_ok=True)

    # ---------- Labels ----------

    def next_photo(self, project: int) -> int | None:
        """Which photo should a person label now?

        Training photos: the one where the live model is most unsure, because the model learns most from it.
        Val and test photos: by chance. If we also took the difficult ones there, the test would not show the normal case any more.
        """
        waiting = {row["side"] for row in self.store.rows("SELECT DISTINCT side FROM photos WHERE project = ? AND state = 'new'", (project,))}
        if not waiting:
            return None
        done = {row["side"]: row["n"] for row in self.store.rows("SELECT side, COUNT(*) AS n FROM photos WHERE project = ? AND state = 'labelled' GROUP BY side", (project,))}
        side = furthest_behind(done, [side for side in SHARES if side in waiting])
        order = "doubt DESC, id" if side == "train" else "fingerprint"        # the fingerprint has nothing to do with the difficulty
        return self.store.row(f"SELECT id FROM photos WHERE project = ? AND state = 'new' AND side = ? ORDER BY {order} LIMIT 1", (project, side))["id"]

    def save_labels(self, number: int, boxes) -> dict:
        photo = self.photo(number)
        classes = self.project(photo["project"])["classes"]
        if not isinstance(boxes, list) or len(boxes) > MOST_BOXES:
            raise Problem(f"A photo can have at most {MOST_BOXES} boxes.")
        checked = []
        for box in boxes:
            if not isinstance(box, dict) or not isinstance(box.get("class"), int) or not 0 <= box["class"] < len(classes):
                raise Problem("Every box needs a class of this project.")
            clean = clean_box(box)
            if not clean:
                raise Problem("A box is too small, or its corners are wrong.")
            checked.append(clean)
        with self.store.together():
            self.store.run("UPDATE photos SET boxes = ?, state = 'labelled', suggested = '' WHERE id = ?", (json.dumps(checked), number))
            if photo["looked_at"]:                 # also if the model found nothing: then a person had to do everything
                self.store.insert("label_work", project=photo["project"], at=now(), **compare_work(photo["suggested"], checked))
        return self.photo(number)

    # ---------- Versions ----------

    def freeze(self, project: int, least_train: int = 1, least_test: int = 1) -> dict:
        """Make a copy of all labels that never changes. A model always belongs to one version, so every training can be repeated."""
        rows = self.store.rows("SELECT * FROM photos WHERE project = ? AND state = 'labelled' ORDER BY id", (project,))
        sides = Counter(row["side"] for row in rows)
        for side, least in (("train", least_train), ("val", least_test), ("test", least_test)):
            if sides[side] < least:
                raise Problem(f"There are {sides[side]} labelled photos on the side {side}, but {least} are needed. Please label more photos.", 409)
        classes = self.project(project)["classes"]
        photos = [{"id": row["id"], "file": row["file"], "side": row["side"], "boxes": json.loads(row["boxes"]), **{name: row[name] for name in ("brightness", "contrast", "sharpness")}} for row in rows]
        if not any(photo["boxes"] for photo in photos if photo["side"] == "train"):
            raise Problem("The training photos have no boxes yet.", 409)
        content = {"classes": classes, "photos": photos}
        text = json.dumps(content, sort_keys=True)
        hash_ = hashlib.sha256(text.encode()).hexdigest()[:16]
        last = self.store.row("SELECT * FROM versions WHERE project = ? ORDER BY number DESC LIMIT 1", (project,))
        if last and last["hash"] == hash_:
            return self.version(last["id"])        # nothing has changed, so no new version is needed
        with self.store.together():
            number = self.store.insert("versions", project=project, number=last["number"] + 1 if last else 1, created=now(), hash=hash_, summary=json.dumps(summary(content)))
            self.store.run("UPDATE photos SET frozen = 1 WHERE project = ? AND state = 'labelled'", (project,))
            (self.versions / f"{number}.json").write_text(text, encoding="utf-8")
        return self.version(number)

    def version(self, number: int) -> dict:
        row = self.store.row("SELECT * FROM versions WHERE id = ?", (number,))
        if not row:
            raise Problem("There is no such version.", 404)
        return {**row, "summary": json.loads(row["summary"])}

    def content(self, version: int) -> dict:
        return json.loads((self.versions / f"{version}.json").read_text(encoding="utf-8"))


def check_classes(names) -> list[str]:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise Problem("The classes must be a list of names.")
    names = [name.strip() for name in names if name.strip()]
    if len(names) > 100 or any(len(name) > 40 for name in names) or len(set(names)) != len(names):
        raise Problem("A project has at most 100 classes. Every name is used once and has at most 40 letters.")
    return names


def clean_box(item: dict) -> dict | None:
    """Cut the box at the border of the photo. Returns None if nothing useful is left."""
    corners = item.get("box")
    if not isinstance(corners, list) or len(corners) != 4 or not all(isinstance(value, (int, float)) and value == value for value in corners):
        return None
    left, top, right, bottom = (round(min(1.0, max(0.0, float(value))), 5) for value in corners)
    return {"class": item["class"], "box": [left, top, right, bottom]} if right - left >= SMALLEST and bottom - top >= SMALLEST else None


def compare_work(suggested: list[dict], final: list[dict]) -> dict[str, int]:
    """How much work did the suggestions save? kept: nothing to do. changed: moved, or another class. deleted and added: the model was wrong."""
    free, work = list(final), Counter(kept=0, changed=0, deleted=0)
    for item in suggested:
        best = max(free, key=lambda other: overlap(item["box"], other["box"]), default=None)
        share = overlap(item["box"], best["box"]) if best else 0
        if share < 0.5:
            work["deleted"] += 1
            continue
        free.remove(best)
        work["kept" if share >= UNCHANGED and best["class"] == item["class"] else "changed"] += 1
    return {**work, "added": len(free)}


def summary(content: dict) -> dict:
    """What is in a version: photos on each side, and things of each class on each side."""
    things = {name: dict.fromkeys(SHARES, 0) for name in content["classes"]}
    for photo in content["photos"]:
        for item in photo["boxes"]:
            things[content["classes"][item["class"]]][photo["side"]] += 1
    return {"photos": {side: sum(photo["side"] == side for photo in content["photos"]) for side in SHARES}, "things": things}
