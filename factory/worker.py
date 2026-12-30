"""Train and test one model. This runs in its own process, so a crash or a full memory cannot stop the web page, and a person can end it.

    python -m factory.worker <folder>      reads job.json there, writes progress.json, best.pt and result.json

Order: write the photos as a YOLO dataset, train, choose the limit on the val photos, test on the test photos, and compare with
the live model on the same test photos. The training never sees the test photos.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

from factory.formats import yolo_files
from factory.metrics import best_limit, compare, counts, judge, report
from factory.model import Model

FOR_THE_CURVE = 0.01                 # the test also needs weak answers, to draw the whole curve of precision and recall


def save(path: Path, content: dict):
    """Write next to the file and then swap. So nobody ever reads half a file."""
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(content), encoding="utf-8")
    for _ in range(40):
        try:
            os.replace(draft, path)
            return
        except PermissionError:                  # Windows: the page is reading the file right now
            time.sleep(0.05)
    raise PermissionError(f"{path} could not be written.")


def write_dataset(content: dict, photos: Path, folder: Path):
    for name, source in yolo_files(content, photos):
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, str):
            target.write_text(source, encoding="utf-8")
            continue
        try:
            os.link(source, target)              # a second name for the same file, so it needs no space
        except OSError:                          # another disk
            shutil.copyfile(source, target)


def train(job: dict, folder: Path) -> tuple[Path, int, str]:
    """Returns the best weights, the number of rounds, and the device."""
    import torch
    from ultralytics import YOLO

    model, rounds, trained = YOLO(job["start"]), [], set()

    def tell(trainer):
        # The library calls this once more at the end, for the last check of the best weights. That is not a round.
        if trainer.epoch + 1 not in trained or rounds and rounds[-1]["epoch"] == trainer.epoch + 1:
            return
        numbers = {name.split("/")[-1]: float(value) for name, value in (trainer.metrics or {}).items()}
        rounds.append({"epoch": trainer.epoch + 1, "map50": round(numbers.get("mAP50(B)", 0), 4)})
        save(folder / "progress.json", {"stage": "training", "epoch": trainer.epoch + 1, "epochs": trainer.epochs, "rounds": rounds})

    model.add_callback("on_train_epoch_end", lambda trainer: trained.add(trainer.epoch + 1))
    model.add_callback("on_fit_epoch_end", tell)
    model.train(
        data=str(folder / "dataset/data.yaml"), epochs=job["epochs"], patience=job["patience"], imgsz=job["size"], seed=job["seed"],
        project=str(folder), name="run", exist_ok=True, plots=False, workers=min(4, os.cpu_count() or 1), verbose=False,
    )
    shutil.move(model.trainer.best, folder / "best.pt")
    device = model.trainer.device
    return folder / "best.pt", len(rounds), torch.cuda.get_device_name(device) if device.type == "cuda" else "the processor"


def test(model, photos: list[dict], place: Path) -> list[dict]:
    """Judge every photo. Also remember what the answers look like, for the later comparison with the photos of the users."""
    results = []
    for photo in photos:
        with Image.open(place / photo["file"]) as image:
            found = model.find(image.convert("RGB"), FOR_THE_CURVE)
        results.append({**judge(found, photo["boxes"]), "photo": photo["id"], **{name: photo[name] for name in ("brightness", "contrast", "sharpness")}})
    return results


def normal_day(results: list[dict], limit: float) -> dict[str, list]:
    """How bright, how sharp, how many things and how sure: on photos that were not used for training. Later answers are compared with this."""
    sure = [[score for _, score, _ in one["answers"] if score >= limit] for one in results]
    normal = {name: [one[name] for one in results] for name in ("brightness", "contrast", "sharpness")}
    return {**normal, "objects": [len(scores) for scores in sure], "score": [round(sum(scores) / len(scores), 4) for scores in sure if scores]}


def main(folder: Path):
    began, job = time.time(), json.loads((folder / "job.json").read_text(encoding="utf-8"))
    content, place = json.loads(Path(job["version"]).read_text(encoding="utf-8")), Path(job["photos"])
    sides = {side: [photo for photo in content["photos"] if photo["side"] == side] for side in ("val", "test")}
    save(folder / "progress.json", {"stage": "preparing", "rounds": []})
    write_dataset(content, place, folder / "dataset")
    weights, rounds, device = train(job, folder)

    done = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    save(folder / "progress.json", {**done, "stage": "testing"})
    model = Model(weights, job["size"])
    val, tested = test(model, sides["val"], place), test(model, sides["test"], place)
    limit = best_limit(val)
    result = {
        "limit": limit, "size": job["size"], "device": device, "rounds": rounds, "test": report(tested, limit, content["classes"]), "normal": normal_day(val + tested, limit),
        # Photos where model and labels disagree most. Often the label is wrong and not the model.
        "worst": sorted(({"photo": one["photo"], "wrong": wrong, "missed": missed} for one in tested for _, wrong, missed in [counts(one, limit)] if wrong + missed), key=lambda one: -one["wrong"] - one["missed"])[:12],
    }
    if job["live"]:
        live = test(Model(job["live"]["weights"], job["live"]["size"]), sides["test"], place)
        result["compare"] = {"with": job["live"]["number"], **compare([counts(one, job["live"]["limit"]) for one in live], [counts(one, limit) for one in tested])}
    shutil.rmtree(folder / "dataset", ignore_errors=True)
    shutil.rmtree(folder / "run", ignore_errors=True)
    save(folder / "result.json", {**result, "seconds": round(time.time() - began)})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
