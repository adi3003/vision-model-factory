"""The sample project: photos of blood cells with labels, and a model that was trained on Kaggle. So everything can be tried without a GPU."""
import json
import shutil
from pathlib import Path

from factory.library import Library
from factory.problem import Problem
from factory.service import Service
from factory.store import now

ROOT = Path(__file__).resolve().parent.parent
PHOTOS, NEW_PHOTOS = ROOT / "samples" / "blood-cells.zip", ROOT / "samples" / "blood-cells-new.zip"       # the second one has no labels, to try the page Label
WEIGHTS = ROOT / "weights" / "blood-cells.pt"


def add_sample(library: Library, service: Service, photos: Path = PHOTOS, new_photos: Path = NEW_PHOTOS, weights: Path = WEIGHTS) -> dict:
    if not photos.exists():
        raise Problem("The sample is missing. The README says how it is made.", 404)
    project = library.add_project("Blood cells", [])["id"]
    library.add_archive(project, photos)
    if new_photos.exists():
        library.add_archive(project, new_photos)
    if weights.exists():
        result = weights.with_suffix(".json").read_text(encoding="utf-8")
        number = library.store.insert(
            "models", project=project, number=1, state="ready", options=json.dumps({"start": "yolo26s.pt, trained on Kaggle"}), result=result, created=now(), finished=now(),
        )
        service.trainer.weights(number).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weights, service.trainer.weights(number))
        service.go_live(number)
    return library.project(project)
