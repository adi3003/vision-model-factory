"""Test photos, and a stand-in for the trained model."""
import io
import json
import time

import numpy as np
from PIL import Image

NORMAL = {"brightness": [float(value) for value in range(100, 150)], "contrast": [50.0] * 50, "sharpness": [20.0] * 50, "objects": [1] * 50, "score": [0.9] * 50}


def picture(seed: int, scale: int = 10, brightness: int = 0) -> Image.Image:
    """A pattern of 9 x 8 grey fields. Every seed looks different, and the same seed in another size looks the same."""
    fields = np.random.default_rng(seed).integers(20, 200, (8, 9), np.uint8) + np.uint8(brightness)
    return Image.fromarray(fields).resize((9 * scale, 8 * scale), Image.Resampling.NEAREST).convert("RGB")


def photo(seed: int, scale: int = 10, form: str = "PNG") -> bytes:
    output = io.BytesIO()
    picture(seed, scale).save(output, form)
    return output.getvalue()


def plain(brightness: int) -> bytes:
    """A photo with only one grey."""
    output = io.BytesIO()
    Image.new("RGB", (90, 80), (brightness,) * 3).save(output, "PNG")
    return output.getvalue()


class FakeModel:
    """Stands in for factory.model.Model. On bright photos it is sure, on dark ones its answer is close to the limit of 0.4."""

    def __init__(self, weights, size: int):
        self.weights, self.size = weights, size

    def find(self, image, lowest: float = 0.05) -> list[dict]:
        bright = np.asarray(image.convert("L")).mean() > 90
        return [{"class": 0, "score": 0.9 if bright else 0.45, "box": [0.1, 0.1, 0.5, 0.5]}, {"class": 0, "score": 0.06, "box": [0.6, 0.6, 0.9, 0.9]}]


def box(left: float, top: float, right: float, bottom: float, kind: int = 0, **more) -> dict:
    return {"class": kind, "box": [left, top, right, bottom], **more}


def labelled_project(factory, photos: int = 30) -> int:
    """A project with one class, and one box on every photo."""
    project = factory.library.add_project("Test", ["screw"])["id"]
    for seed in range(photos):
        factory.library.add_photo(project, photo(seed), f"{seed}.png", boxes=[box(0.1, 0.1, 0.5, 0.5)])
    factory.service.settings.save({"least_train": 10, "least_test": 2})
    return project


def add_model(factory, project: int, limit: float = 0.4) -> int:
    """A trained model without a training."""
    last = factory.store.row("SELECT COUNT(*) AS n FROM models")["n"]
    number = factory.store.insert("models", project=project, number=last + 1, state="ready", options="{}", created="2026-12-29 10:00:00", result=json.dumps({"limit": limit, "size": 640, "normal": NORMAL}))
    folder = factory.trainer.folder / str(number)
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(b"weights")
    return number


def wait_for(question, seconds: float = 20):
    """Wait until the question is answered with something that is true, and return it."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if answer := question():
            return answer
        time.sleep(0.05)
    raise AssertionError("This did not happen in time.")
