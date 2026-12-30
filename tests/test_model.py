"""A real training with a real model. It needs ultralytics and some minutes: RUN_MODEL_TESTS=1 python -m pytest -m model"""
import io

import numpy as np
import pytest
from PIL import Image

from main import build
from tests.helpers import wait_for


def square(seed: int) -> tuple[bytes, list[dict]]:
    """A bright square on a dark, noisy ground."""
    chance = np.random.default_rng(seed)
    pixels = chance.integers(20, 70, (240, 320, 3), np.uint8)
    size, left, top = int(chance.integers(50, 110)), int(chance.integers(0, 200)), int(chance.integers(0, 120))
    pixels[top:top + size, left:left + size] = (240, 200, 40)
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, "PNG")
    return output.getvalue(), [{"class": 0, "box": [left / 320, top / 240, (left + size) / 320, (top + size) / 240]}]


@pytest.mark.model
def test_training_and_answer(tmp_path):
    _, library, trainer, service = build(tmp_path)
    service.settings.save({"start": "yolo26n.pt", "epochs": 2, "size": "320", "least_train": 10, "least_test": 2})
    project = library.add_project("Squares", ["square"])["id"]
    for seed in range(30):
        content, boxes = square(seed)
        library.add_photo(project, content, f"{seed}.png", boxes=boxes)
    trainer.start()
    try:
        number = trainer.add(project)["id"]
        model = wait_for(lambda: (row := trainer.model(number))["state"] not in ("waiting", "training") and row, seconds=900)
        assert model["state"] == "ready", model["message"]
        assert model["result"]["rounds"] == 2 and model["result"]["test"]["photos"] >= 2 and len(model["progress"]["rounds"]) == 2
        assert not (trainer.folder / str(number) / "dataset").exists()
        reply = service.answer(project, square(99)[0])
        assert reply["ms"] > 0 and all(0 <= value <= 1 for thing in reply["things"] for value in thing["box"])
        service.settings.save({"start": "live model", "epochs": 1})
        second = trainer.add(project)["id"]
        model = wait_for(lambda: (row := trainer.model(second))["state"] not in ("waiting", "training") and row, seconds=900)
        assert model["state"] == "ready", model["message"]
        assert model["result"]["compare"]["with"] == 1
    finally:
        trainer.close()
        library.store.close()
