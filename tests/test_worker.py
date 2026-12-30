"""The steps around the training. Only the training itself and the model are stand-ins here."""
import json

from factory import worker
from tests.helpers import FakeModel, add_model, labelled_project, photo


def test_whole_job(factory, monkeypatch):
    project = labelled_project(factory)
    factory.service.go_live(add_model(factory, project))
    model, seen = factory.trainer.add(project), {}
    folder = factory.trainer.folder / str(model["id"])
    folder.mkdir()
    factory.trainer.write_job(model, folder)

    def fake_train(job, folder):
        seen.update({side: len(list((folder / "dataset/images" / side).iterdir())) for side in ("train", "val", "test")}, epochs=job["epochs"])
        (folder / "best.pt").write_bytes(b"weights")
        return folder / "best.pt", 3, "cpu"

    monkeypatch.setattr(worker, "train", fake_train)
    monkeypatch.setattr(worker, "Model", FakeModel)
    worker.main(folder)

    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert seen == {"train": 21, "val": 5, "test": 4, "epochs": 100}
    assert (result["limit"], result["rounds"], result["test"]["photos"], result["test"]["things"]) == (0.4, 3, 4, 4)
    assert (result["test"]["f1"], result["test"]["map50"], result["worst"]) == (1, 1, [])      # the stand-in always finds the box
    assert (result["compare"]["with"], result["compare"]["verdict"]) == (1, "not clear")       # it was compared with itself
    assert len(result["normal"]["brightness"]) == len(result["normal"]["objects"]) == 9        # the val and test photos
    assert not (folder / "dataset").exists() and len(list(factory.library.photos.iterdir())) == 30      # the photos themselves are still there


def test_photos_with_most_mistakes_come_first(factory, monkeypatch, tmp_path):
    project = factory.library.add_project("Test", ["screw"])["id"]
    for seed, (side, boxes) in enumerate([("train", 1), ("val", 1), ("test", 1), ("test", 3), ("test", 2)]):
        real = [{"class": 0, "box": [0.1, 0.1, 0.5, 0.5]}] + [{"class": 0, "box": [0.6 + 0.1 * place, 0, 0.65 + 0.1 * place, 0.1]} for place in range(boxes - 1)]
        factory.library.add_photo(project, photo(seed), f"{seed}.png", side=side, boxes=real)
    version = factory.library.freeze(project)
    folder = tmp_path / "job"
    folder.mkdir()
    (folder / "job.json").write_text(json.dumps({"version": str(factory.library.versions / f"{version['id']}.json"), "photos": str(factory.library.photos), "size": 640, "live": None}), encoding="utf-8")
    monkeypatch.setattr(worker, "train", lambda job, folder: (folder / "best.pt", 1, "cpu"))
    monkeypatch.setattr(worker, "Model", FakeModel)
    worker.main(folder)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert result["worst"] == [{"photo": 4, "wrong": 0, "missed": 2}, {"photo": 5, "wrong": 0, "missed": 1}] and "compare" not in result
    assert (result["test"]["right"], result["test"]["missed"], result["test"]["recall"]) == (3, 3, 0.5)
