import json
from zipfile import ZipFile

import pytest

from factory.problem import Problem
from factory.sample import PHOTOS, WEIGHTS, add_sample
from tests.helpers import photo


def test_sample_project_has_labels_and_a_live_model(factory, tmp_path):
    with ZipFile(tmp_path / "photos.zip", "w") as archive:
        archive.writestr("data.yaml", "names: [cell]")
        for seed, side in enumerate(("train", "val", "test")):
            archive.writestr(f"images/{side}/{seed}.png", photo(seed))
            archive.writestr(f"labels/{side}/{seed}.txt", "0 0.5 0.5 0.2 0.2")
    with ZipFile(tmp_path / "new.zip", "w") as archive:
        archive.writestr("images/train/9.png", photo(9))
    (tmp_path / "cells.pt").write_bytes(b"weights")
    (tmp_path / "cells.json").write_text(json.dumps({"limit": 0.4, "size": 640, "normal": {}}), encoding="utf-8")
    project = add_sample(factory.library, factory.service, tmp_path / "photos.zip", tmp_path / "new.zip", tmp_path / "cells.pt")
    assert project["classes"] == ["cell"] and factory.trainer.weights(project["live_model"]).read_bytes() == b"weights"
    assert {row["side"] for row in factory.store.rows("SELECT side FROM photos WHERE state = 'labelled'")} == {"train", "val", "test"}
    assert factory.store.row("SELECT name, side FROM photos WHERE state = 'new'") == {"name": "9.png", "side": "train"}
    with pytest.raises(Problem, match="already a project"):
        add_sample(factory.library, factory.service, tmp_path / "photos.zip", tmp_path / "new.zip", tmp_path / "cells.pt")


def test_missing_sample_is_explained(factory, tmp_path):
    with pytest.raises(Problem, match="README"):
        add_sample(factory.library, factory.service, tmp_path / "nothing.zip")


@pytest.mark.skipif(not PHOTOS.exists() or not WEIGHTS.exists(), reason="the sample is made on Kaggle")
def test_the_real_sample(factory):
    project = add_sample(factory.library, factory.service)
    assert sorted(project["classes"]) == ["Platelets", "RBC", "WBC"] and project["live_model"]
    counts = {row["side"]: row["n"] for row in factory.store.rows("SELECT side, COUNT(*) AS n FROM photos WHERE state = 'labelled' GROUP BY side")}
    assert set(counts) == {"train", "val", "test"} and min(counts.values()) >= 5
