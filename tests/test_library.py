import io
import json
from zipfile import ZipFile

import pytest

from factory.library import clean_box, compare_work
from factory.problem import Problem
from factory.sides import SHARES
from tests.helpers import box, labelled_project, photo


def test_same_photo_is_added_only_once(factory):
    library = factory.library
    project = library.add_project("Test", ["screw"])["id"]
    first = library.add_photo(project, photo(1), "a.png")
    assert first["result"] == "added"
    assert library.add_photo(project, photo(1), "b.png") == {"id": first["id"], "result": "double"}
    other = library.add_project("Other", [])["id"]
    assert library.add_photo(other, photo(1), "a.png")["result"] == "added"       # every project has its own files
    library.delete_project(other)
    assert (library.photos / library.photo(first["id"])["file"]).exists()


def test_a_family_always_stays_on_one_side(factory):
    """200 photos, and later each of them again in another size. No family may be on two sides."""
    library = factory.library
    project = library.add_project("Test", ["screw"])["id"]
    for scale in (10, 14):
        for seed in range(200):
            library.add_photo(project, photo(seed, scale), f"{seed}.png")
    rows = factory.store.rows("SELECT family, side FROM photos")
    assert len(rows) == 400 and len({row["family"] for row in rows}) == 200
    assert len({(row["family"], row["side"]) for row in rows}) == 200


def test_side_of_an_import_is_kept_unless_a_similar_photo_is_on_another_side(factory):
    library = factory.library
    project = library.add_project("Test", ["screw"])["id"]
    assert library.photo(library.add_photo(project, photo(1), "a.png", side="test")["id"])["side"] == "test"
    moved = library.add_photo(project, photo(1, scale=14), "b.png", side="train")
    assert moved["result"] == "moved" and library.photo(moved["id"])["side"] == "test"
    factory.service.settings.save({"look_alike": False})
    assert library.photo(library.add_photo(project, photo(1, scale=16), "c.png", side="train")["id"])["side"] == "train"


def test_photos_of_one_video_stay_together(factory):
    library = factory.library
    project = library.add_project("Test", [])["id"]
    first = library.add_photo(project, photo(1), "1.png")["id"]
    others = [library.add_photo(project, photo(seed), f"{seed}.png", family_of=first)["id"] for seed in range(2, 12)]
    assert {library.photo(number)["family"] for number in others} == {first}


def test_removed_photo_comes_back_to_its_old_side(factory):
    """An old model may have learned from it, so it must never become a test photo."""
    library, project = factory.library, labelled_project(factory)
    library.freeze(project)
    number = factory.store.row("SELECT id FROM photos WHERE side = 'train'")["id"]
    seed = int(library.photo(number)["name"].removesuffix(".png"))
    library.remove_photo(number)
    assert library.photo(number)["state"] == "removed" and (library.photos / library.photo(number)["file"]).exists()
    assert library.add_photo(project, photo(seed), "again.png", side="test") == {"id": number, "result": "moved"}
    assert (library.photo(number)["side"], library.photo(number)["state"], library.photo(number)["boxes"]) == ("train", "new", [])


def test_removed_photo_that_no_version_uses_is_deleted(factory):
    library, project = factory.library, labelled_project(factory, 3)
    number = factory.store.row("SELECT id FROM photos")["id"]
    path = library.photos / library.photo(number)["file"]
    library.remove_photo(number)
    assert not path.exists()
    with pytest.raises(Problem):
        library.photo(number)
    assert len(factory.store.rows("SELECT id FROM photos WHERE project = ?", (project,))) == 2


def test_which_photo_is_labelled_next(factory):
    library = factory.library
    project = library.add_project("Test", ["screw"])["id"]
    for seed, side in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 2):
        library.add_photo(project, photo(seed), f"{seed}.png", side=side)
    factory.store.run("UPDATE photos SET doubt = 0.9 WHERE name = '2.png'")
    factory.store.run("UPDATE photos SET doubt = 1.0 WHERE name = '5.png'")
    order = []
    while number := library.next_photo(project):
        order.append(library.photo(number))
        library.save_labels(number, [])
    assert [row["name"] for row in order if row["side"] == "train"] == ["2.png", "0.png", "1.png", "3.png"]      # the most doubt first
    val = [row for row in order if row["side"] == "val"]
    assert [row["fingerprint"] for row in val] == sorted(row["fingerprint"] for row in val)                      # doubt plays no role here
    assert len(order) == 8 and {row["side"] for row in order[:5]} == set(SHARES)                                 # all sides grow together


@pytest.mark.parametrize("boxes", ["text", [5], [{"class": 1, "box": [0, 0, 1, 1]}], [{"class": True, "box": 5}], [{"class": 0, "box": [0, 0, 1]}], [{"class": 0, "box": [0.5, 0, 0.5, 1]}], [{"class": 0, "box": [0, 0, 1, 1]}] * 501])
def test_wrong_labels_are_refused(factory, boxes):
    project = factory.library.add_project("Test", ["screw"])["id"]
    number = factory.library.add_photo(project, photo(1), "a.png")["id"]
    with pytest.raises(Problem):
        factory.library.save_labels(number, boxes)
    assert factory.library.photo(number)["state"] == "new"


def test_box_is_cut_at_the_border():
    assert clean_box(box(-0.5, 0.2, 0.5, 1.7)) == box(0, 0.2, 0.5, 1)
    assert clean_box(box(1.2, 0.2, 1.5, 0.7)) is None and clean_box(box(float("nan"), 0, 1, 1)) is None


def test_work_that_the_suggestions_saved():
    suggested = [box(0, 0, 0.2, 0.2), box(0.4, 0.4, 0.6, 0.6), box(0.7, 0.7, 0.9, 0.9), box(0, 0.8, 0.1, 0.9)]
    # The first one is right, the second one gets another class, the third one is moved a little, the last one is wrong, and one thing was missed.
    final = [box(0, 0, 0.2, 0.2), box(0.4, 0.4, 0.6, 0.6, kind=1), box(0.7, 0.7, 0.9, 0.85), box(0.3, 0, 0.4, 0.1)]
    assert compare_work(suggested, final) == {"kept": 1, "changed": 2, "deleted": 1, "added": 1}
    assert compare_work([], final)["added"] == 4 and compare_work(suggested, [])["deleted"] == 4


def test_version_never_changes(factory):
    library, project = factory.library, labelled_project(factory)
    first = library.freeze(project)
    assert first["number"] == 1 and first["summary"]["photos"] == {"train": 21, "val": 5, "test": 4}
    assert first["summary"]["things"] == {"screw": {"train": 21, "val": 5, "test": 4}}
    before = library.content(first["id"])
    assert library.freeze(project)["id"] == first["id"]        # nothing changed, so there is no new version
    library.save_labels(before["photos"][0]["id"], [box(0.2, 0.2, 0.9, 0.9)])
    second = library.freeze(project)
    assert second["number"] == 2 and second["hash"] != first["hash"] and library.content(first["id"]) == before


def test_too_few_photos_make_no_version(factory):
    project = labelled_project(factory, 10)
    with pytest.raises(Problem, match="train"):
        factory.library.freeze(project, least_train=20)
    empty = factory.library.add_project("Empty", ["screw"])["id"]
    for seed, side in enumerate(SHARES):
        factory.library.add_photo(empty, photo(seed), f"{seed}.png", side=side, boxes=[])
    with pytest.raises(Problem, match="no boxes"):
        factory.library.freeze(empty)
    assert factory.store.rows("SELECT * FROM versions") == []


def test_archive_with_a_broken_photo(factory):
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("data.yaml", "names: [nut, screw]")
        for seed, side in enumerate(["train", "train", "test"]):
            archive.writestr(f"{side}/images/{seed}.png", photo(seed))
            archive.writestr(f"{side}/labels/{seed}.txt", "0 0.3 0.3 0.4 0.4\n1 0.5 0.5 0.0001 0.0001\n")
        archive.writestr("train/images/broken.png", b"no picture")
    project = factory.library.add_project("Test", ["screw"])["id"]
    assert factory.library.add_archive(project, output) == {"form": "YOLO", "added": 3, "not readable": 1}
    assert factory.library.project(project)["classes"] == ["screw", "nut"]         # the class that was there first keeps its number
    row = factory.store.row("SELECT * FROM photos WHERE name = '2.png'")
    assert (row["side"], row["state"], json.loads(row["boxes"])) == ("test", "labelled", [box(0.1, 0.1, 0.5, 0.5, kind=1)])     # the tiny box is left out


def test_deleted_project_leaves_nothing_behind(factory):
    project = labelled_project(factory)
    factory.library.freeze(project)
    factory.library.delete_project(project)
    assert not list(factory.library.photos.iterdir()) and not list(factory.library.versions.iterdir())
    assert all(factory.store.rows(f"SELECT * FROM {table}") == [] for table in ("projects", "photos", "versions", "label_work"))
