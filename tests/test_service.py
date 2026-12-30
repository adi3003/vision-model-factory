from types import SimpleNamespace

import pytest

from factory.problem import Problem
from tests.helpers import NORMAL, add_model, box, plain, wait_for

BRIGHT, DARK = plain(150), plain(60)           # the stand-in for the model is sure about the first one, and unsure about the second one


@pytest.fixture
def project(factory):
    number = factory.library.add_project("Test", ["screw"])["id"]
    factory.service.go_live(add_model(factory, number))
    return number


def add_answers(factory, project, count=50, **changes):
    model = factory.library.project(project)["live_model"]
    for number in range(count):
        factory.store.insert("answers", project=project, model=model, **{"at": "2026-12-29 10:00:00", "ms": 40, **{sign: values[number % 50] for sign, values in NORMAL.items()}, **changes})


def test_answer(factory, project):
    reply = factory.service.answer(project, BRIGHT)
    assert reply["things"] == [{"name": "screw", "class": 0, "score": 0.9, "box": [0.1, 0.1, 0.5, 0.5]}]           # the weak answer is left out
    assert (reply["answer"], reply["model"], reply["width"], reply["height"], reply["doubt"]) == (1, 1, 90, 80, 0)
    row = factory.store.row("SELECT * FROM answers")
    assert (row["objects"], row["score"], row["brightness"], row["verdict"]) == (1, 0.9, 150, "")
    assert factory.store.rows("SELECT * FROM photos") == []


def test_without_a_live_model(factory):
    number = factory.library.add_project("Test", ["screw"])["id"]
    with pytest.raises(Problem) as problem:
        factory.service.answer(number, BRIGHT)
    assert problem.value.status == 409


def test_only_a_trained_model_can_go_live(factory, project):
    number = add_model(factory, project)
    factory.trainer.weights(number).unlink()
    with pytest.raises(Problem):
        factory.service.go_live(number)


def test_another_live_model_answers_at_once(factory, project):
    factory.service.answer(project, BRIGHT)
    second = add_model(factory, project, limit=0.95)
    factory.service.go_live(second)
    assert factory.service.answer(project, BRIGHT)["things"] == [] and factory.service.loaded[1].weights == factory.trainer.weights(second)


def test_doubtful_photo_is_kept_for_labelling(factory, project):
    assert factory.service.answer(project, DARK)["doubt"] == 1
    factory.service.answer(project, DARK)                      # the same photo again changes nothing
    row = factory.store.row("SELECT id, side, source, state, doubt FROM photos")
    assert row == {"id": 1, "side": "train", "source": "used", "state": "new", "doubt": 1}
    assert factory.library.photo(1)["suggested"] == [box(0.1, 0.1, 0.5, 0.5)] and len(factory.store.rows("SELECT id FROM photos")) == 1


def test_doubtful_photo_that_looks_like_a_test_photo_is_not_kept(factory, project):
    factory.library.add_photo(project, plain(61), "test.png", side="test")
    factory.service.answer(project, DARK)
    assert [row["name"] for row in factory.store.rows("SELECT name FROM photos")] == ["test.png"]


def test_only_some_doubtful_photos_on_one_day(factory, project):
    factory.service.settings.save({"doubtful_per_day": 2})
    for brightness in range(50, 55):
        factory.service.answer(project, plain(brightness))
    assert len(factory.store.rows("SELECT id FROM photos")) == 2
    factory.service.settings.save({"doubtful_per_day": 20, "keep_doubtful": False})
    factory.service.answer(project, plain(70))
    assert len(factory.store.rows("SELECT id FROM photos")) == 2


def test_alert_comes_once_and_goes_away(factory, project):
    sent = []
    factory.service.messenger = SimpleNamespace(send=sent.append)
    add_answers(factory, project, 49, brightness=60)
    assert factory.service.check_quality(project) == {}
    factory.service.answer(project, DARK)                      # number 50, so the quality is checked
    factory.service.check_quality(project)
    alerts = factory.store.rows("SELECT * FROM alerts")
    assert [(alert["kind"], alert["ended"]) for alert in alerts] == [("photos changed", "")] and "darker" in alerts[0]["text"]
    assert [(message["project"], message["kind"]) for message in sent] == [("Test", "photos changed")]
    add_answers(factory, project)                              # 50 normal ones
    assert factory.service.check_quality(project) == {} and factory.store.row("SELECT ended FROM alerts")["ended"] != ""


def test_verdicts_of_people(factory, project):
    add_answers(factory, project, 20)
    for number in range(1, 21):
        factory.service.judge(number, "wrong" if number <= 4 else "right")
    assert [alert["text"] for alert in factory.store.rows("SELECT text FROM alerts WHERE ended = ''")] == ["20% of the last 20 judged answers were wrong."]
    factory.service.go_live(add_model(factory, project))       # a new model starts without the mistakes of the old one
    assert factory.store.rows("SELECT * FROM alerts WHERE ended = ''") == []
    for number, verdict, status in ((1, "maybe", 400), (99, "right", 404)):
        with pytest.raises(Problem) as problem:
            factory.service.judge(number, verdict)
        assert problem.value.status == status


def test_new_photos_are_sorted_by_doubt(factory, project):
    sure = factory.library.add_photo(project, BRIGHT, "bright.png")["id"]
    unsure = factory.library.add_photo(project, DARK, "dark.png")["id"]
    assert factory.library.next_photo(project) == sure
    factory.service.sort_photos(project)
    wait_for(lambda: not factory.service.sorting[project]["running"])
    assert factory.service.sorting[project] == {"running": False, "done": 2, "all": 2, "problem": ""}
    assert factory.library.next_photo(project) == unsure
    factory.library.save_labels(unsure, factory.library.photo(unsure)["suggested"])
    work = factory.store.row("SELECT kept, changed, deleted, added FROM label_work")
    assert work == {"kept": 1, "changed": 0, "deleted": 0, "added": 0}


def test_old_answers_are_deleted(factory, project):
    add_answers(factory, project, 3, at="2020-01-01 10:00:00")
    factory.service.answer(project, BRIGHT)
    assert factory.service.forget_old() == 3 and len(factory.store.rows("SELECT id FROM answers")) == 1
