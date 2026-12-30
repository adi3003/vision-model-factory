"""The queue of trainings, with a stand-in for the real training (tests/fake_worker.py)."""
import pytest

from factory.problem import Problem
from main import build
from tests.helpers import FakeModel, add_model, labelled_project, wait_for


def train(factory, project, wanted="ready"):
    number = factory.trainer.add(project)["id"]
    return wait_for(lambda: (model := factory.trainer.model(number))["state"] == wanted and model)


def test_first_model_goes_live_and_is_not_compared(factory):
    project = labelled_project(factory)
    factory.trainer.start()
    model = train(factory, project)
    assert (model["number"], model["version"], model["result"]["test"]["f1"]) == (1, 1, 0.8)
    assert model["progress"]["rounds"] == [{"epoch": 1, "map50": 0.5}] and factory.trainer.weights(model["id"]).exists()
    assert wait_for(lambda: factory.library.project(project)["live_model"]) == model["id"] and "compare" not in model["result"]


@pytest.mark.parametrize("verdict, automatic, changes", [("better", True, True), ("better", False, False), ("not clear", True, False), ("worse", True, False)])
def test_second_model_goes_live_only_if_it_is_surely_better_and_a_person_allowed_it(make_factory, verdict, automatic, changes):
    factory = make_factory(verdict)
    project = labelled_project(factory)
    factory.service.settings.save({"auto_live": automatic})
    first = add_model(factory, project)
    factory.service.go_live(first)
    factory.trainer.start()
    second = train(factory, project)
    assert second["result"]["compare"] == {"with": 1, "verdict": verdict}
    factory.trainer.close()                        # after this, everything that follows a training is done
    assert factory.library.project(project)["live_model"] == (second["id"] if changes else first)


def test_training_can_go_on_from_the_live_model(factory):
    project = labelled_project(factory)
    factory.service.settings.save({"start": "live model"})
    with pytest.raises(Problem, match="no live model"):
        factory.trainer.add(project)
    live = add_model(factory, project)
    factory.service.go_live(live)
    factory.trainer.start()
    assert train(factory, project)["result"]["start"] == str(factory.trainer.weights(live))


def test_only_one_training_for_a_project(factory):
    project = labelled_project(factory)
    waiting = factory.trainer.add(project)
    with pytest.raises(Problem, match="already a training"):
        factory.trainer.add(project)
    assert factory.trainer.stop(waiting["id"])["state"] == "stopped"
    with pytest.raises(Problem, match="already over"):
        factory.trainer.stop(waiting["id"])


def test_broken_training_shows_its_last_words(make_factory):
    factory = make_factory("broken")
    project = labelled_project(factory)
    factory.trainer.start()
    assert train(factory, project, "failed")["message"] == "The memory is full"
    assert factory.library.project(project)["live_model"] is None
    assert train(factory, project, "failed")["number"] == 2      # the queue still works


def test_running_training_can_be_stopped(make_factory):
    factory = make_factory("endless")
    project = labelled_project(factory)
    factory.trainer.start()
    number = factory.trainer.add(project)["id"]
    wait_for(lambda: factory.trainer.model(number)["progress"].get("epoch"))
    factory.trainer.stop(number)
    assert wait_for(lambda: (model := factory.trainer.model(number))["state"] == "stopped" and model)["message"] == "Stopped by a person."


def test_training_that_was_interrupted_by_a_power_cut(make_factory, tmp_path):
    factory = make_factory()
    project = labelled_project(factory)
    number = factory.trainer.add(project)["id"]
    factory.store.run("UPDATE models SET state = 'training' WHERE id = ?", (number,))
    factory.store.close()                          # the power is gone, and the program starts again with the same folder
    _, library, trainer, _ = build(tmp_path, load=FakeModel)
    trainer.start()
    model = wait_for(lambda: (row := trainer.model(number))["state"] == "failed" and row)
    assert "closed during the training" in model["message"]
    trainer.close()
    library.store.close()
