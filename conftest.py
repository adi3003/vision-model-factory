"""Shared test setup: a factory with its own empty database and stand-ins for the training and the model."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from main import build
from tests.helpers import FakeModel

FAKE_WORKER = [sys.executable, str(Path(__file__).parent / "tests" / "fake_worker.py")]


def pytest_collection_modifyitems(items):
    if os.getenv("RUN_MODEL_TESTS") != "1":
        for item in items:
            if item.get_closest_marker("model"):
                item.add_marker(pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run"))


@pytest.fixture
def make_factory(tmp_path, monkeypatch):
    """Call it with the way the stand-in for the training shall behave: better, not clear, broken or endless."""
    monkeypatch.delenv("ALERT_WEBHOOK", raising=False)
    made = []

    def make(behaviour: str = "better", folder: Path = tmp_path):
        app, library, trainer, service = build(folder, command=[*FAKE_WORKER, behaviour], load=FakeModel)
        made.append(SimpleNamespace(app=app, library=library, trainer=trainer, service=service, store=library.store))
        return made[-1]

    yield make
    for factory in made:
        factory.trainer.close()
        factory.store.close()


@pytest.fixture
def factory(make_factory):
    return make_factory()
