import io
import re
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from factory.api import STATIC
from tests.helpers import add_model, box, labelled_project, photo, plain, wait_for


@pytest.fixture
def client(factory):
    """With this client, no training starts. The first test starts the whole program."""
    return TestClient(factory.app)


def files(*seeds):
    return [("files", (f"{seed}.png", photo(seed), "image/png")) for seed in seeds]


def test_from_the_first_photo_to_the_answer(factory):
    with TestClient(factory.app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        project = client.post("/api/projects", json={"name": "Screws", "classes": ["screw"]}).json()["id"]
        assert client.post(f"/api/projects/{project}/photos", files=files(*range(30))).json() == {"added": 30, "double": 0, "refused": []}
        client.put("/api/settings", json={"least_train": 10, "least_test": 2})
        assert "Please label more" in client.post(f"/api/projects/{project}/train").json()["detail"]
        while number := client.get(f"/api/projects/{project}/next").json()["photo"]:
            assert client.put(f"/api/photos/{number}/labels", json=[box(0.1, 0.1, 0.5, 0.5)]).json()["state"] == "labelled"
        assert client.post(f"/api/projects/{project}/train").status_code == 201
        model = wait_for(lambda: (row := client.get(f"/api/projects/{project}/models").json()[0])["live"] and row)
        assert model["result"]["test"] == {"photos": 4, "f1": 0.8} and "normal" not in model["result"]
        answer = client.post(f"/api/projects/{project}/predict", files={"file": ("a.png", plain(150))}).json()
        assert [thing["name"] for thing in answer["things"]] == ["screw"]
        assert client.patch(f"/api/answers/{answer['answer']}", json={"verdict": "right"}).json() == {"answer": 1, "verdict": "right"}
        quality = client.get(f"/api/projects/{project}/quality").json()
        assert [(day["photos"], day["judged"], day["wrong"]) for day in quality["days"]] == [(1, 1, 0)] and quality["last"][0]["model_number"] == 1
        assert client.get(f"/api/projects/{project}/answers.csv").text.splitlines()[1].endswith(",right")
        assert client.get(f"/api/models/{model['id']}/weights").content == b"weights"


@pytest.mark.parametrize("project", [{"name": ""}, {"name": "<b>"}, {"name": 5}, {"name": "x", "classes": "screw"}, {"name": "x", "classes": ["a", "a"]}, {"name": "x", "classes": ["a" * 41]}, {}])
def test_wrong_project_is_refused(client, project):
    reply = client.post("/api/projects", json=project)
    assert reply.status_code == 400 and isinstance(reply.json()["detail"], str) and client.get("/api/projects").json() == []


def test_bad_uploads(client, factory):
    project = factory.library.add_project("Test", ["screw"])["id"]
    address = f"/api/projects/{project}"
    report = client.post(f"{address}/photos", files=[*files(1), ("files", ("empty.png", b"")), ("files", ("text.png", b"hello")), ("files", ("large.png", b"x" * 15_000_001))]).json()
    assert report["added"] == 1 and [text.split(" ")[0] for text in report["refused"]] == ["empty.png", "text.png", "large.png"]
    assert client.post(f"{address}/photos", files=[("files", (f"{n}.png", b"x")) for n in range(201)]).status_code == 413
    assert client.post(f"{address}/archive", files={"file": ("a.zip", b"no zip")}).status_code == 400
    assert client.post("/api/projects/99/photos", files=files(2)).status_code == 404
    factory.service.go_live(add_model(factory, project))
    for content, status in ((b"", 400), (b"hello", 400), (b"x" * 15_000_001, 413)):
        assert client.post(f"{address}/predict", files={"file": ("a.png", content)}).status_code == status


def test_upload_of_an_archive(client, factory):
    project, output = factory.library.add_project("Test", [])["id"], io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("images/a.png", photo(1))
    assert client.post(f"/api/projects/{project}/archive", files={"file": ("a.zip", output.getvalue())}).json() == {"form": "photos only", "added": 1}


def test_photos_of_one_video_stay_together(client, factory):
    project = factory.library.add_project("Test", [])["id"]
    client.post(f"/api/projects/{project}/photos", files=files(*range(20)), data={"together": "true"})
    assert len(factory.store.rows("SELECT DISTINCT side, family FROM photos")) == 1


def test_list_of_photos(client, factory):
    project = labelled_project(factory, 60)
    client.post(f"/api/projects/{project}/photos", files=files(100))
    address = f"/api/projects/{project}/photos"
    first, second = client.get(address).json(), client.get(address, params={"page": 2}).json()
    assert (first["total"], first["pages"], len(first["photos"]), len(second["photos"])) == (61, 2, 48, 13)
    assert client.get(address, params={"state": "new"}).json()["total"] == 1
    assert client.get(address, params={"side": "train", "state": "labelled"}).json()["total"] == 42
    number = first["photos"][0]["id"]
    assert client.get(f"/api/photos/{number}.jpg").headers["content-type"] == client.get(f"/api/photos/{number}.jpg?small=true").headers["content-type"] == "image/jpeg"
    assert client.delete(f"/api/photos/{number}").json() == {"removed": number}
    assert client.get(f"/api/photos/{number}").status_code == client.get(f"/api/photos/{number}.jpg").status_code == client.delete(f"/api/photos/{number}").status_code == 404


def test_overview(client, factory):
    project = labelled_project(factory)
    reply = client.get(f"/api/projects/{project}").json()
    assert reply["photos"] == {"train": {"new": 0, "labelled": 21}, "val": {"new": 0, "labelled": 5}, "test": {"new": 0, "labelled": 4}}
    assert reply["things"] == [{"name": "screw", "train": 21, "val": 5, "test": 4}] and reply["label_work"] is None and reply["alerts"] == []
    assert client.post(f"/api/projects/{project}/classes", json=["nut", "screw"]).json() == ["screw", "nut"]


def test_download_of_a_version(client, factory):
    project = labelled_project(factory)
    version = factory.library.freeze(project)
    assert client.get(f"/api/projects/{project}/versions").json() == [version]
    with ZipFile(io.BytesIO(client.get(f"/api/versions/{version['id']}.zip").content)) as archive:
        assert len(archive.namelist()) == 61 and "data.yaml" in archive.namelist()
        assert archive.testzip() is None
    assert len(list(factory.library.versions.iterdir())) == 1       # the ZIP file was only made for this download
    assert client.get("/api/versions/99.zip").status_code == 404


def test_training_protects_its_project(client, factory):
    project = labelled_project(factory)
    number = client.post(f"/api/projects/{project}/train").json()["id"]
    assert client.post(f"/api/projects/{project}/train").status_code == 409
    factory.store.run("UPDATE models SET state = 'training' WHERE id = ?", (number,))
    assert client.delete(f"/api/projects/{project}").status_code == 409
    factory.store.run("UPDATE models SET state = 'failed' WHERE id = ?", (number,))
    assert client.post(f"/api/models/{number}/live").status_code == 409 and client.get(f"/api/models/{number}/weights").status_code == 404
    assert client.get(f"/api/models/{number}/log").text == "There is no log."
    assert client.delete(f"/api/projects/{project}").json() == {"deleted": project} and client.get("/api/projects").json() == []


@pytest.mark.parametrize("change", [{"epochs": 0}, {"epochs": 1.5}, {"epochs": True}, {"epochs": None}, {"size": "100"}, {"auto_live": 1}, {"color": "red"}, {"window": 50, "slow_ms": -1}])
def test_wrong_setting_is_refused(client, change):
    before = client.get("/api/settings").json()
    assert client.put("/api/settings", json=change).status_code == 400 and client.get("/api/settings").json() == before


def test_settings_are_saved(client):
    reply = client.put("/api/settings", json={"epochs": 10, "size": "320", "auto_live": True}).json()
    assert {field["name"]: field["value"] for field in reply if field["name"] in ("epochs", "size", "auto_live")} == {"epochs": 10, "size": "320", "auto_live": True}


def test_other_websites_cannot_change_anything(client):
    assert client.post("/api/projects", json={"name": "x"}, headers={"origin": "https://bad.example"}).status_code == 403
    assert client.get("/api/projects", headers={"host": "bad.example"}).status_code == 400
    assert client.post("/api/projects", json={"name": "x"}, headers={"origin": "http://testserver"}).status_code == 201


def test_page_needs_nothing_from_the_internet(client):
    page = client.get("/").text
    own = re.findall(r'(?:src|href)="([^"]+)"', page)
    assert len(own) == 10 and all(client.get(address).status_code == 200 for address in own)
    for path in STATIC.iterdir():
        addresses = re.findall(r"https?://[^\s\"'`]+", path.read_text(encoding="utf-8"))
        assert addresses in ([], ["http://www.w3.org/2000/svg"]), path.name
