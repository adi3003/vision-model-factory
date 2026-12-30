"""The web part: every address that the page or another program can ask. The README lists them all."""
import io
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from factory.formats import yolo_files
from factory.library import Library
from factory.photos import MOST_BYTES
from factory.problem import Problem
from factory.reports import overview, quality
from factory.sample import add_sample
from factory.service import Service
from factory.tables import csv_reply
from factory.trainer import Trainer

STATIC = Path(__file__).resolve().parent.parent / "static"
MOST_FILES = 200                     # photos in one upload. More of them fit into a ZIP file
MOST_ARCHIVE = 1_000_000_000
PAGE = 48                            # photos on one page


def make_app(library: Library, trainer: Trainer, service: Service) -> FastAPI:
    @asynccontextmanager
    async def life(app: FastAPI):
        service.forget_old()
        trainer.start()
        yield
        trainer.close()

    # The usual /docs page loads its scripts from the internet, so it is off.
    app = FastAPI(title="Vision model factory", docs_url=None, redoc_url=None, lifespan=life)
    protect(app)
    add_project_routes(app, library, trainer, service)
    add_photo_routes(app, library, service)
    add_model_routes(app, library, trainer, service)
    add_live_routes(app, library, service)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    return app


def protect(app: FastAPI):
    """Clear errors, answers only for pages of this computer, and no huge uploads."""

    @app.exception_handler(Problem)
    def show_problem(request: Request, problem: Problem):
        return JSONResponse({"detail": str(problem)}, problem.status)

    @app.middleware("http")
    async def check_request(request: Request, call_next):
        """Another website that is open in the same browser must not be able to change anything here."""
        origin, length = request.headers.get("origin"), request.headers.get("content-length", "0")
        if request.method not in ("GET", "HEAD") and origin and origin.split("://")[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "This request comes from another website."}, 403)
        if not length.isdigit() or int(length) > MOST_ARCHIVE:
            return JSONResponse({"detail": "This upload is too large. At most 1 GB is possible."}, 413)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


def add_project_routes(app: FastAPI, library: Library, trainer: Trainer, service: Service):
    store = library.store

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/projects")
    def list_projects():
        return store.rows("SELECT id, name FROM projects ORDER BY name")

    @app.post("/api/projects", status_code=201)
    def add_project(project: dict = Body()):
        """{"name": "Screws", "classes": ["good", "bent"]}"""
        return library.add_project(project.get("name"), project.get("classes", []))

    @app.post("/api/sample", status_code=201)
    def load_sample():
        return add_sample(library, service)

    @app.get("/api/projects/{number}")
    def show_project(number: int):
        return overview(library, number)

    @app.post("/api/projects/{number}/classes")
    def add_classes(number: int, classes: list = Body()):
        return library.add_classes(number, classes)

    @app.delete("/api/projects/{number}")
    def delete_project(number: int):
        models = store.rows("SELECT id, state FROM models WHERE project = ?", (number,))
        if any(model["state"] == "training" for model in models):
            raise Problem("A training is running. Stop it first.", 409)
        library.delete_project(number)
        for model in models:
            trainer.delete_files(model["id"])
        return {"deleted": number}

    @app.get("/api/settings")
    def show_settings():
        return service.settings.describe()

    @app.put("/api/settings")
    def change_settings(changes: dict = Body()):
        service.settings.save(changes)
        return service.settings.describe()


async def read_upload(file: UploadFile) -> bytes:
    """One byte more than allowed is enough to know that a file is too large."""
    return await file.read(MOST_BYTES + 1)


def add_photo_routes(app: FastAPI, library: Library, service: Service):
    store = library.store

    @app.post("/api/projects/{number}/photos")
    async def upload_photos(number: int, files: list[UploadFile] = File(), together: bool = Form(False)):
        """`together` says that all these photos come from one video or one place, so they must stay on one side."""
        library.project(number)
        if len(files) > MOST_FILES:
            raise Problem(f"Please send at most {MOST_FILES} photos at once, or put them into a ZIP file.", 413)
        report, first = {"added": 0, "double": 0, "refused": []}, None
        for file in files:
            try:
                saved = await run_in_threadpool(library.add_photo, number, await read_upload(file), file.filename or "photo", family_of=first if together else None)
                report[saved["result"]] += 1
                first = first or saved["id"]
            except Problem as problem:
                report["refused"].append(str(problem))
        return report

    @app.post("/api/projects/{number}/archive")
    async def upload_archive(number: int, file: UploadFile = File()):
        library.project(number)
        return await run_in_threadpool(library.add_archive, number, file.file)

    @app.get("/api/projects/{number}/photos")
    def list_photos(number: int, state: str = "", side: str = "", page: int = 1):
        limits, values = "project = ? AND state != 'removed'", [number]
        for name, value in (("state", state), ("side", side)):
            if value:
                limits, values = f"{limits} AND {name} = ?", [*values, value]
        total = store.row(f"SELECT COUNT(*) AS n FROM photos WHERE {limits}", values)["n"]
        rows = store.rows(f"SELECT id, name, side, state, source, doubt FROM photos WHERE {limits} ORDER BY id DESC LIMIT ? OFFSET ?", [*values, PAGE, PAGE * (max(1, page) - 1)])
        return {"photos": rows, "total": total, "pages": max(1, -(-total // PAGE))}

    @app.get("/api/projects/{number}/next")
    def next_photo(number: int):
        library.project(number)
        return {"photo": library.next_photo(number)}

    @app.post("/api/projects/{number}/sort")
    def sort_photos(number: int):
        return service.sort_photos(number)

    @app.get("/api/projects/{number}/sort")
    def sorting_state(number: int):
        return service.sorting.get(number, {"running": False, "done": 0, "all": 0, "problem": ""})

    @app.get("/api/photos/{number}.jpg")
    def picture(number: int, small: bool = False):
        path, keep = library.photos / library.photo(number)["file"], {"Cache-Control": "private, max-age=86400"}
        if not small:
            return FileResponse(path, media_type="image/jpeg", headers=keep)
        output = io.BytesIO()
        with Image.open(path) as image:
            image.thumbnail((320, 320))
            image.save(output, "JPEG", quality=80)
        return Response(output.getvalue(), media_type="image/jpeg", headers=keep)

    @app.get("/api/photos/{number}")
    def show_photo(number: int):
        return library.photo(number)

    @app.put("/api/photos/{number}/labels")
    def save_labels(number: int, boxes: list = Body()):
        """[{"class": 0, "box": [left, top, right, bottom]}], from 0 to 1"""
        return library.save_labels(number, boxes)

    @app.post("/api/photos/{number}/suggest")
    def suggest(number: int):
        service.look_at_photo(number)
        return library.photo(number)

    @app.delete("/api/photos/{number}")
    def remove_photo(number: int):
        library.remove_photo(number)
        return {"removed": number}


def add_model_routes(app: FastAPI, library: Library, trainer: Trainer, service: Service):
    store = library.store

    @app.get("/api/projects/{number}/versions")
    def list_versions(number: int):
        return [library.version(row["id"]) for row in store.rows("SELECT id FROM versions WHERE project = ? ORDER BY number DESC", (number,))]

    @app.get("/api/versions/{number}.zip")
    def download_version(number: int):
        """All photos and labels of a version in the YOLO form, for other programs."""
        library.version(number)
        path = library.versions / f"download-{uuid.uuid4().hex}.zip"
        with ZipFile(path, "w", ZIP_STORED) as archive:            # photos are already compressed
            for name, source in yolo_files(library.content(number), library.photos):
                archive.writestr(name, source) if isinstance(source, str) else archive.write(source, name)
        return FileResponse(path, media_type="application/zip", filename=f"version-{number}.zip", background=BackgroundTask(path.unlink, missing_ok=True))

    @app.post("/api/projects/{number}/train", status_code=201)
    def start_training(number: int):
        return trainer.add(number)

    @app.get("/api/projects/{number}/models")
    def list_models(number: int):
        live = library.project(number)["live_model"]
        models = [trainer.model(row["id"]) for row in store.rows("SELECT id FROM models WHERE project = ? ORDER BY number DESC", (number,))]
        for model in models:
            model["live"] = model["id"] == live
            model["result"].pop("normal", None)       # long lists that the page does not need
        return models

    @app.post("/api/models/{number}/stop")
    def stop_training(number: int):
        return trainer.stop(number)

    @app.post("/api/models/{number}/live")
    def go_live(number: int):
        service.go_live(number)
        return {"live": number}

    @app.get("/api/models/{number}/weights")
    def download_weights(number: int):
        model, path = trainer.model(number), trainer.weights(number)
        if model["state"] != "ready" or not path.exists():
            raise Problem("This model has no file.", 404)
        return FileResponse(path, media_type="application/octet-stream", filename=f"model-{model['number']}.pt")

    @app.get("/api/models/{number}/log")
    def show_log(number: int):
        trainer.model(number)
        path = trainer.folder / str(number) / "log.txt"
        return PlainTextResponse(path.read_text(encoding="utf-8", errors="replace")[-20_000:] if path.exists() else "There is no log.")


def add_live_routes(app: FastAPI, library: Library, service: Service):
    @app.post("/api/projects/{number}/predict")
    async def predict(number: int, file: UploadFile = File()):
        """Ask the live model. This is the address for other programs."""
        return await run_in_threadpool(service.answer, number, await read_upload(file), file.filename or "The photo")

    @app.patch("/api/answers/{number}")
    def judge_answer(number: int, change: dict = Body()):
        """{"verdict": "right"} or {"verdict": "wrong"}"""
        return service.judge(number, change.get("verdict"))

    @app.get("/api/projects/{number}/quality")
    def show_quality(number: int):
        library.project(number)
        return quality(library, number)

    @app.get("/api/projects/{number}/answers.csv")
    def download_answers(number: int):
        library.project(number)
        rows = library.store.rows("SELECT answers.*, models.number AS model_number FROM answers JOIN models ON models.id = answers.model WHERE answers.project = ? ORDER BY answers.id", (number,))
        return csv_reply("answers.csv", rows, ["id", "at", "model_number", "ms", "objects", "score", "brightness", "contrast", "sharpness", "verdict"])
