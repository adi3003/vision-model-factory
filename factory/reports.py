"""Numbers for the page: what a project has, and how the live model works from day to day."""
import json
from collections import Counter

from factory.library import Library
from factory.sides import SHARES
from factory.watch import SIGNS


def overview(library: Library, project: int) -> dict:
    """Photos by side and state, things by class, and how useful the suggestions were."""
    row, store = library.project(project), library.store
    photos = {side: {"new": 0, "labelled": 0} for side in SHARES}
    for count in store.rows("SELECT side, state, COUNT(*) AS n FROM photos WHERE project = ? AND state != 'removed' GROUP BY side, state", (project,)):
        photos[count["side"]][count["state"]] = count["n"]
    things = {side: Counter() for side in SHARES}
    for photo in store.rows("SELECT side, boxes FROM photos WHERE project = ? AND state = 'labelled'", (project,)):
        things[photo["side"]].update(item["class"] for item in json.loads(photo["boxes"]))
    work = store.row("SELECT COUNT(*) AS photos, SUM(kept) AS kept, SUM(changed) AS changed, SUM(deleted) AS deleted, SUM(added) AS added FROM label_work WHERE project = ?", (project,))
    return {
        **row, "photos": photos, "things": [{"name": name, **{side: things[side][number] for side in SHARES}} for number, name in enumerate(row["classes"])],
        "label_work": work if work["photos"] else None, "alerts": store.rows("SELECT kind, at, text FROM alerts WHERE project = ? AND ended = '' ORDER BY id", (project,)),
    }


def quality(library: Library, project: int) -> dict:
    """Every day of the last three months with answers: how many, how sure, how fast, and how many of the judged ones were wrong."""
    store = library.store
    days = store.rows(
        """SELECT substr(at, 1, 10) AS day, COUNT(*) AS photos, ROUND(AVG(score), 3) AS score, ROUND(AVG(objects), 2) AS objects, ROUND(AVG(brightness), 1) AS brightness,
        ROUND(AVG(sharpness), 1) AS sharpness, ROUND(AVG(ms), 1) AS ms, SUM(verdict != '') AS judged, SUM(verdict = 'wrong') AS wrong
        FROM answers WHERE project = ? GROUP BY 1 ORDER BY 1 DESC LIMIT 92""", (project,))
    alerts = store.rows("SELECT alerts.*, models.number AS model_number FROM alerts JOIN models ON models.id = alerts.model WHERE alerts.project = ? ORDER BY alerts.id DESC LIMIT 50", (project,))
    last = store.rows("SELECT answers.*, models.number AS model_number FROM answers JOIN models ON models.id = answers.model WHERE answers.project = ? ORDER BY answers.id DESC LIMIT 20", (project,))
    return {"days": days[::-1], "alerts": alerts, "last": last, "signs": list(SIGNS)}
