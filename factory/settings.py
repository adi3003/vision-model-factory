"""Settings that a person can change on the page. Every setting has a default, limits and a short help text."""
import json
from dataclasses import asdict, dataclass

from factory.problem import Problem


@dataclass(frozen=True)
class Setting:
    name: str
    label: str
    default: bool | int | float | str
    low: float | None = None
    high: float | None = None
    choices: tuple = ()
    help: str = ""

    def check(self, value):
        """Return the value in the right type, or say clearly what is wrong with it."""
        wanted = type(self.default)
        if wanted is bool:
            if not isinstance(value, bool):
                raise Problem(f"{self.label}: choose yes or no.")
            return value
        if wanted in (int, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
                raise Problem(f"{self.label}: enter a number.")
            if not self.low <= value <= self.high:
                raise Problem(f"{self.label}: enter a number from {self.low} to {self.high}.")
            if wanted is int and value != int(value):
                raise Problem(f"{self.label}: enter a whole number.")
            return wanted(value)
        if value not in self.choices:
            raise Problem(f"{self.label}: choose one of {', '.join(self.choices)}.")
        return value


FIELDS = [
    Setting("start", "Training starts from", "yolo26s.pt", choices=("yolo26s.pt", "yolo26n.pt", "live model"), help="s is more exact, n is faster. Live model: go on with what the live model has already learned."),
    Setting("epochs", "Most rounds of training", 100, 1, 500, help="In one round the model sees every training photo once. On a computer without a GPU, start with 10."),
    Setting("patience", "Stop after rounds without progress", 20, 1, 500),
    Setting("size", "Photo size for the model (pixels)", "640", choices=("320", "480", "640", "960"), help="Larger finds smaller things, but it is slower."),
    Setting("least_train", "Fewest training photos", 20, 1, 10000, help="With fewer labelled photos, no training starts."),
    Setting("least_test", "Fewest test photos and val photos", 5, 1, 10000, help="With few test photos, luck decides. The page shows how sure a result is."),
    Setting("look_alike", "Keep photos that look alike on one side", True, help="Without this, a test is too easy. Switch it off only for a camera that never moves, because then all photos look alike. Bring your own split for it: a ZIP file with the folders train, val and test, each from other days."),
    Setting("auto_live", "Use a better model at once", False, help="Only a model that is surely better on the test photos. Without this, a person decides."),
    Setting("keep_doubtful", "Save doubtful photos of users for labelling", True, help="Tell the users about this. Switch it off if their photos are private."),
    Setting("doubtful_per_day", "At most so many of them on one day", 20, 0, 1000),
    Setting("window", "Compare so many of the last photos", 50, 20, 1000, help="Fewer notice a change earlier, but only a large one."),
    Setting("wrong_percent", "Alert: wrong answers in percent", 15, 1, 100, help="Of the last 50 answers that a person has judged. It needs at least 20."),
    Setting("slow_ms", "Alert: an answer takes longer than (ms)", 1500, 10, 60000, help="Middle value of the last photos."),
    Setting("keep_days", "Delete the list of answers after days", 90, 1, 3650),
]


class Settings:
    def __init__(self, store, fields: list[Setting] = FIELDS):
        self.store, self.fields = store, {field.name: field for field in fields}

    def values(self) -> dict:
        saved = {row["name"]: json.loads(row["value"]) for row in self.store.rows("SELECT * FROM settings")}
        return {name: saved.get(name, field.default) for name, field in self.fields.items()}

    def save(self, changes: dict) -> dict:
        """Check every change first. If one is wrong, nothing is saved."""
        unknown = set(changes) - set(self.fields)
        if unknown:
            raise Problem(f"Unknown setting: {', '.join(sorted(unknown))}.")
        checked = {name: self.fields[name].check(value) for name, value in changes.items()}
        with self.store.together():
            for name, value in checked.items():
                self.store.run("INSERT OR REPLACE INTO settings VALUES (?, ?)", (name, json.dumps(value)))
        return self.values()

    def describe(self) -> list[dict]:
        """Everything the page needs to draw the form."""
        values = self.values()
        kinds = {bool: "yes/no", int: "number", float: "number", str: "text"}
        return [{**asdict(field), "kind": kinds[type(field.default)], "value": values[name]} for name, field in self.fields.items()]
