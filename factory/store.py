"""The database: one SQLite file that is still correct after a power cut."""
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

TIME = "%Y-%m-%d %H:%M:%S"           # times are text like 2026-12-29 10:00:05, so SQLite can sort and compare them
# AUTOINCREMENT: the number of a deleted row is never given to a new one. Otherwise a browser could show an old photo from its cache.
TABLES = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, classes TEXT NOT NULL,       -- names of the things to find, as JSON
    live_model INTEGER                                                             -- the model that answers now
);
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    file TEXT NOT NULL, name TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,                   -- photos that look almost the same have almost the same fingerprint
    family INTEGER NOT NULL,                     -- photos of one family always stay on the same side
    side TEXT NOT NULL,                          -- train, val or test. It never changes
    source TEXT NOT NULL,                        -- upload, import or used (it came from a user of the live model)
    state TEXT NOT NULL DEFAULT 'new',           -- new, labelled or removed
    boxes TEXT NOT NULL DEFAULT '[]',            -- [{"class": 0, "box": [left, top, right, bottom]}], from 0 to 1, as JSON
    suggested TEXT NOT NULL DEFAULT '',          -- the same, from the live model
    doubt REAL NOT NULL DEFAULT 0,               -- how unsure the live model was, from 0 to 1
    brightness REAL NOT NULL, contrast REAL NOT NULL, sharpness REAL NOT NULL,
    frozen INTEGER NOT NULL DEFAULT 0,           -- 1 if a version uses this photo
    added TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS photos_by_state ON photos(project, state);
CREATE TABLE IF NOT EXISTS label_work (          -- what a person did with the suggestions for one photo
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE, at TEXT NOT NULL,
    kept INTEGER NOT NULL, changed INTEGER NOT NULL, deleted INTEGER NOT NULL, added INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (            -- frozen copies of all labels. The content is in a file
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    number INTEGER NOT NULL, created TEXT NOT NULL, hash TEXT NOT NULL, summary TEXT NOT NULL, UNIQUE (project, number)
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    version INTEGER REFERENCES versions(id), number INTEGER NOT NULL,
    state TEXT NOT NULL,                         -- waiting, training, ready, failed or stopped
    options TEXT NOT NULL, progress TEXT NOT NULL DEFAULT '{}', message TEXT NOT NULL DEFAULT '',
    result TEXT NOT NULL DEFAULT '{}', created TEXT NOT NULL, finished TEXT NOT NULL DEFAULT '', UNIQUE (project, number)
);
CREATE TABLE IF NOT EXISTS answers (             -- every answer of a live model
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    model INTEGER NOT NULL REFERENCES models(id), at TEXT NOT NULL, ms REAL NOT NULL,
    objects INTEGER NOT NULL, score REAL, brightness REAL NOT NULL, contrast REAL NOT NULL, sharpness REAL NOT NULL,
    verdict TEXT NOT NULL DEFAULT ''             -- right or wrong, if a person said so
);
CREATE INDEX IF NOT EXISTS answers_by_model ON answers(model, id);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE, model INTEGER NOT NULL,
    kind TEXT NOT NULL, at TEXT NOT NULL, ended TEXT NOT NULL DEFAULT '', text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now().strftime(TIME)


class Store:
    """A small layer over sqlite3. One connection is shared by all threads, so a lock lets only one of them in."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(folder / "factory.db", check_same_thread=False, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")      # every change is first written to a second file, so a power cut breaks nothing
        self.connection.executescript(TABLES)

    def rows(self, sql: str, values=()) -> list[dict]:
        with self.lock:
            return [dict(row) for row in self.connection.execute(sql, values)]

    def row(self, sql: str, values=()) -> dict | None:
        found = self.rows(sql, values)
        return found[0] if found else None

    def run(self, sql: str, values=()) -> int:
        """Change something. Returns how many rows were changed."""
        with self.lock:
            return self.connection.execute(sql, values).rowcount

    def insert(self, table: str, **values) -> int:
        """Add one row and return its number. Table and column names come from our code, never from a visitor."""
        names, marks = ", ".join(values), ", ".join("?" * len(values))
        with self.lock:
            return self.connection.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(values.values())).lastrowid

    @contextmanager
    def together(self):
        """All changes inside this block are saved together, or none of them."""
        with self.lock:
            self.connection.execute("BEGIN")
            try:
                yield
            except BaseException:
                self.connection.execute("ROLLBACK")
                raise
            self.connection.execute("COMMIT")

    def close(self):
        with self.lock:
            self.connection.close()
