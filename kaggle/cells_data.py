"""The public data for the measurements: BCCD, 364 photos of blood cells with labels made by people.

https://github.com/Shenggan/BCCD_Dataset, MIT licence. No login, no key, no payment. It is a Pascal VOC dataset with its own split.
"""
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from zipfile import ZipFile

URL = "https://github.com/Shenggan/BCCD_Dataset/archive/refs/heads/master.zip"
DATA = Path(tempfile.gettempdir()) / "vision-model-factory-data"


def archive() -> Path:
    """Download the dataset once. Tries again when the network fails or the server is busy."""
    path = DATA / "BCCD.zip"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "dataset-reader/1.0"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply, open(f"{path}.part", "wb") as file:
                while block := reply.read(1 << 20):
                    file.write(block)
            return Path(f"{path}.part").rename(path)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
        except OSError:
            if attempt == 5:
                raise
        time.sleep(5 * attempt + 5)


def photos(side: str) -> list[bytes]:
    """The photos of one side of the split that the dataset brings with it."""
    with ZipFile(archive()) as zip_file:
        names = zip_file.namelist()
        chosen = zip_file.read(next(name for name in names if name.endswith(f"ImageSets/Main/{side}.txt"))).decode().split()
        by_stem = {Path(name).stem: name for name in names if "/JPEGImages/" in name and name.endswith(".jpg")}
        return [zip_file.read(by_stem[name]) for name in chosen if name in by_stem]


def licence() -> bytes:
    with ZipFile(archive()) as zip_file:
        return zip_file.read(next(name for name in zip_file.namelist() if Path(name).name.upper().startswith("LICENSE")))
