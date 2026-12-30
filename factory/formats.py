"""Read a ZIP file with photos and labels in one of the three usual forms, and write a version in the YOLO form.

    YOLO        data.yaml with the names, images/... and labels/... with one text file for each photo
    COCO        one JSON file with "images", "annotations" and "categories"
    Pascal VOC  one XML file for each photo
"""
import json
import re
import shutil
import xml.etree.ElementTree as ElementTree
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile

import yaml

from factory.photos import MOST_BYTES
from factory.problem import Problem

PHOTOS = (".jpg", ".jpeg", ".png", ".webp")
MOST_PHOTOS = 5000
MOST_LABEL_BYTES = 100_000_000
BROKEN = (BadZipFile, zlib.error, RuntimeError, EOFError)       # RuntimeError: the ZIP file has a password, or a form that Python does not know
SIDES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


@dataclass
class Item:
    """One photo of the archive."""
    path: str
    side: str | None = None          # if the archive already has a split
    boxes: list[tuple[str, list[float]]] | None = None     # (name of the class, box from 0 to 1). None means: no labels


@dataclass
class Archive:
    form: str
    classes: list[str] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)


def read_text(archive: ZipFile, path: str) -> str:
    if archive.getinfo(path).file_size > MOST_LABEL_BYTES:
        raise Problem(f"{path} is too large.", 413)
    return archive.read(path).decode("utf-8", errors="replace")


def open_archive(file) -> ZipFile:
    if hasattr(file, "read") and not hasattr(file, "seekable"):        # an upload in Python 3.10: ZipFile cannot use it directly
        copy = TemporaryFile()
        shutil.copyfileobj(file, copy)
        file = copy
    try:
        return ZipFile(file)
    except (BadZipFile, OSError):
        raise Problem("This is not a ZIP file that I can read.")


def read_archive(archive: ZipFile) -> Archive:
    """Find out the form and read all labels. The photos themselves are read later, one by one. Nothing is unpacked to the disk."""
    paths = [info.filename for info in archive.infolist() if not info.is_dir() and "__MACOSX" not in info.filename]
    photos = [path for path in paths if path.lower().endswith(PHOTOS)]
    if not photos:
        raise Problem("There are no photos in this ZIP file.")
    if len(photos) > MOST_PHOTOS:
        raise Problem(f"A ZIP file can have at most {MOST_PHOTOS} photos.", 413)
    try:
        return read_voc(archive, paths, photos) or read_coco(archive, paths, photos) or read_yolo(archive, paths, photos) or Archive("photos only", [], [Item(path, side_of(path)) for path in photos])
    except BROKEN:
        raise Problem("This ZIP file is damaged, or it has a password.")
    except (ElementTree.ParseError, yaml.YAMLError, LookupError, ArithmeticError, TypeError, ValueError, AttributeError) as error:
        raise Problem(f"The labels in this ZIP file have a mistake: {type(error).__name__} {error}"[:200])


def photo_bytes(archive: ZipFile, path: str) -> bytes:
    """The size is checked first, because a small ZIP file can hold a huge file."""
    try:
        return archive.read(path) if archive.getinfo(path).file_size <= MOST_BYTES else b""
    except BROKEN:
        return b""


def side_of(path: str) -> str | None:
    """images/test/a.jpg and val2017/a.jpg already say their side."""
    folders = (part.lower().rstrip("0123456789") for part in PurePosixPath(path).parts[:-1])
    return next((SIDES[folder] for folder in folders if folder in SIDES), None)


def stem(path: str) -> str:
    return PurePosixPath(path).stem


def read_voc(archive: ZipFile, paths: list[str], photos: list[str]) -> Archive | None:
    labels = {stem(path): path for path in paths if path.lower().endswith(".xml")}
    if not any(stem(path) in labels for path in photos):
        return None
    sides = {}                       # ImageSets/Main/test.txt holds the names of the test photos
    for path in paths:
        if "ImageSets" in path and path.endswith(".txt") and stem(path) in SIDES:
            sides |= dict.fromkeys(read_text(archive, path).split(), SIDES[stem(path)])
    found = Archive("Pascal VOC")
    for path in photos:
        if stem(path) not in labels:
            continue
        root = ElementTree.fromstring(read_text(archive, labels[stem(path)]))
        width, height = (float(root.findtext(f"size/{name}")) for name in ("width", "height"))
        boxes = []
        for item in root.iter("object"):
            left, top, right, bottom = (float(item.findtext(f"bndbox/{name}")) for name in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append((item.findtext("name").strip(), [left / width, top / height, right / width, bottom / height]))
        found.items.append(Item(path, sides.get(stem(path)) or side_of(path), boxes))
    found.classes = sorted({name for item in found.items for name, _ in item.boxes})
    return found


def read_coco(archive: ZipFile, paths: list[str], photos: list[str]) -> Archive | None:
    by_name = {PurePosixPath(path).name: path for path in photos}
    found, names = Archive("COCO"), {}
    for path in paths:
        if not path.lower().endswith(".json"):
            continue
        content = json.loads(read_text(archive, path))
        if not isinstance(content, dict) or not {"images", "annotations", "categories"} <= content.keys():
            continue
        names |= {kind["id"]: str(kind["name"]) for kind in content["categories"]}
        side = next((SIDES[word] for word in re.split("[^a-z]+", stem(path).lower()) if word in SIDES), None)      # instances_val2017.json
        items = {}
        for image in content["images"]:
            if photo := by_name.get(PurePosixPath(image["file_name"]).name):
                items[image["id"]] = Item(photo, side_of(photo) or side, []), image["width"], image["height"]
        for mark in content["annotations"]:
            if mark["image_id"] in items and not mark.get("iscrowd"):
                item, width, height = items[mark["image_id"]]
                x, y, wide, high = mark["bbox"]
                item.boxes.append((names[mark["category_id"]], [x / width, y / height, (x + wide) / width, (y + high) / height]))
        found.items += [item for item, _, _ in items.values()]
    found.classes = [names[number] for number in sorted(names)]
    return found if found.items else None


def read_yolo(archive: ZipFile, paths: list[str], photos: list[str]) -> Archive | None:
    about = next((path for path in paths if path.lower().endswith((".yaml", ".yml"))), None)
    if not about:
        return None
    names = yaml.safe_load(read_text(archive, about))["names"]
    names = [str(names[number]) for number in sorted(names)] if isinstance(names, dict) else [str(name) for name in names]
    found, known = Archive("YOLO", names), set(paths)
    for path in photos:
        parts = ["labels" if part == "images" else part for part in PurePosixPath(path).with_suffix(".txt").parts]
        label, boxes = "/".join(parts), []
        if label in known:           # a photo without a label file shows nothing. That is allowed and useful
            for line in filter(str.strip, read_text(archive, label).splitlines()):
                number, *values = line.split()
                values = [float(value) for value in values]
                if len(values) == 4:
                    x, y, wide, high = values
                    box = [x - wide / 2, y - high / 2, x + wide / 2, y + high / 2]
                else:                # the outline of the thing. We only need the box around it
                    box = [min(values[::2]), min(values[1::2]), max(values[::2]), max(values[1::2])]
                boxes.append((names[int(number)], box))
        found.items.append(Item(path, side_of(path), boxes))
    return found


def yolo_files(content: dict, photos: Path) -> Iterator[tuple[str, str | Path]]:
    """All files of a version in the YOLO form: (path, text) for the labels and (path, file on the disk) for the photos."""
    for photo in content["photos"]:
        yield f"images/{photo['side']}/{photo['id']}.jpg", photos / photo["file"]
        lines = []
        for item in photo["boxes"]:
            left, top, right, bottom = item["box"]
            lines.append(f"{item['class']} {(left + right) / 2:.6f} {(top + bottom) / 2:.6f} {right - left:.6f} {bottom - top:.6f}")
        yield f"labels/{photo['side']}/{photo['id']}.txt", "\n".join(lines)
    yield "data.yaml", yaml.safe_dump({"train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(content["classes"]))}, allow_unicode=True, sort_keys=False)
