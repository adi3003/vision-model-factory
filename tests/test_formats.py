import io
import json
from zipfile import ZipFile

import pytest

from factory.formats import open_archive, read_archive, yolo_files
from factory.problem import Problem
from tests.helpers import photo

VOC = """<annotation><size><width>200</width><height>100</height></size>
<object><name>nut</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>100</xmax><ymax>50</ymax></bndbox></object></annotation>"""
COCO = {"images": [{"id": 7, "file_name": "a.png", "width": 200, "height": 100}], "categories": [{"id": 3, "name": "nut"}, {"id": 1, "name": "screw"}],
        "annotations": [{"image_id": 7, "category_id": 3, "bbox": [20, 10, 80, 40]}, {"image_id": 7, "category_id": 3, "bbox": [0, 0, 9, 9], "iscrowd": 1}, {"image_id": 8, "category_id": 3, "bbox": [0, 0, 9, 9]}]}


def pack(**files) -> ZipFile:
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        for name, content in files.items():
            archive.writestr(name.replace("__", "/").replace("_dot_", "."), content)
    return open_archive(output)


def as_list(archive):
    return [(item.path, item.side, item.boxes and [(name, [round(value, 4) for value in corners]) for name, corners in item.boxes]) for item in archive.items]


def test_pascal_voc():
    found = read_archive(pack(JPEGImages__a_dot_png=photo(1), Annotations__a_dot_xml=VOC, ImageSets__Main__test_dot_txt="a\nb\n"))
    assert (found.form, found.classes) == ("Pascal VOC", ["nut"])
    assert as_list(found) == [("JPEGImages/a.png", "test", [("nut", [0.1, 0.1, 0.5, 0.5])])]


def test_coco():
    found = read_archive(pack(images__a_dot_png=photo(1), instances_val2017_dot_json=json.dumps(COCO)))
    assert (found.form, found.classes) == ("COCO", ["screw", "nut"])
    assert as_list(found) == [("images/a.png", "val", [("nut", [0.1, 0.1, 0.5, 0.5])])]


@pytest.mark.parametrize("names", ["[screw, nut]", "{0: screw, 1: nut}"])
def test_yolo(names):
    found = read_archive(pack(
        data_dot_yaml=f"names: {names}", valid__images__a_dot_png=photo(1), valid__labels__a_dot_txt="1 0.3 0.3 0.4 0.4\n0 0.1 0.1 0.5 0.1 0.5 0.9\n", train__images__b_dot_png=photo(2),
    ))
    assert (found.form, found.classes) == ("YOLO", ["screw", "nut"])
    # The second line is an outline with three points. The photo b has no label file, so there is nothing on it.
    assert as_list(found) == [("valid/images/a.png", "val", [("nut", [0.1, 0.1, 0.5, 0.5]), ("screw", [0.1, 0.1, 0.5, 0.9])]), ("train/images/b.png", "train", [])]


def test_photos_without_labels():
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("a.png", photo(1))
        archive.writestr("__MACOSX/a.png", b"x")          # macOS adds such files
    found = read_archive(open_archive(output))
    assert (found.form, as_list(found)) == ("photos only", [("a.png", None, None)])


@pytest.mark.parametrize("files", [
    {"readme_dot_txt": "no photos"},
    {"a_dot_png": b"x", "a_dot_xml": "<annotation>"},
    {"a_dot_png": b"x", "a_dot_xml": "<annotation><size><width>0</width><height>9</height></size><object><name>n</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object></annotation>"},
    {"images__a_dot_png": b"x", "labels__a_dot_txt": "5 0.1 0.1 0.1 0.1", "data_dot_yaml": "names: [one]"},
    {"images__a_dot_png": b"x", "labels__a_dot_txt": "zero 0.1", "data_dot_yaml": "names: [one]"},
    {"a_dot_png": b"x", "data_dot_yaml": "path: here"},
    {"a_dot_png": b"x", "labels_dot_json": "{"},
])
def test_mistakes_are_explained(files):
    with pytest.raises(Problem):
        read_archive(pack(**files))


def test_no_zip_file():
    with pytest.raises(Problem):
        open_archive(io.BytesIO(b"no zip"))


def test_version_is_written_in_the_yolo_form_and_can_be_read_again(tmp_path):
    (tmp_path / "x.jpg").write_bytes(photo(1))
    content = {"classes": ["nut", "Schraube ä"], "photos": [{"id": 5, "file": "x.jpg", "side": "test", "boxes": [{"class": 1, "box": [0.1, 0.2, 0.5, 0.8]}]}]}
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        for name, source in yolo_files(content, tmp_path):
            archive.writestr(name, source if isinstance(source, str) else source.read_bytes())
    assert open_archive(output).read("labels/test/5.txt") == b"1 0.300000 0.500000 0.400000 0.600000"
    found = read_archive(open_archive(output))
    assert found.classes == content["classes"] and as_list(found) == [("images/test/5.jpg", "test", [("Schraube ä", [0.1, 0.2, 0.5, 0.8])])]
