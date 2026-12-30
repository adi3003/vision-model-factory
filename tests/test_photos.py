import io

import numpy as np
import pytest
from PIL import Image

from factory.photos import MOST_BYTES, as_jpg, describe, difference, fingerprint, read_photo
from factory.problem import Problem
from factory.sides import SHARES, find_relative, furthest_behind
from tests.helpers import photo, picture


@pytest.mark.parametrize("content, status", [(b"", 400), (b"no picture", 400), (b"%PDF-1.4", 400), (b"x" * (MOST_BYTES + 1), 413), (photo(1)[:200], 400)])
def test_bad_files_are_refused(content, status):
    with pytest.raises(Problem) as problem:
        read_photo(content)
    assert problem.value.status == status


def test_too_small_and_wrong_form_are_refused():
    for size, form in (((20, 100), "PNG"), ((100, 100), "GIF")):
        output = io.BytesIO()
        Image.new("RGB", size).save(output, form)
        with pytest.raises(Problem):
            read_photo(output.getvalue())


def test_photo_is_turned_and_its_hidden_data_is_left_out():
    output, exif = io.BytesIO(), Image.Exif()
    exif[274], exif[271] = 6, "Name of the camera"             # 274: the camera was held upright
    Image.new("RGB", (100, 50)).save(output, "JPEG", exif=exif)
    image = read_photo(output.getvalue())
    assert image.size == (50, 100)
    assert b"Name of the camera" in output.getvalue() and b"Name of the camera" not in as_jpg(image)


def test_large_photo_is_made_smaller():
    output = io.BytesIO()
    Image.new("RGB", (4000, 1000)).save(output, "PNG")
    assert read_photo(output.getvalue()).size == (2560, 640)


def test_fingerprint():
    brighter_to_the_right = Image.fromarray(np.tile(np.repeat(np.arange(0, 180, 20, np.uint8), 10), (80, 1)))
    assert fingerprint(brighter_to_the_right) == "0" * 16
    assert fingerprint(brighter_to_the_right.transpose(Image.Transpose.FLIP_LEFT_RIGHT)) == "f" * 16
    assert difference("0" * 16, "f" * 16) == 64 and difference("0" * 15 + "3", "0" * 16) == 2


def test_same_photo_in_another_size_or_light_has_the_same_fingerprint():
    one = fingerprint(picture(1))
    assert difference(one, fingerprint(picture(1, scale=17))) <= 2 and difference(one, fingerprint(picture(1, brightness=30))) == 0
    assert all(difference(one, fingerprint(picture(seed))) > 10 for seed in range(2, 30))


def test_description():
    assert describe(Image.new("RGB", (90, 80), (100, 100, 100))) == {"brightness": 100, "contrast": 0, "sharpness": 0}
    board = Image.fromarray((np.indices((80, 90)).sum(axis=0) % 2 * 255).astype(np.uint8))
    # Every point is 0 or 255, and its four neighbours are the opposite. So every edge has the strength 4 x 255.
    assert describe(board) == {"brightness": 127.5, "contrast": 127.5, "sharpness": 1020}


def test_the_shares_of_the_sides_stay_right():
    counts = dict.fromkeys(SHARES, 0)
    for number in range(1, 201):
        counts[furthest_behind(counts)] += 1
        assert all(abs(counts[side] - share * number) <= 1 for side, share in SHARES.items())
    assert counts == {"train": 140, "val": 30, "test": 30}


def test_relatives():
    known = [{"id": 1, "fingerprint": "0" * 16}, {"id": 2, "fingerprint": "f" * 16}]
    assert find_relative("0" * 15 + "7", known)["id"] == 1     # 3 different answers
    assert find_relative("0" * 14 + "7f", known) is None       # 10 different answers
    assert find_relative("0" * 16, []) is None
