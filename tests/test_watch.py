"""All expected numbers were calculated by hand."""
import pytest

from factory.watch import by_chance, check, find_changes, largest_gap, middle
from tests.helpers import NORMAL

VALUES = {"window": 50, "slow_ms": 1500, "wrong_percent": 15}


def answers(**changes) -> list[dict]:
    """50 answers like those of the test, except for the changes."""
    return [{**{sign: values[number] for sign, values in NORMAL.items()}, "ms": 40, **changes} for number in range(50)]


def test_largest_gap():
    assert largest_gap([1, 2, 3, 4], [3, 4, 5, 6]) == 0.5      # two of four values of the first list are below all of the second one
    assert largest_gap([1, 2, 3], [3, 1, 2]) == 0 and largest_gap([1, 2], [8, 9]) == 1


def test_chance_agrees_with_the_printed_table():
    """The table of this test says: 1.358 for a chance of 5%, 1.628 for 1%. With 50 and 50 values, the gap is multiplied by 5.142."""
    assert by_chance(1.358 / 5.142, 50, 50) == pytest.approx(0.05, abs=0.0005)
    assert by_chance(1.628 / 5.142, 50, 50) == pytest.approx(0.01, abs=0.0002)
    assert by_chance(0, 50, 50) == 1 and by_chance(1, 50, 50) < 1e-20


def test_middle():
    assert middle([3, 1, 2]) == 2 and middle([4, 1, 2, 3]) == 2.5


def test_normal_photos_make_no_alert():
    assert check(NORMAL, answers(), [], VALUES) == {}


def test_dark_photos_are_noticed():
    changes = find_changes(NORMAL, {**NORMAL, "brightness": [60] * 50})
    assert changes == [{"sign": "brightness", "gap": 1, "before": 124.5, "after": 60, "text": "darker"}]
    assert check(NORMAL, answers(brightness=60), [], VALUES) == {"photos changed": "The last 50 photos are darker. The model was not tested with such photos."}


def test_direction_is_right_even_if_the_middle_value_is_the_same():
    changes = find_changes(NORMAL, {"objects": [1] * 26 + [5] * 24})
    assert [change["text"] for change in changes] == ["with more things on them"]


def test_few_answers_are_not_enough():
    assert check(NORMAL, answers(brightness=60)[:49], [], VALUES) == {}
    assert find_changes(NORMAL, {"brightness": [60] * 9}) == [] and find_changes({}, NORMAL) == []


def test_photos_without_any_thing_have_no_score():
    assert find_changes(NORMAL, {"score": [None] * 45 + [0.9] * 5}) == []


def test_mistakes_and_slow_answers():
    assert check(NORMAL, [], ["wrong"] * 4 + ["right"] * 16, VALUES) == {"many mistakes": "20% of the last 20 judged answers were wrong."}
    assert check(NORMAL, [], ["wrong"] * 3 + ["right"] * 17, VALUES) == {}                 # 15% is still allowed
    assert check(NORMAL, [], ["wrong"] * 19, VALUES) == {}                                 # too few to know
    assert check(NORMAL, answers(ms=1501), [], VALUES) == {"slow": "An answer takes 1501 ms."}
