"""All expected numbers were calculated by hand."""
import pytest

from factory.metrics import average_precision, best_limit, compare, counts, judge, overlap, report, scores
from factory.model import doubt
from tests.helpers import box


def test_overlap():
    assert overlap([0, 0, 1, 1], [0, 0, 1, 1]) == 1
    assert overlap([0, 0, 1, 1], [0.5, 0, 1.5, 1]) == pytest.approx(1 / 3)
    assert overlap([0, 0, 1, 1], [1, 0, 2, 1]) == 0


def test_a_thing_can_be_found_only_once_and_only_with_its_own_class():
    real = [box(0, 0, 0.5, 0.5), box(0.5, 0.5, 1, 1)]
    found = [box(0, 0, 0.5, 0.4, score=0.7), box(0, 0, 0.5, 0.5, score=0.9), box(0.5, 0.5, 1, 1, kind=1, score=0.8)]
    assert judge(found, real) == {"answers": [(0, 0.9, True), (1, 0.8, False), (0, 0.7, False)], "real": [0, 0]}


def test_average_precision():
    answers = [(0.7, True), (0.9, True), (0.8, False)]
    # After each answer, 1/2, 1/2 and 2/2 things are found, and 1/1, 1/2 and 2/3 answers are right. Area: 0.5 x 1 + 0.5 x 2/3.
    assert average_precision(answers, 2) == pytest.approx(5 / 6)
    assert average_precision(answers, 4) == pytest.approx(0.25 + 0.25 * 2 / 3)
    assert average_precision([], 3) == 0 and average_precision([], 0) is None


def test_counts_and_scores():
    judged = {"answers": [(0, 0.9, True), (0, 0.8, False), (1, 0.7, True)], "real": [0, 0, 1]}
    assert counts(judged, 0.75) == (1, 1, 2) and counts(judged, 0.5) == (2, 1, 1) and counts(judged, 0.75, kind=0) == (1, 1, 1)
    assert scores(6, 2, 4) == {"precision": 0.75, "recall": 0.6, "f1": 0.6667}
    assert scores(0, 0, 0) == {"precision": None, "recall": None, "f1": None}


def test_limit_leaves_out_the_wrong_answers():
    photos = [{"answers": [(0, 0.9, True), (0, 0.6, True), (0, 0.3, False)], "real": [0, 0]}]
    assert best_limit(photos) == 0.4               # 0.35 to 0.6 are all perfect, and 0.4 is the usual one
    photos[0]["answers"][1] = (0, 0.6, False)
    assert best_limit(photos) == 0.65              # now only the answer with 0.9 is right


def test_report():
    photos = [{"answers": [(0, 0.9, True), (1, 0.8, False)], "real": [0, 1]}, {"answers": [], "real": [0]}]
    result = report(photos, 0.5, ["nut", "screw", "washer"])
    assert (result["photos"], result["things"], result["right"], result["wrong"], result["missed"]) == (2, 3, 1, 1, 2)
    assert [(row["name"], row["things"], row["ap50"]) for row in result["by_class"]] == [("nut", 2, 0.5), ("screw", 1, 0), ("washer", 0, None)]
    assert result["map50"] == 0.25                 # the class without any thing does not count


def test_a_clearly_better_model():
    result = compare([(5, 5, 5)] * 30, [(10, 0, 0)] * 30)
    assert result == {"old_f1": 0.5, "new_f1": 1, "low": 0.5, "high": 0.5, "verdict": "better"}
    assert compare([(10, 0, 0)] * 30, [(5, 5, 5)] * 30)["verdict"] == "worse"


def test_one_lucky_photo_is_not_enough():
    old = [(10, 1, 1)] * 30
    result = compare(old, [(11, 1, 0), *old[1:]])
    assert result["new_f1"] > result["old_f1"] and result["low"] == 0 and result["verdict"] == "not clear"
    assert compare(old, old)["verdict"] == "not clear"


def test_doubt_is_the_share_of_answers_close_to_the_limit():
    found = [{"score": score} for score in (0.95, 0.9, 0.5, 0.3, 0.05)]
    assert doubt(found, 0.4) == 0.5                # 0.5 and 0.3 are close. 0.05 is far below and does not count
    assert doubt([], 0.4) == 0 and doubt([{"score": 0.41}], 0.4) == 1
