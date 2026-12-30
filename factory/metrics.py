"""How good is a model? Written by hand, so every number can be explained. All of it works with plain lists and has exact tests."""
import numpy as np

SAME_PLACE = 0.5                     # a found box is right if it shares at least half of the joined area with a real one


def overlap(a, b) -> float:
    """The shared area of two boxes, divided by the area that they cover together (IoU)."""
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return 0.0
    both = wide * high
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def judge(found: list[dict], real: list[dict]) -> dict:
    """Compare the answers for one photo with its labels. Every real thing can be found only once, and the best score chooses first.

    Returns "answers": [(class, score, right or not)] and "real": the class of every labelled thing.
    """
    free, answers = list(real), []
    for item in sorted(found, key=lambda item: -item["score"]):
        same = [other for other in free if other["class"] == item["class"]]
        best = max(same, key=lambda other: overlap(item["box"], other["box"]), default=None)
        right = best is not None and overlap(item["box"], best["box"]) >= SAME_PLACE
        if right:
            free.remove(best)
        answers.append((item["class"], item["score"], right))
    return {"answers": answers, "real": [item["class"] for item in real]}


def average_precision(answers: list[tuple[float, bool]], total: int) -> float | None:
    """One number from 0 to 1 for all possible limits together (AP50): the area under the curve of precision over recall.

    Precision: how many answers are right. Recall: how many real things were found.
    """
    if not total:
        return None
    right = np.array([right for _, right in sorted(answers, key=lambda answer: -answer[0])], float)
    if not len(right):
        return 0.0
    found = np.cumsum(right)
    recall, precision = found / total, found / np.arange(1, len(right) + 1)
    # At every recall, take the best precision that can be reached from there on. This is how everybody does it.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def counts(judged: dict, limit: float, kind: int | None = None) -> tuple[int, int, int]:
    """(right, wrong, missed) for one photo, when only answers with at least this score count."""
    right = sum(good for number, score, good in judged["answers"] if score >= limit and kind in (None, number))
    wrong = sum(not good for number, score, good in judged["answers"] if score >= limit and kind in (None, number))
    return right, wrong, sum(kind in (None, number) for number in judged["real"]) - right


def scores(right: float, wrong: float, missed: float) -> dict:
    """Precision, recall, and F1, which is only high when both of them are high."""
    return {
        "precision": round(right / (right + wrong), 4) if right + wrong else None,
        "recall": round(right / (right + missed), 4) if right + missed else None,
        "f1": round(2 * right / (2 * right + wrong + missed), 4) if right + wrong + missed else None,
    }


def add(rows) -> tuple[int, int, int]:
    return tuple(int(value) for value in np.sum([[0, 0, 0], *rows], axis=0))


def best_limit(photos: list[dict]) -> float:
    """The score that an answer needs, so that F1 is highest. It is chosen on the val photos, never on the test photos."""
    tries = [round(0.05 * step, 2) for step in range(1, 20)]
    return max(tries, key=lambda limit: (scores(*add(counts(photo, limit) for photo in photos))["f1"] or 0, -abs(limit - 0.4)))


def report(photos: list[dict], limit: float, classes: list[str]) -> dict:
    """The test result: all numbers together and for each class."""
    by_class = []
    for number, name in enumerate(classes):
        total = sum(photo["real"].count(number) for photo in photos)
        answers = [(score, good) for photo in photos for kind, score, good in photo["answers"] if kind == number]
        area = average_precision(answers, total)
        by_class.append({"name": name, "things": total, "ap50": None if area is None else round(area, 4), **scores(*add(counts(photo, limit, number) for photo in photos))})
    areas = [row["ap50"] for row in by_class if row["ap50"] is not None]
    right, wrong, missed = add(counts(photo, limit) for photo in photos)
    return {
        "photos": len(photos), "things": right + missed, "right": right, "wrong": wrong, "missed": missed,
        "map50": round(sum(areas) / len(areas), 4) if areas else None, **scores(right, wrong, missed), "by_class": by_class,
    }


def compare(old: list[tuple[int, int, int]], new: list[tuple[int, int, int]], rounds: int = 2000, seed: int = 0) -> dict:
    """Is the new model really better, or was it luck? Both were tested with the same photos: (right, wrong, missed) for each photo.

    We draw the test photos again and again, some of them twice and some not at all (bootstrap), and look how much the
    difference of F1 changes. The new model is only called better if even the lower end of the usual range (95% of the draws) is
    above zero.
    """
    old, new = np.array(old, float), np.array(new, float)

    def f1(sums):
        right, wrong, missed = sums[..., 0], sums[..., 1], sums[..., 2]
        return 2 * right / np.maximum(1, 2 * right + wrong + missed)

    draws = np.random.default_rng(seed).integers(0, len(old), (rounds, len(old)))
    differences = f1(new[draws].sum(axis=1)) - f1(old[draws].sum(axis=1))
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "old_f1": round(float(f1(old.sum(axis=0))), 4), "new_f1": round(float(f1(new.sum(axis=0))), 4),
        "low": round(float(low), 4), "high": round(float(high), 4), "verdict": "better" if low > 0 else "worse" if high < 0 else "not clear",
    }
