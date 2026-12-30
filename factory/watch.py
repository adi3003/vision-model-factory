"""Watch the quality of the live model. Nobody labels the photos of the users, so we look for signs that something has changed."""
import math
from bisect import bisect_right

SIGNS = {
    "brightness": ("darker", "brighter"), "contrast": ("with less contrast", "with more contrast"), "sharpness": ("less sharp", "sharper"),
    "objects": ("with fewer things on them", "with more things on them"), "score": ("less sure for the model", "more sure for the model"),
}
CERTAIN = 0.001                      # so unlikely must a difference be by chance, for all signs together, before there is an alert
JUDGED, LEAST_JUDGED = 50, 20


def largest_gap(one: list[float], other: list[float]) -> float:
    """The test of Kolmogorov and Smirnov. For every value: which share of each list is not larger than it? The answer is the
    largest difference between the two shares. 0 means that both lists are alike, 1 that they do not even touch."""
    one, other = sorted(one), sorted(other)
    return max(abs(bisect_right(one, value) / len(one) - bisect_right(other, value) / len(other)) for value in {*one, *other})


def by_chance(gap: float, one: int, other: int) -> float:
    """How likely is such a gap, or a larger one, if both lists come from the same source? (the usual formula for this test)"""
    root = math.sqrt(one * other / (one + other))
    value = (root + 0.12 + 0.11 / root) * gap
    if value < 0.3:
        return 1.0                   # the sum below needs too many parts for small values, and the answer is almost 1
    return min(1.0, max(0.0, 2 * sum((-1) ** (step - 1) * math.exp(-2 * step * step * value * value) for step in range(1, 101))))


def middle(values: list[float]) -> float:
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def find_changes(normal: dict[str, list], recent: dict[str, list]) -> list[dict]:
    """Compare the last photos with the photos of the test. One entry for every sign that has changed for sure."""
    changes = []
    for sign, (less, more) in SIGNS.items():
        old, new = normal.get(sign) or [], [value for value in recent.get(sign) or [] if value is not None]
        if len(old) < 10 or len(new) < 10:
            continue
        gap = largest_gap(old, new)
        chance = by_chance(gap, len(old), len(new))
        if chance < CERTAIN / len(SIGNS):          # five signs are five chances for a false alarm, so each one must be surer (Bonferroni)
            before, after = middle(old), middle(new)
            up = after > before if after != before else sum(new) / len(new) > sum(old) / len(old)
            changes.append({"sign": sign, "gap": round(gap, 3), "before": round(before, 3), "after": round(after, 3), "text": more if up else less})
    return changes


def check(normal: dict[str, list], answers: list[dict], verdicts: list[str], values: dict) -> dict[str, str]:
    """All alerts that should be open now: {kind: text}. `answers` are the last ones of the live model, `verdicts` the last ones of people."""
    alerts = {}
    if len(answers) >= values["window"]:
        recent = {sign: [answer[sign] for answer in answers] for sign in SIGNS}
        if changes := find_changes(normal, recent):
            alerts["photos changed"] = f"The last {len(answers)} photos are {', '.join(change['text'] for change in changes)}. The model was not tested with such photos."
        slow = middle([answer["ms"] for answer in answers])
        if slow > values["slow_ms"]:
            alerts["slow"] = f"An answer takes {slow:.0f} ms."
    if len(verdicts) >= LEAST_JUDGED:
        wrong = 100 * verdicts.count("wrong") / len(verdicts)
        if wrong > values["wrong_percent"]:
            alerts["many mistakes"] = f"{wrong:.0f}% of the last {len(verdicts)} judged answers were wrong."
    return alerts
