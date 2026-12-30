"""Decide which photos are for training and which for testing. The most important rule of the whole factory is here:

Photos that look almost the same belong to one family, and a family is never split. Otherwise the model would be tested with
photos that it has nearly seen, and the test would say that it is better than it is. A photo also never changes its side.
So an old and a new model can be compared on the same test photos, and neither of them has learned from these.
"""
from factory.photos import difference

SHARES = {"train": 0.7, "val": 0.15, "test": 0.15}         # val: to choose the best moment of the training and the limit for the score
SAME_FAMILY = 6                      # of 64 answers of the fingerprint may be different


def furthest_behind(counts: dict[str, int], possible=SHARES) -> str:
    """The side that needs the next photo most, so that the shares stay right."""
    total = sum(counts.get(side, 0) for side in SHARES) + 1
    return max(possible, key=lambda side: SHARES[side] * total - counts.get(side, 0))


def find_relative(fingerprint: str, known: list[dict]) -> dict | None:
    """The most similar photo, if it is similar enough to be of the same family."""
    closest = min(known, key=lambda photo: difference(fingerprint, photo["fingerprint"]), default=None)
    return closest if closest and difference(fingerprint, closest["fingerprint"]) <= SAME_FAMILY else None
