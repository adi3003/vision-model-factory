"""One trained model: load it and ask it."""
from pathlib import Path

LOWEST = 0.05                        # weaker answers are of no use, not even as a suggestion
CLOSE = 0.15                         # to the limit


class Model:
    def __init__(self, weights: Path | str, size: int):
        from ultralytics import YOLO         # only here, because it takes some seconds and the tests do not need it

        self.model, self.size = YOLO(str(weights)), size

    def find(self, image, lowest: float = LOWEST) -> list[dict]:
        """`image` is a PIL picture. Returns classes, scores, and boxes from 0 to 1, the best score first."""
        boxes = self.model.predict(image, imgsz=self.size, conf=lowest, verbose=False)[0].boxes
        rows = zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist())
        return [{"class": int(kind), "score": round(score, 4), "box": [round(value, 5) for value in box]} for kind, score, box in sorted(rows, key=lambda row: -row[1])]


def doubt(found: list[dict], limit: float) -> float:
    """How unsure is the model about a photo? The share of its answers that are close to the limit, from 0 to 1.
    Such an answer could be right or wrong, so a person should look at it."""
    close = [abs(item["score"] - limit) < CLOSE for item in found if item["score"] > limit - CLOSE]
    return round(sum(close) / len(close), 3) if close else 0.0
