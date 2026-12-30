"""Stands in for factory/worker.py: it writes the same files, but nothing is trained. Called with a behaviour and the folder."""
import json
import sys
import time
from pathlib import Path

behaviour, folder = sys.argv[1], Path(sys.argv[2])
job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
(folder / "progress.json").write_text(json.dumps({"stage": "training", "epoch": 1, "epochs": job["epochs"], "rounds": [{"epoch": 1, "map50": 0.5}]}), encoding="utf-8")
if behaviour == "broken":
    print("The memory is full")
    sys.exit(1)
if behaviour == "endless":
    time.sleep(120)
content = json.loads(Path(job["version"]).read_text(encoding="utf-8"))
(folder / "best.pt").write_bytes(b"weights")
result = {"limit": 0.4, "size": job["size"], "test": {"photos": sum(photo["side"] == "test" for photo in content["photos"]), "f1": 0.8}, "normal": {}, "start": job["start"]}
if job["live"]:
    result["compare"] = {"with": job["live"]["number"], "verdict": behaviour}
(folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
