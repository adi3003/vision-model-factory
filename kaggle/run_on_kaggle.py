"""Train the sample model, measure everything with public data, and take pictures of the page. For a Kaggle notebook with internet
and a GPU. No key is needed. With two GPUs, two trainings run at the same time.

    python kaggle/run_on_kaggle.py                    everything, about 25 minutes with two GPUs
    python kaggle/run_on_kaggle.py --quick            a short trial, about 8 minutes. Its numbers and its model are not good enough to publish
    python kaggle/run_on_kaggle.py --only pages       one part (can be used more than once): import, learn, watch, answers, pages
    python kaggle/run_on_kaggle.py --skip-install     when the packages are already there

The parts watch, answers and pages need the files that the part learn makes (weights and samples).

Every unexpected answer is printed as: input, expected, got. The numbers are in kaggle_results.json. Everything that belongs in the
repository (weights, samples, screenshots) is in the folder "repository" of vision_factory_output.zip.

The last line is ALL DONE or FINISHED WITH ERRORS. A wrong answer of a model is not an error, it is part of the numbers.
An error is a crash, a failed test or a broken page.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if not os.access(ROOT, os.W_OK):     # Kaggle datasets are read-only
    copy = Path("/kaggle/working") / ROOT.name
    shutil.copytree(ROOT, copy, dirs_exist_ok=True)      # copy again each time, so new code is used
    ROOT = copy
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]
os.chdir(ROOT)                       # the start models of Ultralytics are saved here
OUTPUT = ROOT / "kaggle_output"
PARTS = ["import", "learn", "watch", "answers", "pages"]
results, problems = {}, []


def shell(command: str):
    print("$", command, flush=True)
    subprocess.run(command, shell=True, check=True, stdout=subprocess.DEVNULL)


def install():
    shell(f'"{sys.executable}" -m pip install -q -r "{ROOT / "requirements.txt"}" "pytest>=8" "httpx>=0.27" playwright')
    if wanted("pages"):
        shell(f'"{sys.executable}" -m playwright install --with-deps chromium')


def wanted(part: str) -> bool:
    return not arguments.only or part in arguments.only


def run_tests(name: str, *options: str, **env):
    """Run the tests, keep the full output in a file and print the end of it."""
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", *options], cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    (OUTPUT / f"{name}.txt").write_text(done.stdout, encoding="utf-8")
    print(done.stdout[-6000:], flush=True)
    results[name] = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else "no output"
    if done.returncode:
        problems.append(f"{name}: a test failed, see kaggle_output/{name}.txt")


def step(name: str, work):
    """One part of the work. If it crashes, the others still run."""
    print(f"\n##### {name}", flush=True)
    began = time.time()
    try:
        results[name] = work()
    except Exception as error:
        traceback.print_exc()
        problems.append(f"{name}: {type(error).__name__}: {str(error)[:300]}")
    print(f"({time.time() - began:.0f} seconds)", flush=True)


# ---------- Pictures of the page ----------

def use_for_some_days(app, project: int, days: int = 12, per_day: int = 8):
    """Ask the real model about real photos. In the second half they are darker, as if a lamp was broken. Only the dates are made up."""
    import cells_data
    import measure
    from factory.store import TIME, Store

    app.ask("PUT", "settings", json={"doubtful_per_day": 3})
    photos, numbers = cells_data.photos("test"), []
    for place in range(days * per_day):
        photo = photos[place % len(photos)]
        reply = app.predict(project, measure.darker(photo) if place >= days * per_day // 2 else photo)
        numbers.append(reply["answer"])
    for number in numbers[:20]:
        app.ask("PATCH", f"answers/{number}", json={"verdict": "right"})
    store = Store(app.data)
    for place, number in enumerate(numbers):
        at = datetime.now().replace(hour=9, minute=5 * (place % per_day)) - timedelta(days=days - 1 - place // per_day)
        store.run("UPDATE answers SET at = ? WHERE id = ?", (at.strftime(TIME), number))
    store.close()


def pages() -> dict:
    """Open every page of the running program, start a real training there, look for errors, and save pictures."""
    from playwright.sync_api import sync_playwright

    import measure

    folder = ROOT / "screenshots"
    folder.mkdir(exist_ok=True)
    with measure.App() as app, sync_playwright() as player:
        project = app.ask("POST", "sample")["id"]
        use_for_some_days(app, project)
        app.ask("PUT", "settings", json={"epochs": 20, "size": "480"})

        def photos(page):
            page.wait_for_selector("#gallery img", timeout=20_000)
            page.wait_for_load_state("networkidle")

        def label(page):
            page.click("#tab-label")
            page.wait_for_selector("#label-board:not([hidden])", timeout=20_000)
            page.click("#label-suggest")
            page.wait_for_function("document.querySelector('#status').textContent.includes('suggested')", timeout=60_000)

        def training(page):
            page.click("#tab-models")
            page.click("#train")
            page.wait_for_function("document.querySelectorAll('#training circle').length >= 5", timeout=300_000)

        def models(page):
            page.click("#tab-models")
            page.wait_for_function("document.querySelectorAll('#model-list .model').length >= 2 && !document.querySelector('#training progress')", timeout=600_000)
            page.click("#model-list .model:first-child details summary")

        def use(page):
            page.click("#tab-use")
            page.click("#use-sample")
            page.wait_for_selector("#use-board:not([hidden])", timeout=120_000)

        def quality(page):
            page.click("#tab-quality")
            page.wait_for_selector("#quality-photos svg", timeout=20_000)

        def settings(page):
            page.click("#tab-settings")
            page.wait_for_selector(".setting", timeout=20_000)

        browser = player.chromium.launch()
        for name, width, action in (("photos", 1180, photos), ("label", 1180, label), ("training", 1180, training), ("models", 1180, models), ("use", 1180, use), ("quality", 1180, quality), ("settings", 1180, settings), ("phone", 390, label)):
            take_picture(browser, f"http://127.0.0.1:{app.port}", folder, name, width, action)
        browser.close()
        alerts = app.ask("GET", f"projects/{project}")["alerts"]
        if not any(alert["kind"] == "photos changed" for alert in alerts):
            measure.miss("48 darker photos of users", "the alert: photos changed", str(alerts))
        return {"alerts": alerts, "models": [{"number": model["number"], "state": model["state"], "compare": model["result"].get("compare")} for model in app.ask("GET", f"projects/{project}/models")]}


def take_picture(browser, address: str, folder: Path, name: str, width: int, action):
    page, errors = browser.new_page(viewport={"width": width, "height": 860}), []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" and "favicon" not in str(message.location) else None)
    try:
        page.goto(address)
        page.wait_for_selector("#project option", state="attached")
        action(page)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(folder / f"{name}.png"), full_page=True)
        wide = page.evaluate("document.documentElement.scrollWidth")
        if wide > width + 1:
            problems.append(f"page {name}: it is {wide} pixels wide on a screen of {width}")
        if "error" in (page.locator("#status").get_attribute("class") or ""):
            problems.append(f"page {name}: it shows the message: {page.locator('#status').inner_text()}")
        print(f"page {name}: ok", flush=True)
    except Exception as error:
        problems.append(f"page {name}: {type(error).__name__}: {str(error)[:300]}")
        page.screenshot(path=str(OUTPUT / f"failed-{name}.png"))
    if errors:
        problems.append(f"page {name}: errors in the browser: {errors[:3]}")
    page.close()


def processor() -> str:
    info = Path("/proc/cpuinfo")
    names = [line.split(":", 1)[1].strip() for line in info.read_text().splitlines() if line.startswith("model name")] if info.exists() else []
    return names[0] if names else platform.processor()


def main():
    began, quick = time.time(), arguments.quick
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir(parents=True)
    if not arguments.skip_install:
        install()
    print("\n##### light tests, no model", flush=True)
    run_tests("light_tests", RUN_MODEL_TESTS="0")
    results["computer"] = {"processor": processor(), "cores": os.cpu_count(), "python": platform.python_version()}
    import measure                   # only now, because it needs the packages

    work = {
        "import": measure.check_import, "learn": lambda: measure.learn(quick), "watch": lambda: measure.check_watching(40 if quick else 300),
        "answers": lambda: measure.check_answers(20 if quick else 60), "pages": pages,
    }
    for name in PARTS:
        if wanted(name):
            step(name, work[name])
    print("\n##### tests with the model", flush=True)
    run_tests("model_tests", "tests/test_model.py", "tests/test_sample.py", RUN_MODEL_TESTS="1")

    for name in ("weights", "samples", "screenshots"):
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, OUTPUT / "repository" / name, dirs_exist_ok=True)
    problems.extend(measure.problems)
    results.update(quick_trial=quick, problems=problems, total_minutes=round((time.time() - began) / 60, 1))
    measure.save_misses(OUTPUT)
    (OUTPUT / "kaggle_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n##### results")
    for name, value in results.items():
        print(f"{name}: {json.dumps(value, ensure_ascii=False)}")
    folder = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT
    print("Saved:", shutil.make_archive(str(folder / "vision_factory_output"), "zip", OUTPUT))
    for problem in problems:
        print("PROBLEM:", problem)
    print("FINISHED WITH ERRORS" if problems else "ALL DONE")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=PARTS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    arguments = parser.parse_args()
    main()
