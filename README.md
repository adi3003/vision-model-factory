# Vision model factory

From a pile of photos to a model that finds your things in them, all on one page: **label, train, test, use, watch**. It runs on your own computer, and your photos stay there.

![The page Models after a training](screenshots/models.png)

Most examples stop after the training. This one also answers the questions that come next: Is the new model really better, or was it luck? Which photo should I label next? And does the model still work today?

## Run it

```
pip install -r requirements.txt
python main.py
```

Open http://127.0.0.1:9304 and press "Load the sample". It has photos of blood cells with labels and a model that is already trained, so you can try everything without a graphics card.

You need Python 3.10 or newer. The first training downloads the start model (about 20 MB). A training needs a graphics card, or patience: on a normal processor, set 10 rounds and 320 pixels in the tab Settings.

## The five steps

| Step | What you do | What the factory does |
|---|---|---|
| **1. Photos** | drop photos or a ZIP file (YOLO, COCO, Pascal VOC) | checks them, finds doubles, and decides which photos are for the test |
| **2. Label** | draw boxes, or only correct the suggested ones | the live model suggests boxes, and the photos where it is most unsure come first |
| **3. Train** | press a button | freezes the labels as a version, trains in its own process, tests with photos that the model has never seen |
| **4. Use** | send a photo on the page or from a program | the live model answers, and unsure photos come back for labelling |
| **5. Watch** | say "right" or "wrong" now and then | compares new photos with the test photos, and tells you when something has changed |

| Label | Quality |
|---|---|
| ![Boxes that the model suggests](screenshots/label.png) | ![Quality over some days](screenshots/quality.png) |

The answers in the quality picture are real, but their dates are made up, and a script made the photos of the second half darker.

## How it works

```
photos ──> side is chosen ──> labels ──> version (frozen) ──> training ──> test ──> gate ──> live model ──> answers
             once, for ever     ^                                                              │              │
                                └───────────── unsure photos ──────────────────────────────────┴── watch <────┘
```

1. **An honest test starts with the split.** Every photo gets a fingerprint of 64 bits. Photos with nearly the same fingerprint are one family, and a family never goes to two sides. Otherwise the model would be tested with photos that it almost knows. A photo never changes its side, not even if it is removed and added again.
2. **A version is frozen.** Every training belongs to one version of the labels, with a fingerprint of its content. You can always say what a model has learned from, and download it as a YOLO dataset.
3. **The training runs in its own process.** If the memory is full, the training fails but the page still works, and it shows the last words of the training. After a power cut, the unfinished training is marked as failed.
4. **The limit for the score is chosen on the val photos,** never on the test photos.
5. **The gate.** Old and new model answer for the same test photos. Then the photos are drawn 2000 times by chance (bootstrap), and the factory looks how much the difference changes. "Surely better" means: better in at least 97.5% of the draws. If not, the page says that the difference could be luck. Only a surely better model can go live by itself, and only if you allow it.
6. **Difficult photos first.** Training photos can be sorted by the doubt of the model: how many of its answers are close to the limit. Test photos are never chosen like this, because a test with only difficult photos would say nothing about normal ones.
7. **Watching without labels.** Nobody labels the photos of the users. So the factory compares the last 50 photos with the test photos in five signs: brightness, contrast, sharpness, number of things, and score. The test of Kolmogorov and Smirnov says how likely such a difference is by chance. An alert closes by itself when the photos are normal again.

Some decisions that I would explain in a review:

- **Why my own code for the metrics, the gate and the watching?** They are the heart of the project, together less than 200 lines. Every number has a test that was calculated by hand.
- **Why do photos of users only go to the training side?** They are saved because they are difficult. In the test they would make every later model look worse than it is.
- **Why another seed for every training?** If you train twice with the same labels, the difference shows how much is only luck.
- **Why no message queue and no cloud?** One computer, one user, one SQLite file. The parts are separated, so a queue could replace `trainer.py` later.

## Files

| File | What it does |
|---|---|
| `main.py` | puts all parts together and starts the page |
| `factory/photos.py`, `sides.py` | read a photo safely, its fingerprint, and the split |
| `factory/library.py` | projects, photos, labels, versions |
| `factory/formats.py` | read YOLO, COCO and Pascal VOC, write YOLO |
| `factory/trainer.py`, `worker.py` | the queue of trainings, and one training in its own process |
| `factory/metrics.py` | precision, recall, F1, AP50, the limit and the gate |
| `factory/service.py`, `model.py` | the live model, its answers, and the help with labelling |
| `factory/watch.py`, `reports.py` | the comparison of new and old photos, numbers per day |
| `factory/api.py` | the web addresses |
| `factory/store.py`, `settings.py`, `messenger.py`, `tables.py`, `sample.py` | database, settings, messages, CSV, sample |
| `static/` | the page, one script for each tab |
| `samples/`, `weights/` | the sample photos and the sample model |
| `tests/` | tests with stand-ins for the training and the model |
| `kaggle/` | the measurements for the results below |

## Use it from another program

```
curl -F "file=@photo.jpg" http://127.0.0.1:9304/api/projects/1/predict
```

| Address | What it does |
|---|---|
| `POST /api/projects/{id}/predict` | the answer of the live model: names, scores, and boxes from 0 to 1 |
| `PATCH /api/answers/{id}` | `{"verdict": "right"}` or `"wrong"` |
| `GET, POST /api/projects`, `GET, DELETE /api/projects/{id}` | projects: `{"name": "Screws", "classes": ["good", "bent"]}` |
| `POST /api/projects/{id}/classes` | add classes: `["rusty"]` |
| `POST /api/projects/{id}/photos`, `/archive` | add photos (`files`, `together`) or a ZIP file (`file`) |
| `GET /api/projects/{id}/photos?state=new&side=train&page=1` | list of photos |
| `GET /api/projects/{id}/next`, `POST /api/projects/{id}/sort` | which photo to label next, and let the model look at all new photos |
| `GET, DELETE /api/photos/{id}`, `GET /api/photos/{id}.jpg`, `POST /api/photos/{id}/suggest` | one photo |
| `PUT /api/photos/{id}/labels` | `[{"class": 0, "box": [left, top, right, bottom]}]`, from 0 to 1 |
| `POST /api/projects/{id}/train`, `GET /api/projects/{id}/models` | start a training, and see all models |
| `POST /api/models/{id}/stop`, `/live`, `GET /api/models/{id}/weights`, `/log` | one model |
| `GET /api/projects/{id}/versions`, `GET /api/versions/{id}.zip` | frozen labels, and one of them as a YOLO dataset |
| `GET /api/projects/{id}/quality`, `/answers.csv` | numbers per day, alerts, all answers |
| `GET, PUT /api/settings`, `GET /api/health` | settings, and a sign of life |

Environment variables: `DATA_DIR` moves the database and the photos to another folder. `ALERT_WEBHOOK` sends every new alert to an address as `{"project": "Screws", "kind": "photos changed", "at": "...", "text": "..."}`.

## Results

Measured on a free Kaggle machine with `python kaggle/run_on_kaggle.py`. All numbers are from [BCCD](https://github.com/Shenggan/BCCD_Dataset): 364 photos of blood cells with labels made by people, with the split of the dataset. The 72 test photos were used for nothing else.

**The sample model** (YOLO26s, 640 pixels):

| Class | Things in the test | Found | Answers that are right | AP50 |
|---|---|---|---|---|
| Red cells (RBC) | 805 | 75.2% | 70.0% | 0.82 |
| White cells (WBC) | 71 | 100% | 91.0% | 0.98 |
| Platelets | 69 | 65.2% | 80.4% | 0.89 |
| **all** | 945 | 76.3% | 72.2% | 0.90 |

**Does the gate decide right?**

| Trial | Right verdict | Verdict of the gate |
|---|---|---|
| The same labels, trained with another seed | not clear | not clear (F1 73.4% instead of 74.2%) |
| Trained with wrong labels: one of three is missing, one of five others has the wrong class | worse | worse (F1 69.9%), and the old model stayed live |

The gate itself, 400 trials each. For equal models, a coin decided for every test photo which of the two models answers:

| Trial | Called better | Called worse |
|---|---|---|
| Two equal models (right: never) | 3.2% | 3.2% |
| 1% of the right answers taken away | – | 94.5% |
| 2% | – | 100% |
| 3% | – | 100% |
| 5% | – | 100% |
| 10% | – | 100% |

Taking answers away is an easy case for the gate, because everything else stays the same. Two real trainings differ in many places, so there a difference must be larger to be sure.

**Is it better to label the doubtful photos first?** 40 labelled photos, then 40 more. Three repeats with other photos, 480 pixels, F1 on the test photos.

| Repeat | 40 photos | 80, doubtful ones first | 80, by chance |
|---|---|---|---|
| 1 | 66.7% | 75.5% | 74.8% |
| 2 | 71.2% | 71.3% | 75.2% |
| 3 | 70.1% | 74.9% | 72.8% |
| average | 69.3% | 73.9% | 74.3% |

**No.** More labels helped, but the doubtful photos did not help more than photos by chance. The button is still there, because with rare things or a large pile of photos it can be different. For blood cells I would not use it.

**How much work do the suggestions save?** The model had learned from only 40 photos. A box needs no work if it has the right class and shares at least 90% with the box of a person.

| New photos | Boxes | Nothing to do | Changed | Missing, added by hand | Wrong, deleted |
|---|---|---|---|---|---|
| by chance | 1,647 | 238 (14%) | 919 | 490 | 529 |
| doubtful | 1,695 | 149 (9%) | 755 | 791 | 358 |

Not much. After only 40 photos, most suggested boxes are in the right place but not exact enough for this strict rule.

**Does it notice when the photos change?** 300 trials for each line: 50 photos were drawn as "photos of users" and compared with the other 109. The model had learned from none of them.

| Change | Alerts | F1 of the model on changed photos |
|---|---|---|
| no change (right: no alert) | 0% | 74.2% |
| 10% darker | 100% | 74.5% |
| 20% darker | 100% | 74.4% |
| 40% darker | 100% | 74.5% |
| 20% less contrast | 100% | 74.2% |
| a little blurred | 100% | 74.6% |
| much blurred | 100% | 73.7% |
| no colours | **0%** | **69.4%** |
| zoomed out to a half | 100% | 79.2% |

An alert says "these photos are different", not "the answers are worse". Here the model did not mind darker or blurred photos at all. The one change that did hurt it, photos without colours, was not noticed, because none of the five signs looks at colour. A sixth sign for colour would be the next thing to add.

**How fast is an answer without a graphics card?** Measured from outside, with 60 photos of 640 x 480.

| Processor | Middle | 19 of 20 are faster than | First answer, with loading |
|---|---|---|---|
| Intel Xeon 2.0 GHz, 4 cores | 187 ms | 223 ms | 3.4 s |

Not measured: other datasets, many users at the same time, and how much faster a person labels with a stopwatch.

## Limits

- **The sample is only an example. It must not be used for medical decisions.**
- With few test photos, only large differences between two trainings are "sure". That is the truth about small tests and not a mistake of the gate.
- The watching sees that photos are different. It cannot know if the answers are wrong. A change that does not touch the five signs stays unseen, so "right" and "wrong" from people are still needed.
- Photos of a camera that never moves all look alike and would be one family. For this case there is a setting, and you bring your own split from different days.
- Only boxes. No outlines, no key points, no tracking.
- It is made for one computer. There is no login, so it answers only to the computer where it runs.

## Tests

```
pip install -r requirements-test.txt
python -m pytest
```

They need no model and no graphics card. With `RUN_MODEL_TESTS=1`, two short real trainings run too.

## Data and licences

- **Code:** AGPL-3.0, because the training uses Ultralytics, which has this licence.
- **Start model:** [YOLO26](https://docs.ultralytics.com/models/yolo26/) by Ultralytics (AGPL-3.0), trained by them on COCO. The sample model was trained from it with the photos below.
- **Photos and labels of the sample and of all measurements:** [BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset) (MIT licence, see `samples/BCCD-LICENSE.txt`).
