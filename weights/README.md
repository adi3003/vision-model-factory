# The sample model

| File | What it is |
|---|---|
| `blood-cells.pt` | YOLO26s, trained by this factory on Kaggle with the photos of BCCD |
| `blood-cells.json` | its test result, its limit for the score, and what normal photos look like |

Both files are made by `python kaggle/run_on_kaggle.py`. "Load the sample" on the page uses them.
The model is only an example. It must not be used for medical decisions.
Licence: AGPL-3.0, because it is made from YOLO26 by Ultralytics. The photos are from [BCCD](https://github.com/Shenggan/BCCD_Dataset) (MIT licence).
