# ECG Normality and Diagnostic Classification — Course Project

Deep Learning DT8028 · Halmstad University

Two tasks for every 12-lead, 10-second ECG:

- **Task A (binary):** normal (1) or abnormal (0). Normal means annotated as a normal ECG with no other diagnostic finding; abnormal means at least one annotated diagnostic finding.
- **Task B (multi-label):** which of five diagnostic classes are present (one or more per recording): `NORM` normal ECG, `MI` myocardial infarction, `STTC` ST/T change, `CD` conduction disturbance, `HYP` hypertrophy.

You may predict Task A directly or derive it from your Task B outputs. The full problem description, rules and grading are in **[problem.pdf](problem.pdf)**. Start with **[Project_Intro.ipynb](Project_Intro.ipynb)**.

## Files

| File | Content |
| --- | --- |
| `problem.pdf` | Problem description, rules, grading, and submission |
| `Project_Intro.ipynb` | Guided tour of the data and the submission format |
| `data/train_part1.pkl.gz` … `train_part5.pkl.gz` | 17,084 labelled recordings with diagnostic reports (training), in five parts |
| `data/val.pkl.gz` | 2,146 labelled recordings, no reports (validation: model selection) |
| `data/test.pkl.gz` | 2,158 recordings **without labels** (you submit predictions for these) |
| `ecg_data.py` | `load_split()`: loads a split from the compressed files |
| `render_ecg.py` | Draws a recording as a paper-style ECG image, for the 2D CNN task (you may change it or write your own renderer) |
| `check_submission.py` | Checks that a prediction CSV has the right format |
| `sample_submission.csv` | A correctly formatted (but useless) submission: every probability is 0.5 |

## Loading the data

The data files are compressed with gzip so that each file is small enough for GitHub. **There is nothing to unzip by hand and nothing extra to install**: Python reads them directly with its built-in `gzip` and `pickle` modules, on Windows, macOS and Linux.

```python
from ecg_data import load_split

train = load_split("train")   # list of 17,084 dicts (joins the five parts)
val = load_split("val")       # list of 2,146 dicts
test = load_split("test")     # list of 2,158 dicts
```

A single file can also be opened without the helper:

```python
import gzip, pickle

with gzip.open("data/val.pkl.gz", "rb") as f:
    val = pickle.load(f)
```

If you prefer plain `.pkl` files, run once `python ecg_data.py --unpack`; it writes `data/train.pkl`, `data/val.pkl` and `data/test.pkl`, which `load_split` then uses automatically. You can also unpack by hand: `gunzip -k data/*.gz` on macOS/Linux, or 7-Zip on Windows (the train parts then need to be joined in order).

## Inside each split

Each split is a Python list with one dict per recording:

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | `str` | Record identifier, e.g. `"ecg_01234"` |
| `signal` | `float32` array `(1000, 12)` | Raw voltage in mV, 10 s at 100 Hz, not filtered or normalized; columns are the leads I, II, III, aVR, aVL, aVF, V1–V6 |
| `age` | `float` | Years (90 = 90 or older) |
| `sex` | `int` | 0 = male, 1 = female |
| `height` | `float` | cm, often missing (`NaN`) |
| `weight` | `float` | kg, often missing (`NaN`) |
| `label` | `int` | Task A: 1 = normal, 0 = abnormal (train and val only) |
| `classes` | list of `str` | Task B: classes present, e.g. `["MI", "CD"]` (train and val only) |
| `report` | `str` | Free-text diagnostic report, mostly in German (**train only**) |

The reports are privileged information: you may use them while training (optional), but your models must predict from signal, images and metadata alone. Validation and test have no reports.

```python
import numpy as np

X = np.stack([r["signal"] for r in train])       # (17084, 1000, 12)
y = np.array([r["label"] for r in train])        # (17084,)   Task A
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
Y = np.array([[c in r["classes"] for c in CLASSES] for r in train], dtype=np.float32)  # (17084, 5)
```

Requirements: Python 3.8+ with numpy and pandas (also for `check_submission.py`), pillow for `render_ecg.py`, and matplotlib for the notebook:

```bash
pip install numpy pandas pillow matplotlib
```

Only load pickle files from a source you trust; these are provided by the course.

## Submission

Each prediction file is a CSV with exactly these seven columns and one row per test id:

```
id,prob_normal,prob_NORM,prob_MI,prob_STTC,prob_CD,prob_HYP
```

`prob_normal` is your probability that the recording is normal (Task A); `prob_NORM` … `prob_HYP` are your five class probabilities (Task B). All values are in [0, 1]; they need not sum to 1. Name each file `groupNN_<method>.csv` (`NN` = your two-digit Blackboard group number), e.g. `group07_cnn1d.csv`.

At the end, one group member uploads **one zip** on Blackboard:

```
group07.zip
|-- group07_report.pdf
|-- predictions/     group07_mlp.csv, group07_cnn1d.csv, group07_cnn2d.csv, group07_rnn.csv,
|                    group07_fusion.csv and/or group07_transformer.csv,
|                    group07_open_<name>.csv (optional innovation models;
|                    <name>: lowercase letters, digits, _)
`-- code/            README.md, requirements.txt (or environment.yml), your code
                     (no data, no model checkpoints; under 50 MB unzipped)
```

Check every prediction file before adding it to the zip (it must print `OK`):

```bash
python check_submission.py group07_cnn1d.csv
```

Follow the file names and the zip structure above exactly. See `problem.pdf` for details.
