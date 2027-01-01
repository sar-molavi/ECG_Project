# What to hand in, step by step

**Deadline: Wednesday 13 January 2027 at 23:59, in both places:**

1. the project website, <https://rezacs.eu.pythonanywhere.com>
2. Blackboard

You hand in **one zip per group**, the same file in both places. `problem.pdf` mentions only Blackboard, because the website was added later. The examples below use `group07`; replace it with your own two-digit Blackboard group number everywhere.

## Overview

| Part | In the zip | Required? |
| --- | --- | --- |
| [Report](#2-write-the-report) | `group07_report.pdf` | yes |
| [Predictions](#1-make-the-prediction-files) | `predictions/group07_<method>.csv`, one per method | yes, at least five |
| [Code](#3-prepare-the-code) | `code/` with a README and a list of packages | yes |
| Innovation model | `predictions/group07_open_<name>.csv` | optional |

```
group07.zip
|-- group07_report.pdf
|-- predictions/
|   |-- group07_mlp.csv
|   |-- group07_cnn1d.csv
|   |-- group07_cnn2d.csv
|   |-- group07_rnn.csv
|   |-- group07_fusion.csv         and/or group07_transformer.csv
|   `-- group07_open_<name>.csv    optional, one per innovation model
`-- code/
    |-- README.md
    |-- requirements.txt           or environment.yml
    `-- ...                        your .py files and notebooks
```

**Do not put these in the zip:** the data, model checkpoints (`.pt`, `.pth`, `.ckpt`, `.keras`, `.h5`, `.npy`, `.pkl` and similar), virtual environments, your access code, or your slides. You show the slides at the final presentation.

## 1. Make the prediction files

Make one CSV per method, with your predictions for all 2,158 test recordings. If you tried several versions of a method, use the one you chose on the **validation set**.

| Method | File name |
| --- | --- |
| MLP | `group07_mlp.csv` |
| 1D CNN | `group07_cnn1d.csv` |
| 2D CNN | `group07_cnn2d.csv` |
| RNN | `group07_rnn.csv` |
| Fusion, Transformer, or both | `group07_fusion.csv`, `group07_transformer.csv` |
| Innovation (optional) | `group07_open_<name>.csv`, with lowercase letters, digits and `_` in the name |

Every file has these seven columns, in this order:

```
id,prob_normal,prob_NORM,prob_MI,prob_STTC,prob_CD,prob_HYP
```

- `prob_normal` is for Task A, and the other five are for Task B. Every required model needs both.
- Write **probabilities** between 0 and 1, not 0/1 decisions. ROC-AUC looks at the order of your predictions, so rounding them to 0 and 1 lowers your score.
- A recording can have several classes, so the five class probabilities do not have to sum to 1.

This code writes a correct file. Replace the two random arrays with the output of your model, in the same order as `test`:

```python
import os

import numpy as np
import pandas as pd
from ecg_data import load_split

test = load_split("test")
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

p_normal = np.random.rand(len(test))         # your model: shape (2158,)
p_classes = np.random.rand(len(test), 5)     # your model: shape (2158, 5), columns as in CLASSES

table = pd.DataFrame(p_classes, columns=[f"prob_{c}" for c in CLASSES])
table.insert(0, "prob_normal", p_normal)
table.insert(0, "id", [record["id"] for record in test])
os.makedirs("group07/predictions", exist_ok=True)
table.to_csv("group07/predictions/group07_mlp.csv", index=False)
```

Do not shuffle the test data when you predict: each row must belong to its `id`. The checker cannot see this mistake, but your AUC would be about 0.5.

Check every file. It must print `OK`:

```bash
python check_submission.py group07/predictions/group07_mlp.csv
```

**Optional: see a score first.** On the website, your group can check the score of **7 files in total**, for all models together. Each check uses a new random half of the test recordings. It is only feedback and does not count for your grade. See [ANNOUNCEMENT.md](ANNOUNCEMENT.md).

## 2. Write the report

One PDF named `group07_report.pdf`, with the **group number and the names of all members on the first page**. It should contain:

- [ ] **Data:** exploration, class balance, missing metadata, your preprocessing, and how you prevent information leakage
- [ ] **Methods:** every model, its main settings, and how it gives the probabilities for both tasks
- [ ] **Results table:** for every method, the validation ROC-AUC (Task A) and validation macro ROC-AUC (Task B), each as **mean ± standard deviation over three seeds**
- [ ] **Model selection:** how you chose each submitted model, using the validation set only
- [ ] **Discussion:** a short one for every method
- [ ] **Ablation:** what happens when you change or remove one design choice
- [ ] **Error analysis:** validation recordings that your model gets wrong, and possible reasons
- [ ] **Innovation**, if you did any: the idea, a fair comparison with your required models, and an honest discussion
- [ ] **Conclusions**

Scores from the website are not validation results. Do not use them in the results table or to choose models.

A method gets its points only with all four: a working model for both tasks, validation AUCs over three seeds, a prediction file, and a short discussion.

## 3. Prepare the code

Put your `.py` files and notebooks in `code/`, together with:

- **`requirements.txt`** (or `environment.yml`): the packages you used, with their versions.
- **`README.md`**: how to set up and run your code. You can start from this:

```markdown
# Group 07

## Setup
Python 3.11, GPU: NVIDIA T4 (Google Colab)
pip install -r requirements.txt

## Data
Set the data folder with --data, for example --data ../ECG_Project/data

## Results: one command each
| Result | Command | Seeds | Training time |
| --- | --- | --- | --- |
| MLP | python train.py --model mlp --data DATA | 0, 1, 2 | 5 min |
| 1D CNN | python train.py --model cnn1d --data DATA | 0, 1, 2 | 20 min |
```

Set the path to the data in **one place**, such as a command-line argument, so that we can run your code with our copy. If you work in notebooks, say in the README which notebook gives which result, and in which order to run them.

## 4. Make the zip

Put everything in one folder:

```
group07/
|-- group07_report.pdf
|-- predictions/
`-- code/
```

Then run this next to that folder. It works the same on Windows, macOS and Linux:

```bash
python -c "import shutil; shutil.make_archive('group07', 'zip', 'group07')"
```

You can also make the zip by hand with your computer's normal zip tool. Do not use `.rar` or `.7z`, and do not set a password. The zip can be at most **20 MB**, and **50 MB** unzipped.

## 5. Check the zip

Run this in the folder of this repository, because the checker needs `data/test.pkl.gz`. If your zip is somewhere else, give its path:

```bash
python check_zip.py group07.zip
```

- **`OK`**: the website will accept it.
- **`NOT READY`**: fix every problem in the list and make the zip again.
- **Warnings**: you can still hand in, but read them. For example, a missing prediction file means no points for that method.

| The checker says | What to do |
| --- | --- |
| `the report must be group07_report.pdf at the top level of the zip` | Rename the PDF, and do not put it in a subfolder |
| `the name must be predictions/group07_<method>.csv` | Use exactly the names in step 1 |
| `first line must be exactly …` | Use `index=False` in `to_csv`, commas between columns, and the seven columns in the right order |
| `… test ids missing` | Predict all 2,158 test recordings |
| `leave out data and model checkpoints` | Remove these files from `code/` |
| `No module named 'numpy._core'` | Update numpy to 1.26.1 or newer; you need Python 3.9 or newer |

## 6. Hand in on the website

One member does this for the group:

1. Sign in at <https://rezacs.eu.pythonanywhere.com> with your group's access code.
2. Under **Final submission**, choose your zip and press **Check zip**.
3. Look at the list of files and the warnings. Then press **Hand in**.
4. You are done when the page says **"We received your final submission"**. After *Check zip* alone, nothing is handed in yet.

You can send the zip up to **3 times**, and the last one counts. You do not see a score for it.

## 7. Hand in on Blackboard

Upload **the same zip** on Blackboard. If you later send a new version on the website, upload that version on Blackboard too.

## Final checklist

- [ ] The zip has our own group number, and so does every file name in it
- [ ] The first page of the report shows the group number and all names
- [ ] There are at least five prediction files: MLP, 1D CNN, 2D CNN, RNN, and fusion or Transformer
- [ ] `code/` has a README with one command per result, and a list of packages
- [ ] There is no data and there are no checkpoints in the zip
- [ ] `check_zip.py` prints `OK`
- [ ] The website says "We received your final submission"
- [ ] The same zip is on Blackboard

Do not wait until the last hour. If the website does not answer, wait a minute and try again. If something does not work, ask your lab teacher before the deadline.
