# ECG project: score checks and final submission

You can now check your scores and hand in your project at **<https://rezacs.eu.pythonanywhere.com>**.
Sign in with your group's access code, which you get separately. Share it only within your group.

**Deadline: Wednesday 13 January 2027 at 23:59**, on both the website and Blackboard.

## Your group has 7 score checks + 1 final submission

**The 7 score checks are for the whole group and all your models together, not 7 per model.** Plan them: for example, one check for each required model and two to spare.

| | 7 score checks in total | 1 final submission |
|---|---|---|
| What you upload | one prediction CSV at a time, from any model | one zip with your report, predictions and code |
| What you see | your AUC for Task A and Task B | a receipt, no score |
| Is it graded? | No, it is only feedback | **Yes**, on all test records |
| How often | 7 times in total, for all models together | up to 3 times; the last one counts |

- Every file you confirm uses a score check, **also if you check the same file again**.
- Files with format errors and cancelled files do not use one.
- You do not choose a model type on the website. In the final zip, the file names show it, for example `group07_cnn1d.csv`.

## Hand in the final zip in both places

**[SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md) shows step by step what goes in the zip and how to make it.** In short:

1. Upload the zip on the **website** and press **Hand in**. You are done there when the page says *"We received your final submission"*.
2. Upload **the same zip** on **Blackboard**.

You need to do both before the deadline. If you send a new version on the website, make sure that Blackboard has the same version. It is easiest to upload on Blackboard last, when your zip is final.

## Check your files first

Download the latest version of this repository. It has two checkers, which run the same format checks as the website:

```bash
python check_submission.py group07_cnn1d.csv    # one prediction file
python check_zip.py group07.zip                 # the final zip
```

Fix everything until they print `OK`, and read the warnings too. The zip can be at most 20 MB (50 MB unzipped), without data or model checkpoints. The structure of the zip is described in `README.md`.

You need Python 3.9+ and numpy 1.26.1 or newer. If you see `No module named 'numpy._core'`, update numpy.

## What the scores mean

- Every score check uses a **new random half** of the test records. Your final submission is graded on **all test records**.
- The score is an estimate, not your grade. The difference is usually less than 0.01, but it can be larger.
- The same file gets a slightly different score each time. A small difference between two files, about 0.02 or less, may be chance.
- Choose your models on the **validation set**. Use a score check when you have finished choosing a model.

If something does not work, ask your lab teacher.
