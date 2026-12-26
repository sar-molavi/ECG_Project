"""Check that a prediction file has the required format.

    python check_submission.py group07_cnn1d.csv

A valid file is a CSV with exactly these seven columns, in this order:

    id,prob_normal,prob_NORM,prob_MI,prob_STTC,prob_CD,prob_HYP

one row for every test record, each id once, and every probability a number between 0 and 1.
prob_normal is the binary task (normal ECG); the five prob_<class> columns are the multi-label
task (each class present or not). The checker does not compute any score.
"""
import argparse
import csv
import gzip
import io
import itertools
import os
import pickle
import sys

import numpy as np
import pandas as pd

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
PROB_COLUMNS = ["prob_normal"] + [f"prob_{c}" for c in CLASSES]
COLUMNS = ["id"] + PROB_COLUMNS
MAX_LINES = 100_000
TEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test.pkl.gz")


def _examples(values):
    return sorted(str(v) for v in values)[:3]


def _read_rows(source):
    """Read a CSV (path or open file) into a list of rows with the csv module."""
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        text = source.read()
        text = text.decode("utf-8-sig") if isinstance(text, bytes) else text
        text = text.replace("\r\n", "\n").replace("\r", "\n")      # as open() does for a path
    else:
        with open(source, encoding="utf-8-sig") as f:
            text = f.read()
    # Stop early in files with far too many lines; check() reports them.
    return list(itertools.islice(csv.reader(io.StringIO(text.lstrip("\ufeff"))), MAX_LINES))


def check(path, test_ids):
    """Check one prediction CSV (a path or an open file). Return a list of problems."""
    try:
        rows = _read_rows(path)
    except UnicodeDecodeError:
        return ["this is not a UTF-8 text file; save it as CSV with encoding UTF-8"]
    except Exception as e:  # unreadable or unparsable file
        return [f"cannot read file: {e}"]
    if len(rows) > 2 * len(test_ids) + 10:
        return [f"the file has too many lines; it needs one header line and {len(test_ids)} records"]
    if not rows or rows[0] != COLUMNS:
        got = ",".join(rows[0]) if rows else "an empty file"
        hint = ""
        if rows and rows[0][1:] == COLUMNS:
            hint = ". Remove the extra first column: with pandas, use to_csv(..., index=False)"
        elif rows and ";" in got:
            hint = ". Separate the columns with commas, not semicolons, and write decimals with a point"
        return [f"first line must be exactly '{','.join(COLUMNS)}', got {got[:200]}{hint}"]
    bad = [i + 1 for i, r in enumerate(rows) if len(r) != len(COLUMNS) and r != []]
    if bad:
        return [f"every line must have exactly {len(COLUMNS)} fields; lines {bad[:3]} do not "
                "(no index column)"]
    sub = pd.DataFrame([r for r in rows[1:] if r], columns=COLUMNS)
    problems = []
    if sub["id"].duplicated().any():
        problems.append(f"{sub['id'].duplicated().sum()} duplicated ids")
    missing = set(test_ids) - set(sub["id"])
    extra = set(sub["id"]) - set(test_ids)
    if missing:
        problems.append(f"{len(missing)} test ids missing, e.g. {_examples(missing)}")
    if extra:
        problems.append(f"{len(extra)} unknown ids, e.g. {_examples(extra)}")
    for col in PROB_COLUMNS:
        p = pd.to_numeric(sub[col], errors="coerce").to_numpy(float)
        if not np.isfinite(p).all():
            example = sub[col][~np.isfinite(p)].iloc[0]
            hint = "; write decimals with a point, not a comma" if "," in example else ""
            problems.append(f"{col} contains empty, non-numeric, NaN or infinite values, e.g. '{example[:20]}'{hint}")
        elif ((p < 0) | (p > 1)).any():
            problems.append(f"{col} must be between 0 and 1")
    return problems


def read_predictions(source):
    """Load a valid prediction CSV (path or open file) as a DataFrame indexed by id."""
    rows = _read_rows(source)
    sub = pd.DataFrame([r for r in rows[1:] if r], columns=COLUMNS)   # same parsing as check()
    return sub.set_index("id")[PROB_COLUMNS].astype(float)


def load_test_ids(path):
    """Test identifiers from the test data file (.pkl.gz or .pkl)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return [record["id"] for record in pickle.load(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", help="a prediction .csv file")
    ap.add_argument("--test", default=TEST_FILE, help="the test data file")
    args = ap.parse_args()
    test_ids = load_test_ids(args.test)
    problems = check(args.submission, test_ids)
    if problems:
        print("INVALID submission:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"OK: {args.submission} has {len(test_ids)} valid predictions.")


if __name__ == "__main__":
    main()
