"""Load the project data. Uses only the Python standard library (gzip, pickle).

    from ecg_data import load_split
    train = load_split("train")     # list of dicts, one per recording
    val = load_split("val")
    test = load_split("test")

The data are gzip-compressed pickles in the folder data/. The training set is split into
several parts (train_part1.pkl.gz, train_part2.pkl.gz, ...) to keep each file small;
load_split("train") joins them in order. There is nothing to unzip by hand.

If you prefer plain .pkl files, run once:

    python ecg_data.py --unpack

which writes data/train.pkl, data/val.pkl and data/test.pkl.
"""
import argparse
import glob
import gzip
import os
import pickle
import re


def _parts(name, data_dir):
    single = os.path.join(data_dir, f"{name}.pkl.gz")
    if os.path.exists(single):
        return [single]
    parts = glob.glob(os.path.join(data_dir, f"{name}_part*.pkl.gz"))
    return sorted(parts, key=lambda p: int(re.search(r"_part(\d+)\.pkl\.gz$", p).group(1)))


def load_split(name, data_dir="data"):
    """Return the list of records of split `name` ("train", "val" or "test")."""
    plain = os.path.join(data_dir, f"{name}.pkl")
    if os.path.exists(plain):                      # already unpacked
        with open(plain, "rb") as f:
            return pickle.load(f)
    parts = _parts(name, data_dir)
    if not parts:
        raise FileNotFoundError(f"no data for split '{name}' in {os.path.abspath(data_dir)}")
    records = []
    for part in parts:
        with gzip.open(part, "rb") as f:
            records.extend(pickle.load(f))
    return records


def load_file(path):
    """Load one .pkl or .pkl.gz file."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser(description="Write plain .pkl copies of the compressed data.")
    ap.add_argument("--unpack", action="store_true", help="write train.pkl, val.pkl, test.pkl")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    if not args.unpack:
        ap.print_help()
        return
    for name in ["train", "val", "test"]:
        records = load_split(name, args.data_dir)
        out = os.path.join(args.data_dir, f"{name}.pkl")
        with open(out, "wb") as f:
            pickle.dump(records, f, protocol=4)
        print(f"wrote {out} ({len(records)} records)")


if __name__ == "__main__":
    main()
