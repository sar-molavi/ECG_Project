"""Check the final submission zip of your group before you hand it in.

    python check_zip.py group07.zip

Put this file next to check_submission.py. It checks the structure and every prediction file; it
does not judge your work and does not compute any score. The submission site runs the same check.

Problems must be fixed. Warnings are things to look at; you can still hand in.
"""
import argparse
import collections
import contextlib
import io
import os
import re
import stat
import struct
import sys
import zipfile

from check_submission import TEST_FILE, check, load_test_ids, read_predictions

MAX_ZIP_MB = 20
MAX_UNZIPPED_MB = 50
MAX_FILES = 2000
MAX_PREDICTIONS = 20       # files in predictions/
MAX_PATH = 200             # characters
MAX_CSV_MB = 2             # a prediction file is about 0.2 MB
MAX_DIRECTORY = 2_000_000  # bytes of the zip's own table of contents
FORBIDDEN = (".pkl", ".pickle", ".npy", ".npz", ".pt", ".pth", ".ckpt", ".keras", ".h5", ".hdf5", ".safetensors")
ARCHIVES = (".zip", ".rar", ".7z", ".tar", ".tgz")
REQUIRED = [("MLP", ["mlp"]), ("1D CNN", ["cnn1d"]), ("2D CNN", ["cnn2d"]), ("RNN", ["rnn"]),
            ("fusion or Transformer", ["fusion", "transformer"])]
METHOD = r"(mlp|cnn1d|cnn2d|rnn|fusion|transformer|open_[a-z0-9_]+)"


def real_members(names):
    """Zip member names without folders and clutter added by macOS or Windows."""
    return [n for n in names if not n.endswith(("/", "\\")) and not re.split(r"[/\\]", n)[-1].startswith("._")
            and re.split(r"[/\\]", n)[-1] not in (".DS_Store", "Thumbs.db", "desktop.ini")]


def strip_wrapper(names):
    """Map member name -> path with / and without a single folder that wraps the whole zip."""
    paths = {n: n.replace("\\", "/") for n in names}
    tops = {p.split("/")[0] for p in paths.values()}
    wrapped = len(tops) == 1 and all("/" in p for p in paths.values()) and not tops & {"code", "predictions"}
    return {n: p.split("/", 1)[1] if wrapped else p for n, p in paths.items()}


def has_ending(path, endings):
    path = path.lower()
    return (path[:-3] if path.endswith(".gz") else path).endswith(endings)


def _some(paths):
    paths = sorted(paths)
    return ", ".join(paths[:3]) + (f" and {len(paths) - 3} more" if len(paths) > 3 else "")


def _directory_size(source, size):
    """Bytes of the zip's table of contents, read from the end record before the zip is opened."""
    with (open(source, "rb") if isinstance(source, str) else contextlib.nullcontext(source)) as f:
        f.seek(max(0, size - 65600))
        tail = f.read()
    at = len(tail) - 22 if tail[-22:-18] == b"PK\5\6" and tail[-2:] == b"\0\0" else tail.rfind(b"PK\5\6")
    if at < 0 or len(tail) < at + 22:
        return None
    if tail[max(0, at - 20):at].startswith(b"PK\6\7"):       # zip64 is only for files above 4 GB
        return None
    return struct.unpack("<L", tail[at + 12:at + 16])[0]


def group_in(name):
    found = re.search(r"(?<![a-z])group\d{2}(?!\d)", os.path.basename(name).lower())
    return found and found[0]


def check_zip(source, test_ids, group=None, zip_name=""):
    """Check one zip (a path or an open file).

    group is e.g. "group07"; without it, the number in the zip's name or in its files is used.
    Returns {"problems": [...], "warnings": [...], "files": {path: size}, "group": group}.
    """
    problems, warnings, files = [], [], {}
    zip_name = zip_name or (source if isinstance(source, str) else "")
    named = group_in(zip_name)
    result = {"problems": problems, "warnings": warnings, "files": files, "group": group or named}
    if group and named and named != group:
        problems.append(f"the zip is named {named}, but this is the submission of {group}")
    if isinstance(source, str):
        size = os.path.getsize(source)
    else:
        source.seek(0, os.SEEK_END)
        size = source.tell()
        source.seek(0)
    if size > MAX_ZIP_MB * 1024 * 1024:
        problems.append(f"the zip is {size / 1024 / 1024:.1f} MB; the limit is {MAX_ZIP_MB} MB")
        return result
    try:
        directory = _directory_size(source, size)
        if directory is not None and directory > MAX_DIRECTORY:
            problems.append(f"the zip contains too many files; the limit is {MAX_FILES}. "
                            "Leave out virtual environments and data")
            return result
        if directory is None:
            raise zipfile.BadZipFile
        z = zipfile.ZipFile(source)
    except Exception:
        problems.append("this is not a readable .zip file")
        return result
    with z:
        try:
            group = group or named
            if not group:
                inside = [g for g in map(group_in, z.namelist()[:MAX_FILES]) if g]
                if not inside:
                    problems.append("name the zip after your group with two digits, for example group07.zip")
                    return result
                group = result["group"] = max(sorted(set(inside)), key=inside.count)
            if not named:
                warnings.append(f"please name the zip {group}.zip")
            _check_members(z, test_ids, group, problems, warnings, files)
        except Exception as e:   # damaged or unusual zip
            problems.append(f"the zip is damaged or uses an unsupported format ({type(e).__name__})")
    return result


def _check_members(z, test_ids, group, problems, warnings, files):
    # First the rules for every entry, also the ones that are ignored later. Nothing is read before
    # these pass, so a zip that is built to be harmful costs little time and memory.
    entries = z.infolist()
    members = real_members([e.filename for e in entries])
    if not members:
        problems.append("the zip is empty")
        return
    if len(entries) > MAX_FILES:
        problems.append(f"the zip contains {len(entries)} files and folders; the limit is {MAX_FILES}. "
                        "Leave out virtual environments and data")
        return
    long = [e.filename for e in entries if len(e.filename) > MAX_PATH]
    if long:
        problems.append(f"file names, with their folders, may have at most {MAX_PATH} characters: {long[0][:60]}…")
        return
    twice = [n for n, k in collections.Counter(m.replace("\\", "/").lower() for m in members).items() if k > 1]
    if twice:
        problems.append(f"the same file is in the zip twice: {_some(twice)}")
        return
    unsafe = [p for p in (e.filename.replace("\\", "/") for e in entries)
              if p.startswith("/") or ".." in p.split("/") or re.match(r"[A-Za-z]:", p)]
    if unsafe:
        problems.append(f"file paths must stay inside the zip: {_some(unsafe)}")
        return
    links = [e.filename for e in entries if stat.S_ISLNK(e.external_attr >> 16)]
    if links:
        problems.append(f"replace links with the real files: {_some(links)}")
        return
    if any(e.flag_bits & 1 for e in entries):
        problems.append("the zip is protected with a password; make one without a password")
        return
    if any(e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for e in entries):
        problems.append("the zip uses an unusual compression method; make it with the standard zip tool "
                        "of your computer (in 7-Zip: format zip, method Deflate)")
        return
    # Real compression never makes a file much larger, so such an entry hides more than it declares.
    if (len({e.header_offset for e in entries}) < len(entries)
            or any(e.compress_size > 1.13 * e.file_size + 64 or (e.is_dir() and e.file_size) for e in entries)):
        problems.append("the zip is damaged; make a new one")
        return
    paths = {p: n for n, p in strip_wrapper(members).items()}      # path as the student sees it -> member name
    files.update({p: z.getinfo(n).file_size for p, n in paths.items()})
    total = sum(e.file_size for e in entries) / 1e6
    if total > MAX_UNZIPPED_MB:
        problems.append(f"the unzipped files are {total:.0f} MB; the limit is {MAX_UNZIPPED_MB} MB. "
                        f"Largest: {_some(sorted(files, key=files.get)[-1:])}")
        return
    damaged = z.testzip()
    if damaged:
        problems.append(f"this file in the zip is damaged: {damaged}")
        return

    lower = {p.lower(): p for p in paths}
    # report
    report = f"{group}_report.pdf"
    if report in lower:
        if b"%PDF" not in z.read(paths[lower[report]])[:1024]:
            problems.append(f"{report} is not a PDF file")
    else:
        pdfs = [p for p in paths if p.lower().endswith(".pdf")]
        problems.append(f"the report must be {report} at the top level of the zip"
                        + (f"; found {_some(pdfs)}" if pdfs else ""))

    # predictions
    valid = set()
    csvs = [p for p in paths if p.lower().endswith(".csv")]
    n = sum(p.lower().startswith("predictions/") for p in csvs)
    if n > MAX_PREDICTIONS:
        problems.append(f"there are {n} files in predictions/; the limit is {MAX_PREDICTIONS}. "
                        "Submit one file per method, chosen on the validation set")
        return
    for p in sorted(csvs):
        if not p.lower().startswith("predictions/"):
            with z.open(paths[p]) as f:
                head = f.read(200)
            if b"prob_normal" in head:
                warnings.append(f"{p} looks like a prediction file, but only files in predictions/ are graded")
            continue
        name = re.fullmatch(rf"predictions/{group}_{METHOD}\.csv", p.lower())
        if not name:
            problems.append(f"{p}: the name must be predictions/{group}_<method>.csv, with method mlp, cnn1d, "
                            "cnn2d, rnn, fusion, transformer or open_<name>")
            continue
        if files[p] > MAX_CSV_MB * 1024 * 1024:
            problems.append(f"{p} is {files[p] / 1024 / 1024:.1f} MB; a prediction file is about 0.2 MB "
                            f"and may have at most {MAX_CSV_MB} MB")
            continue
        data = z.read(paths[p])
        wrong = check(io.BytesIO(data), test_ids)
        if wrong:
            problems.append(f"{p}: {'; '.join(wrong)}")
            continue
        valid.add(name[1])
        table = read_predictions(io.BytesIO(data))
        constant = [c for c in table.columns if table[c].nunique() == 1]
        if constant:
            warnings.append(f"{p}: every record has the same value in {', '.join(constant)}, which gives AUC 0.5")
    if not any(p.lower().startswith("predictions/") for p in csvs):
        problems.append("there are no prediction files (.csv) in predictions/")
    else:
        present = {os.path.basename(p).lower()[len(group) + 1:-4] for p in csvs if p.lower().startswith("predictions/")}
        for label, names in REQUIRED:
            if not present & set(names):
                expected = " or ".join(f"predictions/{group}_{n}.csv" for n in names)
                warnings.append(f"no predictions for {label} ({expected}). A method without a prediction file gets no points")

    # code
    code = [p for p in paths if p.lower().endswith((".py", ".ipynb"))]
    if not any(p.lower().startswith("code/") for p in code):
        problems.append("there is no code (.py or .ipynb) in code/" + (f"; found {_some(code)}" if code else ""))
    if "code/readme.md" not in lower:
        warnings.append("code/README.md is missing")
    if not {"code/requirements.txt", "code/environment.yml"} & set(lower):
        warnings.append("code/requirements.txt (or environment.yml) is missing")

    forbidden = [p for p in paths if has_ending(p, FORBIDDEN)]
    if forbidden:
        problems.append(f"leave out data and model checkpoints: {_some(forbidden)}")
    if any({"site-packages", "venv", ".venv", "node_modules"} & set(p.lower().split("/")) for p in paths):
        warnings.append("leave out virtual environments; requirements.txt is enough")
    archives = [p for p in paths if has_ending(p, ARCHIVES)]
    if archives:
        warnings.append(f"zip files inside the zip are not opened: {_some(archives)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", help="your final submission, e.g. group07.zip")
    ap.add_argument("--test", default=TEST_FILE, help="the test data file")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):      # file names that a Windows terminal cannot show
        sys.stdout.reconfigure(errors="replace")
    if not os.path.isfile(args.zip):
        sys.exit(f"{args.zip} does not exist")
    result = check_zip(args.zip, load_test_ids(args.test))
    if result["warnings"]:
        print("Warnings (you can still hand in):")
        for w in result["warnings"]:
            print("  -", w)
    if result["problems"]:
        print("NOT READY, please fix:")
        for p in result["problems"]:
            print("  -", p)
        sys.exit(1)
    print(f"OK: {args.zip} is ready to hand in ({len(result['files'])} files).")


if __name__ == "__main__":
    main()
