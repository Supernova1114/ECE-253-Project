"""Fixed NUIPUI manifests and RGB loading. Training never loads references."""

import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

COLUMNS = ["image_id", "category", "split", "input_path", "reference_path"]
CATEGORIES = [f"LD-{i}" for i in range(1, 7)]
COUNTS = {"train": 160, "val": 20, "test": 20}


def resolve_data_path(relative, project_root, dataset_root=None):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "datasets":
        raise ValueError(f"Expected a safe project-relative datasets/... path: {relative}")
    base = Path(dataset_root) if dataset_root else Path(project_root) / "datasets"
    return base.joinpath(*path.parts[1:])


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            if set(reader.fieldnames or []) != set(COLUMNS):
                raise ValueError(f"Invalid columns in {path}: {reader.fieldnames}")
        return [dict(row) for row in reader]


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def validate_rows(rows, project_root, dataset_root=None, check_files=True):
    counts = Counter((r["split"], r["category"]) for r in rows)
    expected = Counter({(s, c): n for s, n in COUNTS.items() for c in CATEGORIES})
    if counts != expected:
        raise ValueError(f"Expected fixed 960/120/120 stratified split; got {dict(counts)}")
    for key in ("image_id", "input_path", "reference_path"):
        if len({r[key] for r in rows}) != 1200:
            raise ValueError(f"Duplicate {key}: possible split leakage")
    if {int(r["image_id"]) for r in rows} != set(range(1, 1201)):
        raise ValueError("NUIPUI IDs must be exactly 1..1200")
    all_inputs = set()
    all_references = set()
    for row in rows:
        paths = []
        for key, folder in (("input_path", "NUI Images"), ("reference_path", "Raw Images")):
            relative = Path(row[key])
            expected_parent = Path("datasets/NUIPUI/NUIPUI") / folder / row["category"]
            if relative.parent != expected_parent or int(relative.stem) != int(row["image_id"]):
                raise ValueError(f"Path/category/ID mismatch: {row}")
            path = resolve_data_path(relative, project_root, dataset_root)
            if check_files and not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path.resolve())
        if paths[0].name != paths[1].name:
            raise ValueError(f"Input/reference filenames differ: {row}")
        all_inputs.add(paths[0])
        all_references.add(paths[1])
    if len(all_inputs) != 1200 or len(all_references) != 1200 or all_inputs & all_references:
        raise ValueError("Aliased or overlapping input/reference paths")


def ensure_splits(project_root, dataset_root=None):
    """Reuse existing CSVs; fill missing views only after consistency validation."""
    root = Path(project_root)
    split_dir = root / "splits"
    paths = {s: split_dir / f"NUIPUI_{s}.csv" for s in ("splits", *COUNTS)}
    if paths["splits"].exists():
        rows = read_csv(paths["splits"])
    elif all(paths[s].exists() for s in COUNTS):
        rows = [r for s in COUNTS for r in read_csv(paths[s])]
    elif any(p.exists() for p in paths.values()):
        raise ValueError("Incomplete existing split: restore master CSV or all three partitions")
    else:
        rng = random.Random(42)
        rows = []
        for category in CATEGORIES:
            relative_dir = Path("datasets/NUIPUI/NUIPUI/NUI Images") / category
            source = resolve_data_path(relative_dir, root, dataset_root)
            images = sorted((p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
                            key=lambda p: int(p.stem))
            if len(images) != 200:
                raise ValueError(f"Expected 200 images in {source}, found {len(images)}")
            rng.shuffle(images)
            for index, path in enumerate(images):
                split = "train" if index < 160 else "val" if index < 180 else "test"
                rows.append(dict(image_id=str(int(path.stem)), category=category, split=split,
                                 input_path=(relative_dir / path.name).as_posix(),
                                 reference_path=(Path("datasets/NUIPUI/NUIPUI/Raw Images") /
                                                 category / path.name).as_posix()))
    validate_rows(rows, root, dataset_root)
    canonical = lambda records: sorted(tuple(r[k] for k in COLUMNS) for r in records)
    for split in COUNTS:
        expected = [r for r in rows if r["split"] == split]
        if paths[split].exists() and canonical(read_csv(paths[split])) != canonical(expected):
            raise ValueError(f"Existing {paths[split]} conflicts with master manifest")
    split_dir.mkdir(parents=True, exist_ok=True)
    if not paths["splits"].exists():
        write_csv(paths["splits"], rows)
    for split in COUNTS:
        if not paths[split].exists():
            write_csv(paths[split], [r for r in rows if r["split"] == split])
    return rows


def split_digest(rows):
    payload = repr(sorted(tuple(r[k] for k in COLUMNS) for r in rows)).encode()
    return hashlib.sha256(payload).hexdigest()


def load_rgb(path, size=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if size is not None:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def to_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


class NUIPUIDataset(Dataset):
    def __init__(self, rows, split, project_root, dataset_root=None, size=256, limit=None):
        if split not in COUNTS:
            raise ValueError(split)
        self.rows = sorted((r for r in rows if r["split"] == split), key=lambda r: int(r["image_id"]))
        if limit is not None:
            self.rows = self.rows[:limit]
        self.split, self.project_root, self.dataset_root, self.size = split, project_root, dataset_root, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        result = {"input": to_tensor(load_rgb(resolve_data_path(row["input_path"], self.project_root,
                                                               self.dataset_root), self.size)),
                  "image_id": row["image_id"], "category": row["category"]}
        if self.split != "train":
            result["reference"] = to_tensor(load_rgb(resolve_data_path(row["reference_path"], self.project_root,
                                                                      self.dataset_root), self.size))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--dataset-root")
    args = parser.parse_args()
    records = ensure_splits(args.project_root, args.dataset_root)
    print(f"Validated {len(records)} pairs: 960 train, 120 val, 120 test; SHA256={split_digest(records)}")
