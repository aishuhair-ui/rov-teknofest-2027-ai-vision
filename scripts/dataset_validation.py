#!/usr/bin/env python3
"""Validasi cepat dataset YOLO (images/<split>, labels/<split>). Exit code 1 bila ada masalah.

Pemakaian: python scripts/dataset_validation.py path/ke/dataset
"""
import sys
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def check(root: Path):
    problems, n = [], 0
    for split in ("train", "val", "test"):
        d = root / "images" / split
        if not d.is_dir():
            problems.append(f"folder tidak ada: {d}")
            continue
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT):
            n += 1
            if cv2.imread(str(img)) is None:
                problems.append(f"gambar rusak: {img}")
            lab = root / "labels" / split / f"{img.stem}.txt"
            if not lab.exists():
                problems.append(f"label tidak ada: {img}")
                continue
            for i, line in enumerate(lab.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                t = line.split()
                try:
                    c, (x, y, w, h) = int(t[0]), map(float, t[1:])
                except ValueError:
                    problems.append(f"baris tidak valid: {lab}:{i}")
                    continue
                if c < 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    problems.append(f"kotak di luar rentang: {lab}:{i}")
    return n, problems


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    n, problems = check(Path(sys.argv[1]))
    for p in problems:
        print(p)
    print(f"{n} gambar diperiksa, {len(problems)} masalah")
    sys.exit(1 if problems or n == 0 else 0)
