#!/usr/bin/env python3
"""Ekspor best.pt ke ONNX (atau format lain yang didukung Ultralytics, mis. ncnn).

Pemakaian: python scripts/export_model.py deployment/models/best.pt --format onnx --imgsz 960
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("weights", type=Path)
ap.add_argument("--format", default="onnx")
ap.add_argument("--imgsz", type=int, required=True, help="harus sama dengan imgsz training")
a = ap.parse_args()
if not a.weights.is_file():
    raise SystemExit(f"File bobot tidak ditemukan: {a.weights}")
print(YOLO(str(a.weights)).export(format=a.format, imgsz=a.imgsz))
