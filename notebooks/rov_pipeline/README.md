# ROV AI Vision — Five Notebook Pipeline

This directory contains a staged Google Colab workflow for underwater ROV object detection.

## Run order

1. `01_dataset_audit.ipynb` — inspect dataset structure, image integrity, labels, duplicates and class IDs.
2. `02_dataset_merge_split.ipynb` — merge YOLO detection datasets using explicit semantic class mappings and create train/val/test splits.
3. `03_adaptive_enhancement.ipynb` — compare original, white balance, CLAHE and WB+CLAHE; prototype a lightweight per-frame heuristic selector.
4. `04_yolo_training_evaluation.ipynb` — train YOLO26n, evaluate validation/test, and export ONNX.
5. `05_realtime_inference_benchmark.ipynb` — run video inference and measure latency/FPS, optionally using adaptive enhancement.

## Important setup

- Upload datasets to Colab or mount Google Drive. Keep large raw datasets and model weights out of Git.
- In Notebook 02, edit `DATASETS` and `FINAL_CLASSES`. Each source requires its actual class-name dictionary and a reviewed mapping.
- Do not merge semantically different labels just because their names are similar.
- Random image splitting is only a baseline. For video-derived frames, split by video/session; for generalization claims, reserve a domain holdout (camera/site/water condition).
- The enhancement selector uses heuristic thresholds and is not a trained restoration network. Tune it on representative ROV footage.
- Evaluate enhancement by detector metrics and latency, not visual appearance alone.
- Notebook execution and Orange Pi performance have not been certified by committing these files. Run all cells and record results on the actual target hardware.
- Image center/bounding boxes are not metric distance. Do not drive Pixhawk directly from detections without a separately designed and tested control interface, safety gate and failsafe.

## Expected environment

Google Colab GPU is recommended for training. Notebook 05 can be run on laptop/Colab for an initial benchmark and then repeated on the exact Orange Pi model and camera. Exported ONNX compatibility and runtime performance must be verified on the target OS/architecture.

## Data layout

The notebooks expect YOLO Detection labels:
`class_id x_center y_center width height`, with normalized coordinates in [0, 1].
