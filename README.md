# ROV TEKNOFEST 2027 — AI Vision

Tahapan pengembangan dan deployment persepsi visual bawah air untuk ROV.

## Pipeline notebook (branch PR #2)
1. `notebooks/rov_pipeline/01_dataset_audit.ipynb` — audit gambar, anotasi, class IDs, duplikasi.
2. `02_dataset_merge_split.ipynb` — merge YOLO dengan mapping kelas eksplisit dan split.
3. `03_adaptive_enhancement.ipynb` — eksperimen enhancement dan selector heuristik per-frame.
4. `04_yolo_training_evaluation.ipynb` — training YOLO26n, evaluasi, export ONNX.
5. `05_realtime_inference_benchmark.ipynb` — video inference, FPS dan latency.

Notebook lama di `notebooks/` tetap dipertahankan sebagai workflow/riwayat sebelumnya. Untuk alur baru, ikuti lima notebook di atas.

## Deployment
`deployment/rov_inference.py` menjalankan kamera/video/folder → enhancement → YOLO → JSON. Mode:
- Fixed recipe: `--enhancement-mode fixed --recipe wb_clahe_fast`
- Adaptive selector: `--enhancement-mode adaptive`

Konfigurasi default dibaca dari `deployment/deploy_config.json`. File ini adalah template; sesuaikan `class_names`, model, ukuran input dan threshold berdasarkan hasil training. Model weights tidak disertakan di Git.

Contoh:
```bash
cd deployment
pip install -r requirements.txt
python rov_inference.py --source 0 --enhancement-mode adaptive
python rov_inference.py --source 0 --enhancement-mode adaptive --udp 127.0.0.1:5005
python rov_inference.py --source test.mp4 --enhancement-mode fixed --recipe original --max-frames 100
```

## Batasan & validasi
- Selector adaptive adalah heuristik berbasis brightness, contrast, blur dan color cast; bukan neural restoration.
- Threshold awal perlu dikalibrasi pada video kamera ROV. Enhancement tidak dapat memulihkan detail yang hilang akibat blur berat atau backscatter ekstrem.
- Bandingkan original vs adaptive dengan test set yang sama: mAP50-95, recall, false positives, latency/FPS.
- Jalankan tes pada Orange Pi model/OS aktual sebelum menyatakan real-time.
- Koordinat bbox/center bukan jarak fisik. Tidak ada perintah motor/Pixhawk di program AI.
- Raw datasets dan model weights besar tidak disimpan di Git.

## Struktur
- `notebooks/rov_pipeline/`: workflow Colab lima notebook
- `deployment/`: runtime inference dan enhancement
- `configs/`: konfigurasi dokumentasi
- `docs/`: arsitektur, protokol dan panduan
- `scripts/`: utilitas validasi/ekspor
