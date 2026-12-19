# Deployment AI Vision (Orange Pi)

## Isi folder
- `rov_inference.py`: kamera/video/folder → enhancement → YOLO → JSON.
- `adaptive_enhancement.py`: selector kualitas citra dan enhancement per-frame.
- `uw_enhance.py`: resep enhancement fixed yang dapat dipakai eksperimen.
- `deploy_config.json`: konfigurasi runtime awal.
- `requirements.txt`: dependency runtime.
- `models/best.pt`: belum tersedia; salin hasil training ke folder ini.

## Mode enhancement
```bash
python rov_inference.py --source 0 --enhancement-mode adaptive
python rov_inference.py --source 0 --enhancement-mode fixed --recipe original
python rov_inference.py --source video.mp4 --enhancement-mode fixed --recipe wb_clahe_fast --max-frames 100
```
Adaptive selector menilai thumbnail frame (brightness, contrast, blur, blue/green cast), melakukan smoothing keputusan antar-frame, lalu memilih original, CLAHE atau WB+CLAHE cepat. Threshold di deploy_config.json adalah nilai awal dan wajib dituning pada video kamera ROV.

## Model
Salin `best.pt` hasil Notebook 04 ke `models/best.pt`, lalu isi `class_names` dan parameter deployment sesuai eksperimen terpilih. Jangan mengklaim model siap sebelum diuji.

## Catatan
- Output JSON mengikuti `docs/AI_OUTPUT_PROTOCOL.md`.
- Koordinat gambar bukan jarak fisik.
- Tidak ada perintah motor/Pixhawk dalam program ini.
- Ukur FPS, p50/p95 latency, RAM, suhu dan dropped frames pada Orange Pi aktual.
