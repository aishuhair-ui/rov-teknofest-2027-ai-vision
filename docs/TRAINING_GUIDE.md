# Panduan Training dan Deployment (Google Colab)

## Alur baru
1. Jalankan `notebooks/rov_pipeline/01_dataset_audit.ipynb`; upload ZIP YOLO dan periksa anotasi.
2. Jalankan `02_dataset_merge_split.ipynb`; isi DATASETS, names, mapping dan FINAL_CLASSES. Mapping harus ditinjau manual.
3. Jalankan `03_adaptive_enhancement.ipynb` pada frame representatif dari kamera/lingkungan target.
4. Jalankan `04_yolo_training_evaluation.ipynb` untuk baseline YOLO26n, validation, test holdout dan ONNX.
5. Jalankan `05_realtime_inference_benchmark.ipynb` pada video uji; ukur FPS dan latency.
6. Salin bobot terpilih ke `deployment/models/best.pt`; isi `deployment/deploy_config.json` sesuai eksperimen.
7. Uji fixed dan adaptive inference di Orange Pi sebelum integrasi kontrol.

Notebook lama di `notebooks/` tetap dipertahankan sebagai workflow sebelumnya. Jangan menganggap training selesai hanya karena file notebook telah diunggah.
