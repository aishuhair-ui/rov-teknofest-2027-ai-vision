# Panduan Training (Google Colab)

1. Buka notebook dari GitHub di Colab (File > Open notebook > GitHub), pilih runtime **GPU**.
2. Punya video saja: jalankan `00_video_to_frame.ipynb`, lalu anotasi frame-nya.
3. Jalankan `01_dataset_audit.ipynb` sampai label bersih. Ia menulis `pengaturan_notebook02.txt` dan ZIP dataset.
4. Jalankan `02_preprocessing_split.ipynb` dengan pengaturan itu. Periksa overlay label dan `karantina.csv`.
5. Uji cepat `03_training_evaluasi.ipynb`: `MODEL="yolo26n.pt"`, `IMGSZ=480`, `EPOCHS=3`, `SEEDS=[0]`.
6. Kalau lancar, jalankan eksperimen di `configs/training_config.yaml` dengan `SEEDS=[0,1,2]`.
7. Ambil paket dari `03_training_yolo/<dataset>/<RUN_TAG>/deploy/` di Drive.

Mengganti model, imgsz, epoch, augmentasi, atau data otomatis membuat run baru. Sesi Colab yang terputus bisa dilanjutkan dengan menjalankan ulang notebook.
