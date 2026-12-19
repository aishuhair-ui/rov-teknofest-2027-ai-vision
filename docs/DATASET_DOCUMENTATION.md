# Dokumentasi Dataset

Notebook pipeline baru menerima dataset YOLO Detection dalam ZIP/folder.

## Format label
Satu baris per objek: `class_id x_center y_center width height`. Koordinat dinormalisasi 0–1. Gambar berisi objek harus memiliki file label yang sesuai.

Dataset dari Roboflow, Kaggle atau GitHub harus dikonversi ke format YOLO Detection sebelum masuk Notebook 02. Jangan mengasumsikan class ID antar dataset sama.

## Multi-dataset
Untuk setiap sumber, deklarasikan root folder, dictionary ID → nama kelas asli, dan mapping ID → kelas final. Mapping hanya boleh menyatukan kelas yang semantik anotasinya setara.

## Split dan leakage
Random image split adalah baseline. Frame dari video/session sama sebaiknya dikelompokkan ke split sama. Untuk klaim generalisasi, gunakan domain holdout terpisah (kamera, lokasi, kondisi air).

Gambar tanpa label tidak otomatis background. Pastikan tidak ada objek target sebelum dipakai sebagai negative sample.
