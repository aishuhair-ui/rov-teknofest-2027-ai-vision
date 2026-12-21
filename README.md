# ROV TEKNOFEST 2027 — AI Vision

Target eksperimen awal: **bola (ball)**. Notebook aktif menggunakan Google Colab GPU dan YOLO26n.

## Alur aktif

1. notebooks/01_train_colab.ipynb — audit dataset dan label, pertahankan train/validation/test terpisah, cek duplikasi lintas split, training dengan early stopping.
2. notebooks/02_test_colab.ipynb — evaluasi final pada test set dan prediksi gambar/video secara hemat memori.

## Pencegahan overfitting dan data leakage

- Train, validation, dan test tidak digabung.
- Validation dipakai untuk memantau generalisasi dan memilih best.pt.
- Test tidak dipakai untuk training, memilih epoch, atau tuning hyperparameter.
- Label .txt yang hilang menghentikan audit. Background yang disengaja harus memiliki file .txt kosong.
- Duplikasi gambar identik lintas split menghentikan proses.
- Untuk dataset video, split idealnya berdasarkan video/sesi/lokasi/kamera, bukan frame acak.
- Training memakai maksimum 100 epoch dan early stopping patience 15; dapat berhenti lebih cepat jika validation tidak membaik.

## Setelan Colab

YOLO26n pretrained, image size 640, batch auto (-1), workers 2, AMP aktif, cache nonaktif, augmentasi moderat. Hasil training disimpan ke Google Drive, bukan GitHub.

## Sistem target

Kamera bawah air → enhancement (diuji terpisah) → YOLO26n → data deteksi/koordinat → integrasi Pixhawk.

Notebook Colab menguji training dan inferensi offline; belum membuktikan real-time pada kamera ROV atau Orange Pi. Jangan klaim akurasi/FPS sebelum pengujian aktual.
