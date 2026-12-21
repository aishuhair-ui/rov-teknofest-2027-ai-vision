# ROV TEKNOFEST 2027 — AI Vision

Repository eksperimen AI Vision untuk ROV. Target eksperimen awal: **bola (ball)**. Notebook aktif menggunakan **Google Colab GPU**.

## Alur aktif — hanya 2 notebook

1. [01_train_colab.ipynb](notebooks/01_train_colab.ipynb) — upload ZIP YOLO, audit struktur, gabungkan train + validation lama menjadi train, pertahankan test, lalu training YOLO26n.
2. [02_test_colab.ipynb](notebooks/02_test_colab.ipynb) — evaluasi checkpoint pada test set dan prediksi gambar/video.

## Kebijakan split

- Train baru = train lama + validation/valid lama.
- Test lama tetap terpisah dan tidak ikut training.
- Tidak ada validation terpisah selama training. Karena itu pemilihan best epoch dan early stopping berbasis validation tidak dilakukan; checkpoint utama adalah `last.pt`.
- Jika train dan valid lama berasal dari video/sesi yang sama, penggabungan tidak memperbaiki kebocoran sumber pada test. Test idealnya berasal dari sesi/lokasi/kamera independen.

## Struktur

```
notebooks/
  01_train_colab.ipynb
  02_test_colab.ipynb
deployment/       inference dan enhancement untuk integrasi perangkat
configs/          konfigurasi dokumentasi
docs/             protokol output dan panduan integrasi
scripts/          utilitas validasi dan ekspor
results/          dokumentasi hasil
```

Notebook lama masih tersimpan sebagai arsip sementara dan bukan alur aktif. Dataset dan bobot besar disimpan di Google Drive, bukan GitHub.

## Sistem target

Kamera bawah air → enhancement (opsional, diuji terpisah) → YOLO26n → data deteksi/koordinat → integrasi program kontrol Pixhawk. Notebook Colab menguji secara offline; belum membuktikan real-time pada Orange Pi.
