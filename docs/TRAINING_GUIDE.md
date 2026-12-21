# Panduan Training — Google Colab

## Notebook aktif

1. Buka `notebooks/01_train_colab.ipynb` di Google Colab.
2. Pilih Runtime → Change runtime type → GPU.
3. Letakkan `ball.v1i.yolo26.zip` di MyDrive atau upload saat diminta.
4. Jalankan sel berurutan. Notebook menggabungkan train + valid lama menjadi train, menjaga test, memeriksa label, lalu melatih YOLO26n.
5. Bobot disimpan di `MyDrive/ROV_TEKNOFEST_2027/training/yolo26n_ball_train_valid_merged/weights/last.pt`.
6. Buka `notebooks/02_test_colab.ipynb`, gunakan ZIP yang sama, lalu evaluasi test satu kali untuk laporan final.

## Konfigurasi awal

- Model: YOLO26n
- Resolusi: 640
- Epoch: 50
- Batch: auto (`-1`)
- AMP: aktif
- Cache: nonaktif agar RAM Colab tidak cepat habis
- Workers: 2

Jika runtime terputus, gunakan checkpoint terakhir yang tersimpan. Jangan menghapus folder run. Karena validation digabung ke train, notebook training tidak melakukan early stopping atau pemilihan epoch dengan validation.
