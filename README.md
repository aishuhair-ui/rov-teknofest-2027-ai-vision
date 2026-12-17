# ROV TEKNOFEST 2027 - AI Vision

Pipeline deteksi objek bawah air (YOLO26) untuk ROV: dari video mentah sampai program inference yang mengeluarkan data deteksi untuk tim kontrol Pixhawk.

## Status
| Bagian | Status |
|---|---|
| Notebook 00-03 | Selesai diperbaiki, diuji end-to-end dengan data sintetis kecil di CPU |
| Program inference | Selesai, diuji dengan video, UDP, kamera tidak tersedia, dan frame kedaluwarsa |
| Audit dataset ROV | **Belum** (dataset belum tersedia) |
| Training pada data ROV, `best.pt` | **Belum** |
| Uji di Google Colab GPU | **Belum** |
| Uji di Orange Pi, kamera asli, Pixhawk | **Belum** |

## Arsitektur
```
Kamera -> Orange Pi [enhancement -> YOLO26 -> konfirmasi multi-frame] -> JSON -> Program kontrol -> Pixhawk -> ESC/Motor
```
AI hanya menghasilkan data persepsi. Detail: [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)

## Struktur
```
notebooks/    4 notebook: frame, audit, preprocessing+split, training+evaluasi
deployment/   paket untuk Orange Pi / programmer kontrol
configs/      dokumentasi nilai konfigurasi awal dan class mapping
docs/         panduan, protokol output, serah terima
scripts/      validasi dataset YOLO, ekspor model
results/      hasil eksperimen (diisi setelah training)
```

## Cara pakai
1. **Dataset**: [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md) (YOLO, COCO, Pascal VOC)
2. **Notebook dan training YOLO26 di Colab**: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)
3. **Evaluasi**: [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)
4. **Inference**: [deployment/README_DEPLOYMENT.md](deployment/README_DEPLOYMENT.md)
5. **Orange Pi**: [docs/INSTALLATION_ORANGE_PI.md](docs/INSTALLATION_ORANGE_PI.md)
6. **Integrasi Pixhawk**: [docs/AI_OUTPUT_PROTOCOL.md](docs/AI_OUTPUT_PROTOCOL.md) dan [docs/HANDOVER_CONTROL_TEAM.md](docs/HANDOVER_CONTROL_TEAM.md)

## Perbaikan dari versi notebook sebelumnya
- 00: video bernama sama di subfolder berbeda tidak lagi bertabrakan; perubahan pengaturan memicu ekstraksi ulang
- 01: membaca beberapa COCO JSON dan Pascal VOC; laporan lisensi dan near-duplicate lintas grup
- 02: split dibuat ulang bila strategi/seed/rasio berubah; ZIP varian dibuat ulang bila data berubah; gambar dengan label rusak dikarantina
- 03: default YOLO26; hasil training terikat pada hash config + data; gerbang domain terburuk dipindah dari test ke val; output deployment terstruktur
