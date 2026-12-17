# ROV TEKNOFEST 2027 - AI Vision

Pipeline deteksi objek bawah air (YOLO26) untuk ROV: dari video mentah sampai program inference yang mengeluarkan data deteksi untuk tim kontrol Pixhawk.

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

