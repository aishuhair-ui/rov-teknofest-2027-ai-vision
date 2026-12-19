# Arsitektur Sistem ROV AI Vision

```mermaid
flowchart LR
  A[Kamera underwater] --> B[Frame capture]
  B --> C[Quality assessment]
  C --> D[Adaptive selector]
  D --> E[Enhancement / bypass]
  E --> F[YOLO26 detector]
  F --> G[Multi-frame confirmation]
  G --> H[JSON output]
  H --> I[Program kontrol]
  I --> J[Pixhawk]
  J --> K[ESC / Motor]
```

AI Vision hanya menghasilkan data persepsi. Tidak ada kode di repo ini yang mengirim perintah gerak ke Pixhawk.

## Alur pengembangan
`Notebook 01 audit` → `02 merge/mapping/split` → `03 enhancement experiments` → `04 YOLO training/evaluation` → `05 video benchmark` → `deployment/rov_inference.py`.

## Enhancement modes
- Fixed: menerapkan satu resep dari `uw_enhance.py`, untuk kontrol eksperimen dan konsistensi.
- Adaptive: `adaptive_enhancement.py` menilai brightness, contrast, blur, dan blue/green cast pada thumbnail, lalu memilih original, CLAHE atau WB+CLAHE cepat. Voting window mengurangi pergantian resep antar-frame.

Selector adalah baseline heuristik. Threshold bukan parameter universal dan harus dituning memakai rekaman kamera ROV. Blur berat/backscatter ekstrem tidak dapat dipulihkan dengan enhancement klasik.

## Status hardware dan integrasi
- [ ] Model/RAM/OS Orange Pi dikonfirmasi
- [ ] Kamera underwater dan pencahayaan dipilih
- [ ] Tipe Pixhawk dan firmware dikonfirmasi
- [ ] Jalur komunikasi final (UDP/UART/MAVLink) disepakati
- [ ] Latency/FPS/suhu/RAM diuji di Orange Pi
- [ ] Failsafe dan watchdog diuji dengan thruster tidak terhubung

Bounding box dan center_norm adalah koordinat citra, bukan jarak fisik.
