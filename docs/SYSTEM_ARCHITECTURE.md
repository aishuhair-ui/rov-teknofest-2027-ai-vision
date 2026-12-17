# Arsitektur Sistem

```mermaid
flowchart LR
  A[Kamera underwater] --> B[Orange Pi]
  subgraph B[Orange Pi: tanggung jawab AI Vision]
    C[Enhancement] --> D[YOLO26] --> E[Konfirmasi K dari M frame] --> F[Pesan JSON]
  end
  F --> G[Communication interface]
  subgraph H[Tanggung jawab programmer kontrol]
    G --> I[Program kontrol] --> J[Pixhawk] --> K[ESC / Motor]
  end
```

AI Vision hanya menghasilkan data persepsi. Tidak ada kode di repo ini yang mengirim perintah ke Pixhawk atau motor.

## Alur offline
`00 video ke frame` -> anotasi manual -> `01 audit` -> `02 preprocessing + split` -> `03 training + evaluasi + paket deploy`

## Belum ditentukan
- [ ] Model dan RAM Orange Pi
- [ ] Tipe Pixhawk dan firmware
- [ ] Kamera underwater
- [ ] Jalur komunikasi final (MAVLink / UART / UDP)
- [ ] Kelas objek resmi
