# Protokol Output AI Vision (schema 1.0)

Satu objek JSON per frame. Dikirim ke stdout (satu baris per pesan) dan, bila `--udp host:port` diisi, sebagai satu datagram UDP.

## Contoh
```json
{
  "schema_version": "1.0",
  "seq": 42,
  "status": "DETECTED",
  "timestamp_ms": 1797509358493,
  "frame_age_ms": 33.8,
  "frame": {"width": 640, "height": 480},
  "inference_ms": 33.1,
  "detections": [{
    "class_id": 0,
    "class_name": "target",
    "confidence": 0.8641,
    "confirmed": true,
    "bbox_xyxy": [250.4, 107.4, 373.2, 207.0],
    "center_px": [311.8, 157.2],
    "center_norm": [0.4872, 0.3275]
  }]
}
```
(Angka di atas contoh format, bukan hasil model.)

## Field
| Field | Tipe | Arti |
|---|---|---|
| `schema_version` | string | Versi format |
| `seq` | int | Naik 1 tiap pesan |
| `status` | string | Lihat tabel status |
| `timestamp_ms` | int | Waktu frame diterima, epoch ms, jam Orange Pi |
| `frame_age_ms` | float | Umur frame saat pesan dibuat |
| `frame` | object/null | Resolusi frame asli |
| `inference_ms` | float/null | Waktu enhancement + model |
| `detections[].class_id`, `class_name` | int, string | Kelas |
| `detections[].confidence` | float 0..1 | Confidence model |
| `detections[].confirmed` | bool | Muncul konsisten di K dari M frame terakhir |
| `detections[].bbox_xyxy` | float[4] | x1, y1, x2, y2 dalam piksel frame asli, asal kiri atas |
| `detections[].center_px` | float[2] | Titik tengah, piksel |
| `detections[].center_norm` | float[2] | Titik tengah, 0..1 |

## Status
| Status | Arti | Sikap program kontrol |
|---|---|---|
| `DETECTED` | Minimal satu deteksi `confirmed` | Boleh memakai deteksi dengan `confirmed: true` |
| `CANDIDATE` | Ada deteksi, belum terkonfirmasi | Jangan bertindak |
| `NO_DETECTION` | Frame valid, objek tidak terlihat | Perlakukan sebagai objek hilang |
| `STALE_FRAME` | Frame/hasil lebih tua dari `stale_ms` | Abaikan |
| `CAMERA_ERROR` | Tidak ada frame selama `camera_timeout_s`, atau video tidak bisa dibuka | Masuk mode aman |

## Update rate dan timeout
- Satu pesan per frame yang diproses. Rate mengikuti kecepatan inferensi (belum diukur di Orange Pi).
- Saat kamera mati, `CAMERA_ERROR` diulang kira-kira tiap `camera_timeout_s`.
- Program kontrol **wajib punya watchdog sendiri**: kalau tidak ada pesan baru dalam batas waktunya (usul awal 500 ms), masuk mode aman. Proses AI bisa mati tanpa sempat mengirim apa pun.

## Data tidak valid
Buang pesan bila: JSON gagal di-parse, `schema_version` tidak dikenal, `seq` mundur (kecuali program AI baru di-restart), atau ada field wajib yang hilang. UDP boleh kehilangan paket.

## Yang tidak disediakan
- Jarak fisik ke objek (belum ada kalibrasi atau metode estimasi).
- Perintah gerak apa pun.

## Pilihan jalur komunikasi (belum diputuskan)
| Jalur | Cocok bila | Catatan |
|---|---|---|
| UDP lokal | Program kontrol berjalan di Orange Pi yang sama | Sudah tersedia (`--udp`) |
| UART | Program kontrol di MCU lain | Perlu framing + checksum, belum dibuat |
| MAVLink | Data perlu masuk ke ekosistem Pixhawk/GCS | Perlu tipe Pixhawk, firmware, dan desain pesan, belum dibuat |
