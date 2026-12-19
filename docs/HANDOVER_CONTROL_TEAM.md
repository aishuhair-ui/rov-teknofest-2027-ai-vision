# Serah Terima untuk Programmer Kontrol

## Artefak
Ambil folder `deployment/` dan `docs/AI_OUTPUT_PROTOCOL.md`. Model `best.pt` harus disediakan setelah training; belum disertakan di repository.

## Menjalankan
```bash
cd deployment
pip install -r requirements.txt
python rov_inference.py --source 0 --enhancement-mode adaptive --udp 127.0.0.1:5005
```
Gunakan `--enhancement-mode fixed --recipe original` sebagai baseline pembanding. Konfigurasi default berada di `deploy_config.json`.

## Output dan batasan
Satu JSON per frame ke stdout dan opsional UDP. Lihat `AI_OUTPUT_PROTOCOL.md`. Field center_norm/bbox adalah koordinat gambar, bukan jarak metrik.

## Tanggung jawab kontrol
- Parser dan validasi schema/sequence.
- Watchdog untuk kehilangan pesan dan timeout.
- Confidence gate dan konfirmasi deteksi.
- State machine misi, pembatasan gerak dan failsafe.
- Integrasi Pixhawk melalui jalur komunikasi yang disepakati.
- Emergency stop independen.

## Uji sebelum thruster terhubung
- [ ] Kamera gagal → CAMERA_ERROR dan mode aman.
- [ ] Proses AI mati → watchdog kontrol aktif.
- [ ] CANDIDATE/STALE_FRAME/NO_DETECTION tidak memicu gerakan.
- [ ] Arah koreksi sumbu diverifikasi.
- [ ] Latensi ujung-ke-ujung diukur di Orange Pi.
- [ ] Emergency stop independen teruji.
