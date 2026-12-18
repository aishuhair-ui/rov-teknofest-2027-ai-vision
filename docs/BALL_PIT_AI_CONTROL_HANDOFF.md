# AI Vision ↔ ROV Control handoff

## AI Vision
- Terima frame kamera dan jalankan preprocessing yang sama dengan saat evaluasi.
- Jalankan detector dan kirim class, confidence, normalized center, bounding box, frame sequence, timestamp.
- Laporkan no-detection, camera-error, dan stale-frame.
- Jangan mengirim perintah thruster secara langsung.

## Control
- Validasi schema dan freshness.
- Terapkan confidence/persistence policy.
- Ubah hasil persepsi menjadi motion request hanya melalui controller dan state machine misi.
- Masuk ke kondisi aman jika frame kedaluwarsa, kamera gagal, atau komunikasi terputus.

## Koordinat
center_x/center_y adalah koordinat bidang gambar ternormalisasi 0..1. Ini bukan jarak meter atau posisi 3D.

## Sebelum integrasi hardware
1. Konfirmasi model Orange Pi, RAM, OS, CPU/NPU.
2. Konfirmasi kamera, resolusi, FPS, dan interface.
3. Benchmark runtime pada board sebenarnya.
4. Verifikasi preprocessing parity dan latency end-to-end.
5. Sepakati transport UART/UDP/TCP, schema, rate, dan stale timeout.
6. Uji dengan motor nonaktif sebelum uji kolam.
