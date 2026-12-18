# Ball-pit underwater experiment — ROV TEKNOFEST 2027

Folder ini adalah pipeline eksperimen terpisah untuk target awal bola mandi bola. Notebook SeaClear yang sudah ada tidak ditimpa.

## Urutan
1. 00_image_quality_audit: bandingkan citra asli, white balance, CLAHE, WB+CLAHE, dan gamma. Audit visual dahulu.
2. 01_dataset_audit: audit kelas, label YOLO, pasangan gambar-label, dan contoh anotasi.
3. 02_prepare_yolo_dataset: pilih hanya kelas yang telah diverifikasi, remap ke satu kelas ball, deduplikasi exact image, dan split berdasarkan source group.
4. 03_train_evaluate_yolo: training YOLO26n, evaluasi test set, bandingkan varian, dan buat paket metadata handoff.

## Aturan data
- Nama kelas "ball" tidak membuktikan objek adalah bola mandi bola.
- Buoy/pelampung, ping-pong, bola olahraga, dan bola mandi bola tidak otomatis satu kelas.
- Isi SOURCE_CLASS_MAP setelah memeriksa kelas dan gambar di Notebook 01.
- ZIP dari video/sesi/sumber yang sama harus diberi SOURCE_GROUPS yang sama.
- Notebook 02 mensyaratkan minimal tiga source group independen; jika kurang, kumpulkan sesi/sumber independen tambahan.
- Jangan mengubah data mentah. Enhancement hanya membuat turunan.
- Metrik visual bukan bukti peningkatan deteksi. Bandingkan mAP/precision/recall pada split identik.

## Batasan saat ini
- Belum ada footage kamera ROV asli; eksperimen awal memakai dataset bawah air yang sudah tersedia.
- Notebook ini belum dijalankan pada ZIP aktual pengguna. Jalankan berurutan dan periksa hasilnya.
- Orange Pi, RAM, OS, kamera, dan runtime belum dikonfirmasi; FPS deployment belum dapat diklaim.
- AI Vision hanya mengirim deteksi. Sistem kontrol bertanggung jawab atas gerakan dan failsafe.

Jangan commit dataset mentah atau bobot model besar ke Git history. Simpan artefak melalui Release/artifact storage dan catat checksum.
