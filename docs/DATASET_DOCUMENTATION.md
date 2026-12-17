# Dokumentasi Dataset

**Status: dataset ROV belum diaudit.** Belum ada dataset yang diserahkan saat repo ini dibuat.

## Format yang dibaca
- YOLO TXT (`images/` + `labels/`, atau .txt di samping gambar)
- COCO JSON, termasuk beberapa file sekaligus (mis. ekspor Roboflow train/valid/test)
- Pascal VOC XML

## Aturan
- File label `.txt` kosong = gambar negatif terverifikasi. Gambar tanpa file label = belum dianotasi, tidak dipakai.
- Gambar yang semua kotaknya tidak valid masuk `karantina.csv` dan tidak dipakai sebagai latar.
- Frame dari satu rekaman berada dalam satu grup. Untuk evaluasi yang jujur pakai `domain_holdout`.
- Dataset enhancement atau tracking tidak otomatis bisa dipakai untuk deteksi.

## Diisi setelah audit Notebook 01
| Dataset | Sumber | Lisensi | Gambar | Kelas | Catatan |
|---|---|---|---|---|---|
| TODO | | | | | |
