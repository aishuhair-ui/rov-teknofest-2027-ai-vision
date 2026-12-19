# Laporan uji rt_enhance

Gambar uji: 4 file dari `samples` (dataset kolam hijau-keruh).
CPU: 2 core, OpenCV 5.0.0, numpy 2.5.3.

## Kualitas (rata-rata, proksi tanpa referensi)

| varian | kontras | entropi | colorfulness | dominasi hijau | ketajaman | clipping % |
|---|---|---|---|---|---|---|
| original | 45.2 | 7.38 | 78.2 | 2.40 | 13 | 0.0 |
| uw_enhance wb_clahe_fast | 48.5 | 7.53 | 57.6 | 1.02 | 39 | 0.0 |
| uw_enhance udcp_clahe | 51.2 | 7.56 | 88.1 | 3.55 | 47 | 0.0 |
| uw_enhance fusion | 40.9 | 7.30 | 51.2 | 1.01 | 18 | 0.0 |
| rt_enhance (default) | 48.4 | 7.52 | 74.1 | 1.66 | 71 | 0.0 |

## Kecepatan (median / p95 per frame, satu proses)

| resolusi | preset | median ms | p95 ms | FPS |
|---|---|---|---|---|
| 320x240 | green_pond | 4.5 | 4.6 | 224 |
| 320x240 | light | 2.5 | 2.6 | 398 |
| 640x480 | green_pond | 11.2 | 11.6 | 89 |
| 640x480 | light | 5.8 | 5.9 | 172 |
| 1280x720 | green_pond | 8.5 | 9.1 | 118 |
| 1280x720 | light | 5.2 | 5.3 | 193 |
| 1920x1080 | green_pond | 10.5 | 10.9 | 96 |
| 1920x1080 | light | 5.0 | 5.1 | 202 |

## Kedip temporal

| mode | selisih warna/frame (output) | (input) |
|---|---|---|
| tanpa EMA (alpha=1) | 0.343 | 0.681 |
| default (EMA) | 0.258 | 0.681 |

## Uji fungsi: SEMUA LULUS

Catatan: metrik adalah proksi. Pengukuran yang menentukan tetap mAP YOLO pada validasi (lihat docs/MODEL_EVALUATION.md) dan uji di air asli.

Contoh before|after: `results/rt_enhance_samples.jpg`
