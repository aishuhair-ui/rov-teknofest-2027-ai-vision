# Evaluasi Model

Status: belum ada hasil evaluasi yang disahkan pada video kamera ROV. Metrik dataset publik/internal tidak boleh diklaim sebagai performa lapangan.

## Metrik
- Precision, recall, mAP50, mAP50-95 per kelas.
- Confusion matrix, false positives dan false negatives.
- AP/recall berdasarkan domain (kamera, lokasi, kejernihan, pencahayaan).
- p50/p95 latency dan FPS pada perangkat target.
- Konsistensi deteksi antar-frame dan dropped frames.

## Perbandingan enhancement
Bandingkan original, fixed recipe dan adaptive pada test set/video yang sama. Laporkan metrik deteksi dan latency, bukan kualitas visual saja. Jika enhancement mempercantik gambar tetapi menurunkan recall, jangan deploy metode tersebut.

## Validitas
- Gunakan split berdasarkan video/session bila data berasal dari video.
- Simpan domain holdout terpisah untuk uji generalisasi.
- Pilih model dan threshold pada validation; test hanya untuk pelaporan final.
- Gunakan beberapa seed untuk klaim stabilitas.
- Uji akhir dengan video ROV yang tidak masuk training.

| Model/variant | Test mAP50-95 | Recall | p95 latency (ms) | FPS | Hardware |
|---|---:|---:|---:|---:|---|
| Pending | — | — | — | — | — |
