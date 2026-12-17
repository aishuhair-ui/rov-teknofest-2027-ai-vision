# Evaluasi Model

**Status: belum ada model yang dievaluasi pada data ROV. Tidak ada angka akurasi yang boleh dikutip saat ini.**

Notebook 03 mengukur: mAP50, mAP50-95, precision, recall, F-beta (beta 0.5), false positive / false negative, AP per domain, evaluasi per urutan frame, uji stres air keruh sintetis, dan latensi.

Aturan:
- Model, varian enhancement, ambang, dan gerbang domain terburuk dipilih di **val**. **Test** hanya untuk melaporkan.
- Keputusan antar varian memakai minimal 3 seed.
- Latensi/FPS yang dipakai untuk keputusan harus diukur di Orange Pi.
- Uji akhir memakai video ROV yang tidak pernah masuk training.

TODO setelah training: tabel hasil per varian, performa per kelas, confusion matrix, hasil video uji, FPS di Orange Pi.
