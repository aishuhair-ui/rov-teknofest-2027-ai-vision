# Enhancement video bawah air realtime (`rt_enhance`)

Modul: `deployment/rt_enhance.py` (library) dan `deployment/rt_enhance_cli.py` (alat jalan/stel). Hanya butuh `numpy` dan `opencv-python`, jadi bisa jalan di Orange Pi tanpa GPU.

## Yang dilakukan per frame
`prescale -> white balance (gray-world) -> dehaze (Dark Channel Prior) -> CLAHE -> auto-exposure -> denoise (opsional) -> sharpen -> saturasi`

Estimasi yang mahal (gain warna, airlight, peta transmisi) dihitung di thumbnail 192 px lalu diterapkan ke frame. Semuanya dihaluskan antar frame (EMA), dan di-reset otomatis saat adegan berganti, sehingga video tidak berkedip.

## Dipakai programmer (3 cara)

**1. Satu baris di kode sendiri**
```python
from rt_enhance import RealtimeEnhancer
enh = RealtimeEnhancer(preset="green_pond")   # preset: green_pond, blue_water, low_light, light, off
out = enh(frame_bgr)                          # per frame
enh.update(dehaze=0.5, clahe=1.5)             # ubah saat jalan
enh.bypass = True                             # matikan seketika (tombol darurat)
print(enh.timings)                            # ms per tahap
```
Satu gambar lepas: `enhance_image(img)`. Pindah kamera/video: `enh.reset()`.

**2. Lewat `rov_inference.py`** (tanpa mengubah kode) — di `deploy_config.json`:
```json
{ "recipe": "rt_enhance", "rt_preset": "green_pond" }
```
atau `"rt_params": "rt_params_saya.json"` (file hasil tombol `s` di mode tune).

**3. CLI**
```
python deployment/rt_enhance_cli.py --source 0 --tune                 # slider + before|after, tombol s = simpan params
python deployment/rt_enhance_cli.py --source rekaman.mp4 --out hasil.mp4 --side-by-side
python deployment/rt_enhance_cli.py --source foto_dir/ --out hasil_dir/
python deployment/rt_enhance_cli.py --source 0 --bench 300            # ukur FPS di perangkat sendiri
```

## Parameter utama (semua ada di `EnhanceParams`)
| parameter | arti | catatan |
|---|---|---|
| `wb` (0-1) | kekuatan koreksi warna | 0.6 default; 1.0 membuat highlight jadi pink di kolam hijau |
| `dehaze` (0-1) | kekuatan penghilang kabut | 0 = mati; naikkan bila air sangat keruh |
| `t0` | batas bawah transmisi | kecil = lebih agresif tapi noise naik |
| `clahe` | kontras lokal | 0 = mati, 2-3 umum |
| `exposure` | target kecerahan rata-rata | 0 = mati |
| `sharpen`, `denoise`, `saturation` | detail dan warna | |
| `*_alpha` | kehalusan antar frame | 1 = tanpa penghalusan; kecil = stabil tapi lambat beradaptasi |
| `work_side` | resolusi kerja | turunkan (480) bila CPU kewalahan |

## Penting untuk training
Jika model YOLO dilatih pada gambar asli, `recipe: "original"` tetap aman. Jika memakai enhancement saat inference, bandingkan mAP model pada validasi yang sudah di-enhance dengan parameter YANG SAMA (`enhance_image` / `RealtimeEnhancer`) sebelum memutuskan. Enhancement yang enak dilihat belum tentu menaikkan akurasi deteksi.

## Pengujian
`python scripts/test_rt_enhance.py --images <folder gambar>` menjalankan uji fungsi, kualitas (proksi), kecepatan, dan kedip temporal, lalu menulis `results/rt_enhance_report.md`. Hasil pada 4 gambar kolam dari dataset ada di folder `results/`.

Batas yang jujur: metrik kualitas hanya proksi tanpa referensi; kecepatan diukur di CPU 2 core cloud, bukan di Orange Pi; dan belum ada uji mAP YOLO.
