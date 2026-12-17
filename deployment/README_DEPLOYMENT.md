# Deployment AI Vision (Orange Pi)

## Isi folder
| File | Fungsi |
|---|---|
| `rov_inference.py` | Program utama: kamera/video -> deteksi -> JSON |
| `uw_enhance.py` | Enhancement, harus identik dengan yang dipakai saat training |
| `deploy_config.json` | Resep, imgsz, ambang, konfirmasi, timeout |
| `requirements.txt` | Dependency |
| `models/best.pt` | **Belum tersedia**, hasil training Notebook 03 |

## Menjalankan
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python rov_inference.py --source folder_gambar/            # uji dengan gambar
python rov_inference.py --source rekaman.mp4 --save out.mp4 # uji dengan video
python rov_inference.py --source 0                          # kamera USB
python rov_inference.py --source 0 --udp 127.0.0.1:5005     # kirim juga lewat UDP
```

stdout berisi satu JSON per frame (lihat `../docs/AI_OUTPUT_PROTOCOL.md`), log berada di stderr.

## Catatan
- `deploy_config.json` di repo ini hanya contoh. Pakai yang dihasilkan Notebook 03.
- Jangan mengubah `recipe` atau `prescale` tanpa melatih ulang.
- `stale_ms` = 500 adalah nilai awal. Ukur latensi di Orange Pi dulu; kalau inferensi lebih lama dari `stale_ms`, semua frame akan berstatus `STALE_FRAME`.
