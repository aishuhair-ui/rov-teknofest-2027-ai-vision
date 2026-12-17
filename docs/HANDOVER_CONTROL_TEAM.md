# Serah Terima untuk Programmer Kontrol

## 1. Repository
https://github.com/aishuhair-ui/rov-teknofest-2027-ai-vision

## 2. Folder yang diambil
Cukup `deployment/` dan `docs/AI_OUTPUT_PROTOCOL.md`.

## 3. File wajib
- `deployment/rov_inference.py`
- `deployment/uw_enhance.py`
- `deployment/deploy_config.json` (versi hasil training)
- `deployment/requirements.txt`
- `deployment/models/best.pt`

## 4. Cara mendapatkan best.pt
**Saat ini belum ada.** Model harus dilatih dulu (`docs/TRAINING_GUIDE.md`). Setelah jadi, tim AI membagikannya lewat GitHub Release beserta `deploy_config.json`.

## 5. Memasang dependency
Lihat `docs/INSTALLATION_ORANGE_PI.md`.

## 6. Menjalankan AI
```bash
cd deployment
python rov_inference.py --source 0 --udp 127.0.0.1:5005
```

## 7. Contoh output
```json
{"schema_version":"1.0","seq":42,"status":"DETECTED","timestamp_ms":1797509358493,"frame_age_ms":33.8,"frame":{"width":640,"height":480},"inference_ms":33.1,"detections":[{"class_id":0,"class_name":"target","confidence":0.86,"confirmed":true,"bbox_xyxy":[250.4,107.4,373.2,207.0],"center_px":[311.8,157.2],"center_norm":[0.487,0.328]}]}
```

## 8. Menerima data (contoh Python, UDP)
```python
import json, socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 5005))
s.settimeout(0.5)                      # watchdog
while True:
    try:
        msg = json.loads(s.recv(65535))
    except socket.timeout:
        print("tidak ada data AI -> mode aman"); continue
    except ValueError:
        continue
    if msg.get("schema_version") != "1.0":
        continue
    if msg["status"] == "DETECTED":
        for d in msg["detections"]:
            if d["confirmed"]:
                print(d["class_name"], d["center_norm"])
    elif msg["status"] == "CAMERA_ERROR":
        print("kamera bermasalah -> mode aman")
```

## 9. Yang disiapkan programmer kontrol
- Penerima pesan + watchdog
- Logika misi: dari `center_norm` ke keputusan gerak
- Komunikasi ke Pixhawk (MAVLink atau lainnya)
- Failsafe, arming/disarming, batas kecepatan, emergency stop

## 10. Wajib diuji sebelum tersambung ke sistem gerak
- [ ] Di meja, **tanpa propeller / thruster tidak terhubung**
- [ ] Cabut kamera saat berjalan: keluar `CAMERA_ERROR` dan kontrol masuk mode aman
- [ ] Matikan proses AI: watchdog kontrol aktif
- [ ] `CANDIDATE`, `STALE_FRAME`, `NO_DETECTION` tidak memicu gerakan
- [ ] Arah sumbu benar: objek di kiri gambar menghasilkan koreksi ke arah yang benar
- [ ] Latensi ujung ke ujung diukur di Orange Pi
- [ ] Emergency stop bekerja tanpa bergantung pada AI
- [ ] Uji di kolam dengan tali pengaman sebelum misi otonom

## File yang TIDAK diperlukan programmer kontrol
`notebooks/`, `configs/`, `scripts/`, `results/`, dataset, frame, video mentah, log training, `last.pt`.
