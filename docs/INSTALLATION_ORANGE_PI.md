# Instalasi di Orange Pi

> Belum tersertifikasi pada perangkat target. Model board, RAM, OS, dan akselerator harus dikonfirmasi.

## Instalasi
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git v4l-utils
git clone https://github.com/aishuhair-ui/rov-teknofest-2027-ai-vision.git
cd rov-teknofest-2027-ai-vision/deployment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
v4l2-ctl --list-devices
```
PyTorch/Ultralytics wheel mungkin tidak tersedia untuk setiap arsitektur Orange Pi. Jika instalasi gagal atau terlalu berat, gunakan ONNX Runtime yang kompatibel atau backend akselerator vendor setelah diuji.

## Siapkan model
Salin hasil Notebook 04 ke `deployment/models/best.pt`. Sesuaikan `deploy_config.json` dengan imgsz, prescale, class_names dan threshold hasil evaluasi. Bobot model belum disertakan.

## Uji
```bash
python rov_inference.py --source rekaman.mp4 --max-frames 200 --enhancement-mode fixed --recipe original
python rov_inference.py --source rekaman.mp4 --max-frames 200 --enhancement-mode adaptive
python rov_inference.py --source 0 --enhancement-mode adaptive --udp 127.0.0.1:5005
```
Catat FPS, p50/p95 latency, RAM, suhu, dropped frames dan durasi. Jangan menyatakan realtime sebelum pengukuran di hardware target.

AI hanya mengirim persepsi JSON. Programmer kontrol wajib memiliki watchdog, timeout, confidence gate, state machine, emergency stop dan failsafe independen. Uji tanpa thruster terlebih dahulu.
