# Instalasi di Orange Pi

> Langkah ini **belum diuji di Orange Pi**. Model board dan OS belum dikonfirmasi.

Asumsi: Linux 64-bit (Ubuntu/Debian), Python 3.9+, ada internet saat instalasi.

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git v4l-utils
git clone https://github.com/aishuhair-ui/rov-teknofest-2027-ai-vision.git
cd rov-teknofest-2027-ai-vision/deployment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
v4l2-ctl --list-devices      # cari indeks kamera
python rov_inference.py --source 0 --max-frames 50
```

Kalau lambat, coba berurutan: `imgsz` lebih kecil (perlu training ulang), resep enhancement lebih ringan, ekspor ONNX atau NCNN (`scripts/export_model.py`). NPU Rockchip membutuhkan RKNN Toolkit dan belum dicakup.
