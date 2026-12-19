"""rov_inference.py - AI Vision ROV: kamera/video/folder -> enhancement -> YOLO -> pesan JSON.

Contoh:
  python rov_inference.py --source 0
  python rov_inference.py --source 0 --udp 127.0.0.1:5005
  python rov_inference.py --source rekaman.mp4 --save hasil.mp4
  python rov_inference.py --source folder_gambar/

Satu baris JSON per frame di stdout (dan datagram UDP bila --udp diisi). Log manusia di stderr.
Format pesan: lihat docs/AI_OUTPUT_PROTOCOL.md. Skrip ini hanya PERSEPSI: tidak mengirim perintah ke motor/Pixhawk.
Tidak bergantung pada Google Colab.
"""
import argparse
import glob
import json
import os
import socket
import sys
import threading
import time
from collections import deque

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uw_enhance as uw  # noqa: E402
from adaptive_enhancement import AdaptiveStreamEnhancer  # noqa: E402

SCHEMA_VERSION = "1.0"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def log(*a):
    print("[rov]", *a, file=sys.stderr, flush=True)


def iou_xyxy(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Confirmer:
    """Terkonfirmasi bila kelas yang sama muncul (IoU >= iou) di >= k dari m frame terakhir."""

    def __init__(self, k=3, m=5, iou=0.3):
        self.k, self.m, self.iou = max(1, min(k, m)), max(1, m), iou
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=max(0, self.m - 1))

    def update(self, dets):
        flags = []
        for d in dets:
            n = 1 + sum(any(p[5] == d[5] and iou_xyxy(p, d) >= self.iou for p in past) for past in self.hist)
            flags.append(n >= self.k)
        self.hist.append(dets)
        return flags


class LatestFrame:
    """Membaca kamera di thread terpisah, menyimpan hanya frame terbaru + waktu tangkapnya."""

    def __init__(self, src):
        self.src = src
        self.lock = threading.Lock()
        self.frame, self.t_mono, self.t_wall, self.n, self.stop = None, 0.0, 0.0, 0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        cap, last_ok = None, 0.0
        while not self.stop:
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.src)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                last_ok = time.monotonic()
            ok, im = cap.read()
            if not ok:
                if time.monotonic() - last_ok > 2.0:
                    log("kamera tidak memberi frame, mencoba membuka ulang")
                    cap.release()
                    cap = None
                time.sleep(0.02)
                continue
            last_ok = time.monotonic()
            with self.lock:
                self.frame, self.t_mono, self.t_wall, self.n = im, last_ok, time.time(), self.n + 1
        if cap is not None:
            cap.release()

    def read(self, last_n, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.lock:
                if self.frame is not None and self.n != last_n:
                    return self.n, self.frame.copy(), self.t_mono, self.t_wall
            time.sleep(0.002)
        return None

    def close(self):
        self.stop = True
        self.t.join(timeout=2.0)


def frames(source, cam_timeout):
    """Yield (frame atau None bila kamera gagal, waktu_monotonic, waktu_epoch)."""
    if os.path.isdir(source):
        for p in sorted(f for f in glob.glob(os.path.join(source, "*")) if f.lower().endswith(IMG_EXT)):
            im = cv2.imread(p)
            if im is None:
                log("gambar tidak terbaca:", p)
                continue
            yield im, time.monotonic(), time.time()
    elif str(source).isdigit() or str(source).startswith(("/dev/", "rtsp://", "udp://")):
        cam, n = LatestFrame(int(source) if str(source).isdigit() else source), 0
        try:
            while True:
                got = cam.read(n, cam_timeout)
                if got is None:
                    yield None, time.monotonic(), time.time()
                else:
                    n, im, tm, tw = got
                    yield im, tm, tw
        finally:
            cam.close()
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            yield None, time.monotonic(), time.time()
            return
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield im, time.monotonic(), time.time()
        cap.release()


def message(seq, status, t_wall, t_mono, shape=None, ms=None, dets=()):
    return dict(
        schema_version=SCHEMA_VERSION, seq=seq, status=status,
        timestamp_ms=int(t_wall * 1000),
        frame_age_ms=round((time.monotonic() - t_mono) * 1000, 1),
        frame=None if shape is None else dict(width=int(shape[1]), height=int(shape[0])),
        inference_ms=ms, detections=list(dets),
    )


def describe(raw, flags, names, sx, sy, W, H):
    out = []
    for (x1, y1, x2, y2, c, k), ok in zip(raw, flags):
        b = [min(max(x1 * sx, 0), W), min(max(y1 * sy, 0), H), min(max(x2 * sx, 0), W), min(max(y2 * sy, 0), H)]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out.append(dict(class_id=k, class_name=names.get(k, str(k)), confidence=round(c, 4), confirmed=bool(ok),
                        bbox_xyxy=[round(v, 1) for v in b], center_px=[round(cx, 1), round(cy, 1)],
                        center_norm=[round(cx / W, 4), round(cy / H, 4)]))
    return out


def default_model():
    for p in ("models/best.pt", "models/best.onnx"):
        if os.path.exists(os.path.join(HERE, p)):
            return os.path.join(HERE, p)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=default_model(), help="default: models/best.pt di samping skrip ini")
    ap.add_argument("--source", required=True, help="indeks kamera (0), /dev/videoN, rtsp://..., file video, atau folder gambar")
    ap.add_argument("--recipe")
    ap.add_argument("--enhancement-mode", choices=("fixed", "adaptive"), help="fixed memakai recipe; adaptive memilih original/CLAHE/WB+CLAHE per frame")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--prescale", type=int)
    ap.add_argument("--conf", type=float)
    ap.add_argument("--iou", type=float)
    ap.add_argument("--confirm-k", type=int)
    ap.add_argument("--confirm-m", type=int)
    ap.add_argument("--stale-ms", type=float, help="frame lebih tua dari ini (ms) tidak boleh dipakai kontrol")
    ap.add_argument("--camera-timeout", type=float, help="detik tanpa frame sebelum status CAMERA_ERROR")
    ap.add_argument("--udp", help="host:port tujuan datagram JSON (opsional)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", help="simpan video beranotasi (.mp4)")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()

    cfg = {}
    cp = os.path.join(HERE, "deploy_config.json")
    if os.path.exists(cp):
        with open(cp, encoding="utf-8") as f:
            cfg = json.load(f)

    def opt(cli, key, default):
        if cli is not None:
            return cli
        return cfg[key] if cfg.get(key) is not None else default

    if not a.model or not os.path.exists(a.model):
        log("Model tidak ditemukan. Latih dulu dengan notebook 03, lalu taruh best.pt di deployment/models/ atau isi --model.")
        sys.exit(2)
    recipe = opt(a.recipe, "recipe", "original")
    enhancement_mode = opt(a.enhancement_mode, "enhancement_mode", "fixed")
    imgsz = opt(a.imgsz, "imgsz", 640)
    conf = opt(a.conf, "conf", 0.25)
    iou = opt(a.iou, "nms_iou", 0.6)
    stale_ms = opt(a.stale_ms, "stale_ms", 500.0)
    cam_timeout = opt(a.camera_timeout, "camera_timeout_s", 1.0)
    names = {int(i): n for i, n in (cfg.get("class_names") or {}).items()}
    conf_f = Confirmer(opt(a.confirm_k, "confirm_k", 3), opt(a.confirm_m, "confirm_m", 5))
    pre = opt(a.prescale, "prescale", imgsz)

    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    if not names:
        names = dict(getattr(model, "names", None) or {})
    if enhancement_mode == "adaptive":
        enh = AdaptiveStreamEnhancer(long_side=pre, window=int(cfg.get("adaptive_window", 5)),
                                     blur_floor=float(cfg.get("adaptive_blur_floor", 12.0)),
                                     dark_threshold=float(cfg.get("adaptive_dark_threshold", 65.0)),
                                     low_contrast=float(cfg.get("adaptive_low_contrast", 38.0)),
                                     contrast_threshold=float(cfg.get("adaptive_contrast_threshold", 52.0)),
                                     color_cast_threshold=float(cfg.get("adaptive_color_cast_threshold", 28.0)))
    else:
        enh = uw.StreamEnhancer(recipe, long_side=pre, alpha=0.1)
    sock = dest = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))

    def emit(msg):
        line = json.dumps(msg, ensure_ascii=False)
        print(line, flush=True)
        if sock:
            try:
                sock.sendto(line.encode("utf-8"), dest)
            except OSError as e:
                log("UDP gagal:", e)

    log(f"model={a.model} enhancement_mode={enhancement_mode} resep={recipe} prescale={pre} imgsz={imgsz} conf={conf:.2f} "
        f"konfirmasi={conf_f.k}/{conf_f.m} stale={stale_ms}ms")
    # pemanasan, supaya frame pertama tidak salah dianggap kedaluwarsa
    import numpy as np
    model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)

    writer, seq = None, 0
    try:
        for frame, t_mono, t_wall in frames(a.source, cam_timeout):
            if a.max_frames is not None and seq >= a.max_frames:
                break
            if frame is None:
                conf_f.reset()
                enh.reset()
                emit(message(seq, "CAMERA_ERROR", t_wall, t_mono))
                seq += 1
                continue
            H, W = frame.shape[:2]
            if (time.monotonic() - t_mono) * 1000 > stale_ms:
                conf_f.reset()
                emit(message(seq, "STALE_FRAME", t_wall, t_mono, frame.shape))
                seq += 1
                continue
            t0 = time.perf_counter()
            proc = enh(frame)
            r = model.predict(proc, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
            ms = round((time.perf_counter() - t0) * 1000, 1)  # enhancement + model
            raw = [(*b.xyxy[0].tolist(), float(b.conf[0]), int(b.cls[0])) for b in r.boxes]
            if (time.monotonic() - t_mono) * 1000 > stale_ms:
                conf_f.reset()
                emit(message(seq, "STALE_FRAME", t_wall, t_mono, frame.shape, ms))
                seq += 1
                continue
            flags = conf_f.update(raw)
            dets = describe(raw, flags, names, W / proc.shape[1], H / proc.shape[0], W, H)
            status = "DETECTED" if any(flags) else ("CANDIDATE" if raw else "NO_DETECTION")
            emit(message(seq, status, t_wall, t_mono, frame.shape, ms, dets))
            seq += 1
            if a.show or a.save:
                vis = frame.copy()
                for d in dets:
                    x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
                    color = (0, 220, 0) if d["confirmed"] else (160, 160, 160)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis, f'{d["class_name"]} {d["confidence"]:.2f}', (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if a.save:
                    if writer is None:
                        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
                    writer.write(vis)
                if a.show:
                    cv2.imshow("rov", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        log("dihentikan")
    finally:
        if writer is not None:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
