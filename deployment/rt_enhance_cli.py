#!/usr/bin/env python3
"""rt_enhance_cli.py — jalankan / stel / uji enhancement realtime tanpa menulis kode.

Contoh:
  python rt_enhance_cli.py --source 0 --show                      # webcam, jendela before|after
  python rt_enhance_cli.py --source 0 --tune                      # + slider parameter (tekan s = simpan JSON)
  python rt_enhance_cli.py --source rekaman.mp4 --out hasil.mp4   # proses video ke file (tanpa tampilan)
  python rt_enhance_cli.py --source foto_dir/ --out hasil_dir/    # proses folder gambar
  python rt_enhance_cli.py --source 0 --preset low_light --set dehaze=0.4 clahe=2.5 --bench 300
  rtsp/http juga bisa:  --source "rtsp://192.168.1.10:8554/cam"

Tombol di jendela: q/ESC keluar | b bypass (bandingkan) | s simpan params JSON | 1..5 preset | SPASI pause
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_enhance import EnhanceParams, PRESETS, RealtimeEnhancer  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# (nama param, min, max, skala-trackbar)  -> nilai = posisi / skala
TUNE = [("wb", 0, 1.0, 100), ("dehaze", 0, 1.0, 100), ("t0", 0.05, 0.8, 100), ("clahe", 0, 6.0, 10),
        ("exposure", 0, 0.8, 100), ("sharpen", 0, 2.0, 100), ("saturation", 0.5, 2.0, 100),
        ("denoise", 0, 3, 1), ("t_alpha", 0.02, 1.0, 100)]


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = json.loads(v) if v.lower() not in ("true", "false") else v.lower() == "true"
    return out


def open_source(src):
    """Return (kind, handle). kind: 'cam' | 'video' | 'images'."""
    if os.path.isdir(src):
        files = sorted(f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(IMG_EXT))
        return "images", files
    if os.path.isfile(src) and src.lower().endswith(IMG_EXT):
        return "images", [src]
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        sys.exit(f"[rt_enhance] sumber tidak bisa dibuka: {src}")
    return ("cam" if src.isdigit() else "video"), cap


def frames(kind, handle, loop=False):
    if kind == "images":
        while True:
            for f in handle:
                im = cv2.imread(f)
                if im is not None:
                    yield os.path.basename(f), im
            if not loop:
                return
    else:
        n = 0
        while True:
            ok, im = handle.read()
            if not ok:
                if loop and kind == "video":
                    handle.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                return
            yield f"frame_{n:06d}", im
            n += 1


def add_tuners(win, enh):
    def make(name, lo, hi, sc):
        cur = getattr(enh.params, name)
        cv2.createTrackbar(name, win, int(round(cur * sc)), int(round(hi * sc)), lambda v: None)
    for n, lo, hi, sc in TUNE:
        make(n, lo, hi, sc)


def read_tuners(win, enh):
    kw = {}
    for n, lo, hi, sc in TUNE:
        v = cv2.getTrackbarPos(n, win) / float(sc)
        v = max(lo, v)
        kw[n] = int(round(v)) if n == "denoise" else v
    enh.update(**kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="indeks kamera, file video, URL stream, file/folder gambar")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--params", help="file JSON parameter (hasil tombol 's' atau EnhanceParams.save)")
    ap.add_argument("--set", nargs="*", metavar="K=V", help="timpa parameter, mis. dehaze=0.5 clahe=1.5")
    ap.add_argument("--show", action="store_true", help="jendela before|after")
    ap.add_argument("--tune", action="store_true", help="--show + slider parameter")
    ap.add_argument("--out", help="file video (.mp4) atau folder gambar keluaran")
    ap.add_argument("--side-by-side", action="store_true", help="simpan before|after, bukan hanya after")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0, metavar="N", help="ukur FPS/latensi N frame lalu keluar")
    ap.add_argument("--loop", action="store_true")
    a = ap.parse_args()

    params = EnhanceParams.load(a.params) if a.params else (EnhanceParams.from_dict(PRESETS[a.preset]) if a.preset else EnhanceParams())
    enh = RealtimeEnhancer(params)
    if a.set:
        enh.update(**parse_set(a.set))

    kind, handle = open_source(a.source)
    show = a.show or a.tune
    win = "rt_enhance  [q keluar | b bypass | s simpan | 1-5 preset]"
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if a.tune:
            add_tuners(win, enh)

    writer, out_dir = None, None
    if a.out:
        if a.out.lower().endswith((".mp4", ".avi", ".mkv")):
            pass
        else:
            out_dir = a.out
            os.makedirs(out_dir, exist_ok=True)

    lat, n, paused, last = [], 0, False, None
    t_start = time.perf_counter()
    gen = frames(kind, handle, a.loop or show)
    preset_keys = sorted(PRESETS)
    while True:
        if not paused or last is None:
            try:
                name, im = next(gen)
            except StopIteration:
                break
            if a.tune:
                read_tuners(win, enh)
            t0 = time.perf_counter()
            out = enh(im)
            lat.append((time.perf_counter() - t0) * 1e3)
            n += 1
            last = (name, im, out)
        name, im, out = last

        shown = out
        if a.side_by_side or show:
            h = out.shape[0]
            src_small = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) if im.shape[0] != h else im
            shown = np.hstack([src_small, out])

        if a.out and not paused:
            frame_out = shown if a.side_by_side else out
            if out_dir:
                cv2.imwrite(os.path.join(out_dir, os.path.splitext(name)[0] + ".jpg"), frame_out)
            else:
                if writer is None:
                    fps = handle.get(cv2.CAP_PROP_FPS) if kind != "images" else 15
                    fps = fps if fps and fps > 1 else 15
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_out.shape[1], frame_out.shape[0]))
                writer.write(frame_out)

        if show:
            txt = f"{'BYPASS' if enh.bypass else 'ENHANCED'}  {np.mean(lat[-30:]):.1f} ms  ({1000 / max(np.mean(lat[-30:]), 1e-3):.0f} FPS)"
            disp = shown.copy()
            cv2.putText(disp, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, disp)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("b"):
                enh.bypass = not enh.bypass
            elif k == ord(" "):
                paused = not paused
            elif k == ord("s"):
                path = "rt_enhance_params.json"
                enh.params.save(path)
                print(f"[rt_enhance] parameter disimpan -> {path}")
            elif ord("1") <= k <= ord("5") and (k - ord("1")) < len(preset_keys):
                enh.load_preset(preset_keys[k - ord("1")])
                print(f"[rt_enhance] preset -> {preset_keys[k - ord('1')]}")

        if a.max_frames and n >= a.max_frames:
            break
        if a.bench and n >= a.bench:
            break

    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if lat:
        dt = time.perf_counter() - t_start
        print(f"[rt_enhance] {n} frame | median {np.median(lat):.1f} ms | p95 {np.percentile(lat, 95):.1f} ms | "
              f"enhancer {1000 / np.median(lat):.0f} FPS | end-to-end {n / dt:.0f} FPS")
        print("[rt_enhance] tahap terakhir (ms):", {k: round(v, 1) for k, v in enh.timings.items()})


if __name__ == "__main__":
    main()
