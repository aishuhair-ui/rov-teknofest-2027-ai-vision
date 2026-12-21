#!/usr/bin/env python3
"""test_rt_enhance.py — uji fungsi + kualitas + kecepatan + stabilitas temporal untuk deployment/rt_enhance.py.

  python scripts/test_rt_enhance.py --images <folder gambar bawah air> [--report results/rt_enhance_report.md]

Keluar dengan kode != 0 bila ada uji fungsi yang gagal (bisa dipakai di CI).
Metrik kualitas adalah proksi tanpa-referensi (bukan pengganti uji mAP YOLO pada data asli).
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "deployment"))
from rt_enhance import EnhanceParams, PRESETS, RealtimeEnhancer, enhance_image  # noqa: E402
import uw_enhance as uw  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------ metrik tanpa referensi
def metrics(img):
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    ent = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    green_dom = float(g.mean() / (0.5 * (r.mean() + b.mean()) + 1e-6))          # 1.0 = netral, >1 = hijau dominan
    sharp = float(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F).var())   # blur dulu agar noise tidak mendominasi
    return dict(contrast=float(gray.std()), entropy=ent, colorful=colorful, green_dom=green_dom, sharp=sharp,
                clipped=float(((gray <= 2) | (gray >= 253)).mean() * 100))


def timeit(fn, img, n=60, warm=5):
    for _ in range(warm):
        fn(img)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(img)
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


# ------------------------------------------------------------------ video sintetis (pan + drift cahaya + noise)
def synth_video(img, n=90, seed=0):
    rng = np.random.RandomState(seed)
    H, W = img.shape[:2]
    big = cv2.resize(img, None, fx=1.3, fy=1.3)
    for i in range(n):
        x = int((big.shape[1] - W) * (0.5 + 0.5 * np.sin(i / 25.0)))
        y = int((big.shape[0] - H) * (0.5 + 0.5 * np.cos(i / 31.0)))
        fr = big[y:y + H, x:x + W].astype(np.float32)
        fr = fr * (1.0 + 0.10 * np.sin(i / 12.0)) + rng.normal(0, 3, fr.shape)
        yield np.clip(fr, 0, 255).astype(np.uint8)


def flicker(frames_out, frames_in):
    """Selisih rata-rata warna antar frame pada output DIKURANGI pada input (kedip tambahan akibat enhancement)."""
    mo = np.array([f.reshape(-1, 3).mean(0) for f in frames_out])
    mi = np.array([f.reshape(-1, 3).mean(0) for f in frames_in])
    d_out = np.abs(np.diff(mo, axis=0)).mean()
    d_in = np.abs(np.diff(mi, axis=0)).mean()
    return float(d_out), float(d_in)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--report", default=os.path.join(ROOT, "results", "rt_enhance_report.md"))
    ap.add_argument("--montage", default=os.path.join(ROOT, "results", "rt_enhance_samples.jpg"))
    ap.add_argument("--max-images", type=int, default=8)
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))[: a.max_images]
    if not files:
        sys.exit("tidak ada gambar di " + a.images)
    imgs = [cv2.imread(f) for f in files]

    # ============ 1) uji fungsi
    print("== uji fungsi ==")
    e = RealtimeEnhancer()
    for shape in [(480, 640), (479, 853), (1080, 1920), (240, 320), (97, 131)]:
        fr = (np.random.RandomState(1).rand(*shape, 3) * 255).astype(np.uint8)
        o = RealtimeEnhancer()(fr)
        check(f"bentuk/dtype terjaga {shape}", o.dtype == np.uint8 and o.ndim == 3 and o.shape[2] == 3 and max(o.shape[:2]) <= 640)
    flat = np.full((200, 300, 3), 120, np.uint8)
    o = RealtimeEnhancer()(flat)
    check("frame datar/seragam tidak menghasilkan NaN/overflow", o.dtype == np.uint8 and np.isfinite(o.astype(np.float32)).all())
    black = np.zeros((200, 300, 3), np.uint8)
    white = np.full((200, 300, 3), 255, np.uint8)
    check("frame hitam & putih tidak crash", RealtimeEnhancer()(black).shape == black.shape and RealtimeEnhancer()(white).shape == white.shape)
    eb = RealtimeEnhancer()
    eb.bypass = True
    check("bypass = identitas", np.array_equal(eb(imgs[0]), imgs[0]))
    off = RealtimeEnhancer(preset="off")
    d = np.abs(off(imgs[0]).astype(int) - cv2.resize(imgs[0], (640, 640)).astype(int)).max() if max(imgs[0].shape[:2]) > 640 else np.abs(off(imgs[0]).astype(int) - imgs[0].astype(int)).max()
    check("preset 'off' ~ identitas", d <= 1, f"(selisih maks {d})")
    try:
        RealtimeEnhancer().update(tidak_ada=1)
        check("parameter tak dikenal ditolak", False)
    except ValueError:
        check("parameter tak dikenal ditolak", True)
    x1, x2 = enhance_image(imgs[0]), enhance_image(imgs[0])
    check("deterministik (gambar sama -> hasil sama)", np.array_equal(x1, x2))
    p = EnhanceParams(dehaze=0.33, clahe=1.7)
    tmp = os.path.join(os.path.dirname(a.report), "_p.json")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    p.save(tmp)
    check("simpan/muat params JSON bolak-balik", EnhanceParams.load(tmp) == p)
    os.remove(tmp)
    ee = RealtimeEnhancer()
    ee.process(imgs[0])
    before = ee.process(imgs[0])
    ee.update(dehaze=0.0, clahe=0.0)
    after = ee.process(imgs[0])
    check("update() saat jalan mengubah hasil", not np.array_equal(before, after))
    ee = RealtimeEnhancer()
    for _ in range(5):
        ee.process(imgs[0])
    g_before = ee._gain.copy()
    ee.process(imgs[1] if len(imgs) > 1 else 255 - imgs[0])
    ee.process((255 - imgs[0]).astype(np.uint8))      # adegan sangat berbeda -> harus reset EMA
    check("pergantian adegan me-reset keadaan temporal", not np.allclose(ee._gain, g_before, atol=1e-3))

    # ============ 2) kualitas (tanpa referensi)
    print("\n== kualitas (rata-rata", len(imgs), "gambar) ==")
    variants = {
        "original": lambda im: im,
        "uw_enhance wb_clahe_fast": lambda im: uw.StreamEnhancer("wb_clahe_fast", 640)(im),
        "uw_enhance udcp_clahe": lambda im: uw.apply_recipe("udcp_clahe", uw.prescale(im, 640)),
        "uw_enhance fusion": lambda im: uw.apply_recipe("fusion", uw.prescale(im, 640)),
        "rt_enhance (default)": lambda im: enhance_image(im),
    }
    rows = {}
    for name, fn in variants.items():
        ms = [metrics(cv2.resize(fn(im), (640, 640)) if fn(im).shape[:2] != (640, 640) else fn(im)) for im in imgs]
        rows[name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        r = rows[name]
        print(f"{name:28s} contrast {r['contrast']:6.1f} | entropy {r['entropy']:.2f} | colorful {r['colorful']:6.1f} | "
              f"green_dom {r['green_dom']:.2f} | sharp {r['sharp']:7.1f} | clipped% {r['clipped']:.1f}")
    ro, rr = rows["original"], rows["rt_enhance (default)"]
    check("kontras naik", rr["contrast"] > ro["contrast"], f"({ro['contrast']:.1f} -> {rr['contrast']:.1f})")
    check("dominasi hijau turun", rr["green_dom"] < ro["green_dom"], f"({ro['green_dom']:.2f} -> {rr['green_dom']:.2f})")
    check("entropi (detail) naik", rr["entropy"] > ro["entropy"], f"({ro['entropy']:.2f} -> {rr['entropy']:.2f})")
    check("piksel terpotong (clipping) < 8%", rr["clipped"] < 8.0, f"({rr['clipped']:.1f}%)")

    # ============ 3) kecepatan
    print("\n== kecepatan (1 thread proses, CPU:", os.cpu_count(), "core) ==")
    speed = {}
    for label, shape in [("320x240", (240, 320)), ("640x480", (480, 640)), ("1280x720", (720, 1280)), ("1920x1080", (1080, 1920))]:
        fr = cv2.resize(imgs[0], (shape[1], shape[0]))
        for pname in ("green_pond", "light"):
            en = RealtimeEnhancer(preset=pname)
            med, p95 = timeit(en, fr)
            speed[(label, pname)] = (med, p95, dict(en.timings))
            print(f"{label:10s} preset={pname:10s} median {med:6.1f} ms | p95 {p95:6.1f} ms | {1000 / med:5.0f} FPS")
    check("640x480 green_pond >= 25 FPS", 1000 / speed[("640x480", "green_pond")][0] >= 25)
    check("1280x720 green_pond >= 20 FPS", 1000 / speed[("1280x720", "green_pond")][0] >= 20)

    # ============ 4) stabilitas temporal
    print("\n== kedip temporal (video sintetis 90 frame: pan + drift cahaya + noise) ==")
    vin = list(synth_video(cv2.resize(imgs[0], (640, 480))))
    res = {}
    for label, kw in [("tanpa EMA (alpha=1)", dict(gain_alpha=1, air_alpha=1, t_alpha=1, exp_alpha=1)), ("default (EMA)", {})]:
        en = RealtimeEnhancer()
        en.update(**kw)
        vout = [en(f) for f in vin]
        res[label] = flicker(vout, [cv2.resize(f, (vout[0].shape[1], vout[0].shape[0])) for f in vin])
        print(f"{label:22s} |d warna/frame| output {res[label][0]:.3f} vs input {res[label][1]:.3f}")
    check("EMA mengurangi kedip dibanding tanpa EMA", res["default (EMA)"][0] < res["tanpa EMA (alpha=1)"][0])
    check("kedip output <= 2.0x kedip input", res["default (EMA)"][0] <= 2.0 * res["default (EMA)"][1] + 0.05)

    # ============ montase + laporan
    os.makedirs(os.path.dirname(a.montage), exist_ok=True)
    tiles = []
    for im in imgs[:4]:
        a0 = cv2.resize(im, (320, 320))
        tiles.append(np.hstack([a0, cv2.resize(enhance_image(im), (320, 320))]))
    cv2.imwrite(a.montage, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])

    lines = ["# Laporan uji rt_enhance", "",
             f"Gambar uji: {len(imgs)} file dari `{os.path.basename(os.path.normpath(a.images))}` (dataset kolam hijau-keruh).",
             f"CPU: {os.cpu_count()} core, OpenCV {cv2.__version__}, numpy {np.__version__}.", "",
             "## Kualitas (rata-rata, proksi tanpa referensi)", "",
             "| varian | kontras | entropi | colorfulness | dominasi hijau | ketajaman | clipping % |", "|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        lines.append(f"| {n} | {r['contrast']:.1f} | {r['entropy']:.2f} | {r['colorful']:.1f} | {r['green_dom']:.2f} | {r['sharp']:.0f} | {r['clipped']:.1f} |")
    lines += ["", "## Kecepatan (median / p95 per frame, satu proses)", "", "| resolusi | preset | median ms | p95 ms | FPS |", "|---|---|---|---|---|"]
    for (lab, pn), (med, p95, _) in speed.items():
        lines.append(f"| {lab} | {pn} | {med:.1f} | {p95:.1f} | {1000 / med:.0f} |")
    lines += ["", "## Kedip temporal", "", "| mode | selisih warna/frame (output) | (input) |", "|---|---|---|"]
    for k, (o, i) in res.items():
        lines.append(f"| {k} | {o:.3f} | {i:.3f} |")
    lines += ["", f"## Uji fungsi: {'SEMUA LULUS' if not FAILS else 'GAGAL: ' + ', '.join(FAILS)}", "",
              "Catatan: metrik adalah proksi. Pengukuran yang menentukan tetap mAP YOLO pada validasi (lihat docs/MODEL_EVALUATION.md) "
              "dan uji di air asli.", "", f"Contoh before|after: `{os.path.relpath(a.montage, ROOT)}`", ""]
    with open(a.report, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nlaporan -> {a.report}\nmontase -> {a.montage}")
    print("\nHASIL:", "SEMUA LULUS" if not FAILS else f"{len(FAILS)} GAGAL: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
