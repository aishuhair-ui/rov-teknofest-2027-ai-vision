"""rt_enhance.py — enhancement video bawah air REALTIME (numpy + OpenCV saja).

Tujuan: memperbaiki video air keruh/hijau (kabut, warna dominan hijau, kontras rendah) dengan latensi kecil dan TANPA
kedip antar frame, supaya detektor YOLO dan operator ROV melihat gambar yang lebih jelas.

Pipeline per frame (semua estimasi mahal dilakukan di thumbnail, lalu diterapkan ke resolusi kerja):
    prescale -> white balance (gain gray-world, EMA) -> dehaze DCP (airlight + transmisi, EMA) ->
    CLAHE (luminans) -> auto-exposure (gamma, EMA) -> denoise (opsional) -> sharpen -> saturasi

Kontrol untuk programmer: semua knob ada di `EnhanceParams` (dataclass, bisa di-JSON-kan) dan bisa diubah saat jalan:

    from rt_enhance import RealtimeEnhancer
    enh = RealtimeEnhancer(preset="green_pond")       # atau RealtimeEnhancer(EnhanceParams(dehaze=0.6))
    out = enh(frame_bgr)                              # satu baris per frame
    enh.update(dehaze=0.5, clahe=1.5)                 # ubah parameter kapan saja (aman antar frame)
    print(enh.timings)                                # ms per tahap frame terakhir
    enh.bypass = True                                 # matikan enhancement seketika (frame lewat apa adanya)

Catatan: ini enhancement KLASIK (tanpa jaringan saraf) -> deterministik, ringan, jalan di Orange Pi. Parameter yang sama
harus dipakai saat membuat data training varian "enhanced" bila model dilatih di atas hasil enhancement.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, fields
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- parameter
@dataclass
class EnhanceParams:
    # resolusi
    work_side: int = 640          # sisi panjang resolusi kerja (0 = jangan diperkecil)
    est_side: int = 192           # sisi panjang thumbnail untuk estimasi (kecil = cepat)
    # white balance (gray-world, gain per kanal)
    wb: float = 0.6               # 0 = mati, 1 = penuh (0.6 = hasil tuning di rekaman kolam hijau; 1.0 membuat highlight pink)
    wb_min: float = 0.4           # batas gain per kanal
    wb_max: float = 2.0
    # dehaze (Dark Channel Prior)
    dehaze: float = 0.8           # omega 0..1 (0 = mati)
    t0: float = 0.25              # batas bawah transmisi (kecil = lebih agresif, lebih banyak noise)
    patch: int = 7                # ukuran patch dark channel di thumbnail
    gf_radius: int = 6            # radius guided filter di thumbnail
    gf_eps: float = 1e-3
    # kontras lokal & eksposur
    clahe: float = 2.0            # clipLimit (0 = mati)
    clahe_tile: int = 8
    exposure: float = 0.45        # target rata-rata luminans 0..1 (0 = mati)
    gamma_min: float = 0.6
    gamma_max: float = 1.6
    # detail & warna
    denoise: int = 0              # 0 mati; 1..3 = bilateral makin kuat
    sharpen: float = 0.5          # jumlah unsharp mask (0 = mati)
    sharpen_sigma: float = 1.2
    saturation: float = 1.0       # 1 = tidak berubah
    # stabilitas temporal
    gain_alpha: float = 0.10      # EMA gain WB       (1 = tanpa penghalusan)
    air_alpha: float = 0.10       # EMA airlight
    t_alpha: float = 0.20         # EMA peta transmisi
    exp_alpha: float = 0.15       # EMA gamma eksposur
    scene_cut: float = 35.0       # selisih rata-rata thumbnail (0-255) yang dianggap pergantian adegan -> reset EMA

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "EnhanceParams":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"parameter tidak dikenal: {sorted(unknown)}")
        return cls(**d)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "EnhanceParams":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


# preset siap pakai (titik awal; stel ulang dengan rekaman asli)
PRESETS: Dict[str, Dict] = {
    "green_pond": dict(),                                              # air kolam/danau hijau-keruh (default)
    "blue_water": dict(wb=0.5, dehaze=0.6, clahe=1.8, saturation=1.05),
    "low_light":  dict(wb=0.6, dehaze=0.4, clahe=2.5, exposure=0.5, gamma_min=0.45, denoise=2, sharpen=0.4),
    "light":      dict(est_side=128, work_side=480, dehaze=0.0, clahe=2.0, sharpen=0.3, denoise=0),   # paling murah
    "off":        dict(wb=0.0, dehaze=0.0, clahe=0.0, exposure=0.0, sharpen=0.0, saturation=1.0),
}


# --------------------------------------------------------------------------- util
def _resize_long(img: np.ndarray, side: int, interp=cv2.INTER_AREA) -> Tuple[np.ndarray, float]:
    if not side:
        return img, 1.0
    s = float(side) / float(max(img.shape[:2]))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=interp), s


def _box(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    return cv2.boxFilter(x, -1, (k, k))


def _guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp
    var = _box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def _ema(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None or prev.shape != cur.shape:
        return cur
    return (1.0 - alpha) * prev + alpha * cur


# --------------------------------------------------------------------------- enhancer
class RealtimeEnhancer:
    """Enhancer stateful untuk aliran video. Satu instans per kamera. Tidak thread-safe untuk `process` bersamaan,
    tetapi `update()` boleh dipanggil dari thread lain (parameter dibaca sekali di awal tiap frame)."""

    def __init__(self, params: Optional[EnhanceParams] = None, preset: Optional[str] = None):
        if params is None:
            params = EnhanceParams.from_dict(PRESETS[preset]) if preset else EnhanceParams()
        self.params = params
        self.bypass = False
        self.timings: Dict[str, float] = {}
        self._clahe = None
        self._clahe_key = None
        self.reset()

    # ----- kontrol
    def reset(self) -> None:
        """Lupakan keadaan temporal (panggil saat kamera ganti / video baru)."""
        self._gain = None
        self._A = None
        self._t = None
        self._gamma = None
        self._prev_thumb = None

    def update(self, **kw) -> EnhanceParams:
        """Ubah parameter saat jalan. Contoh: enh.update(dehaze=0.5, clahe=1.5)."""
        d = self.params.to_dict()
        d.update(kw)
        self.params = EnhanceParams.from_dict(d)       # validasi nama; objek baru -> aman terhadap thread lain
        return self.params

    def load_preset(self, name: str) -> EnhanceParams:
        self.params = EnhanceParams.from_dict(PRESETS[name])
        return self.params

    # ----- inti
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.process(frame)

    def process(self, frame: np.ndarray) -> np.ndarray:
        p = self.params
        if self.bypass:
            self.timings = {"total": 0.0}
            return frame
        tm: Dict[str, float] = {}
        t_all = time.perf_counter()

        def lap(name, t0):
            tm[name] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        img, _ = _resize_long(frame, p.work_side)
        thumb, _ = _resize_long(img, p.est_side)
        if thumb.shape[:2] == img.shape[:2] and thumb is img:
            thumb = img.copy()
        # pergantian adegan -> reset EMA agar tidak "menyeret" frame lama
        tf = thumb.astype(np.float32)
        if self._prev_thumb is not None and self._prev_thumb.shape == tf.shape and p.scene_cut > 0:
            if float(np.abs(tf - self._prev_thumb).mean()) > p.scene_cut:
                self.reset()
        self._prev_thumb = tf
        lap("prescale", t0)

        # ---- white balance (gain gray-world dari thumbnail)
        t0 = time.perf_counter()
        f = img.astype(np.float32) * (1.0 / 255.0)
        tfn = tf * (1.0 / 255.0)
        if p.wb > 0:
            m = tfn.reshape(-1, 3).mean(0) + 1e-6
            g = np.clip(m.mean() / m, p.wb_min, p.wb_max) ** p.wb
            self._gain = _ema(self._gain, g.astype(np.float32), p.gain_alpha)
            f *= self._gain[None, None, :]
            tfn = tfn * self._gain[None, None, :]
            np.clip(f, 0.0, 1.0, out=f)
            np.clip(tfn, 0.0, 1.0, out=tfn)
        lap("wb", t0)

        # ---- dehaze DCP (estimasi di thumbnail, EMA temporal)
        t0 = time.perf_counter()
        if p.dehaze > 0:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (p.patch, p.patch))
            dark = cv2.erode(tfn.min(axis=2), k)
            n = max(1, int(dark.size * 0.001))
            idx = np.argpartition(dark.ravel(), -n)[-n:]
            A = np.maximum(tfn.reshape(-1, 3)[idx].mean(0), 0.1).astype(np.float32)
            self._A = _ema(self._A, A, p.air_alpha)
            tt = 1.0 - p.dehaze * cv2.erode((tfn / self._A).min(axis=2), k)
            gray = cv2.cvtColor(np.clip(tfn, 0, 1), cv2.COLOR_BGR2GRAY)
            tt = _guided_filter(gray, tt.astype(np.float32), p.gf_radius, p.gf_eps)
            tt = np.clip(tt, p.t0, 1.0).astype(np.float32)
            self._t = _ema(self._t, tt, p.t_alpha)
            T = cv2.resize(self._t, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
            f = (f - self._A) / T[..., None] + self._A
            np.clip(f, 0.0, 1.0, out=f)
        lap("dehaze", t0)

        out = (f * 255.0 + 0.5).astype(np.uint8)

        # ---- CLAHE pada luminans
        t0 = time.perf_counter()
        if p.clahe > 0:
            key = (round(p.clahe, 3), int(p.clahe_tile))
            if key != self._clahe_key:
                self._clahe = cv2.createCLAHE(clipLimit=float(p.clahe), tileGridSize=(int(p.clahe_tile), int(p.clahe_tile)))
                self._clahe_key = key
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self._clahe.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        lap("clahe", t0)

        # ---- auto exposure (gamma via LUT, EMA)
        t0 = time.perf_counter()
        if p.exposure > 0:
            mean = float(np.clip(cv2.cvtColor(cv2.resize(out, (64, 64), interpolation=cv2.INTER_AREA),
                                              cv2.COLOR_BGR2GRAY).mean() / 255.0, 0.02, 0.98))
            gam = float(np.clip(np.log(p.exposure) / np.log(mean), p.gamma_min, p.gamma_max))
            self._gamma = gam if self._gamma is None else (1 - p.exp_alpha) * self._gamma + p.exp_alpha * gam
            lut = (np.power(np.arange(256, dtype=np.float32) / 255.0, self._gamma) * 255.0 + 0.5).astype(np.uint8)
            out = cv2.LUT(out, lut)
        lap("exposure", t0)

        # ---- denoise / sharpen / saturasi
        t0 = time.perf_counter()
        if p.denoise > 0:
            lv = int(min(3, p.denoise))
            out = cv2.bilateralFilter(out, 5, 20 * lv, 3 + 2 * lv)
        if p.sharpen > 0:
            blur = cv2.GaussianBlur(out, (0, 0), p.sharpen_sigma)
            out = cv2.addWeighted(out, 1.0 + p.sharpen, blur, -p.sharpen, 0)
        if abs(p.saturation - 1.0) > 1e-3:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * p.saturation, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        lap("detail", t0)

        tm["total"] = (time.perf_counter() - t_all) * 1e3
        self.timings = tm
        return out


def enhance_image(img: np.ndarray, params: Optional[EnhanceParams] = None, preset: Optional[str] = None) -> np.ndarray:
    """Untuk satu gambar lepas (bukan video): instans baru, tanpa penghalusan temporal."""
    e = RealtimeEnhancer(params, preset)
    e.update(gain_alpha=1.0, air_alpha=1.0, t_alpha=1.0, exp_alpha=1.0)
    return e.process(img)
