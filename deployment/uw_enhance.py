"""uw_enhance.py — enhancement citra bawah air + simulasi air keruh.

Hanya butuh numpy & OpenCV. FILE YANG SAMA dipakai di:
  • Notebook 02 (membuat varian dataset), Notebook 03 (uji stres), dan
  • inference di ROV (Orange Pi) -> pipeline training == pipeline inference.
Semua fungsi menerima/mengembalikan gambar BGR uint8.
"""
import math
import numpy as np
import cv2


# ----------------------------------------------------------------------------- util
def _f(img):
    return img.astype(np.float32) / 255.0


def _u8(f):
    return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _small(img, max_side):
    """Perkecil untuk estimasi (cepat). Return (gambar_kecil, skala)."""
    s = min(1.0, max_side / float(max(img.shape[:2])))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def auto_exposure(img, target=0.42, lo=0.6, hi=1.4):
    """Gamma otomatis supaya rata-rata luminans mendekati `target` (0-1). Hasil dehaze sering terlalu gelap."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32).mean() / 255.0
    g = float(np.clip(g, 0.02, 0.98))
    gamma = float(np.clip(math.log(target) / math.log(g), lo, hi))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


# ----------------------------------------------------------------------------- koreksi warna / kontras
def wb_underwater(img, red_comp=0.7):
    """Kompensasi kanal merah (R paling cepat hilang di air) lalu gray-world."""
    f = _f(img)
    b, g, r = (f[..., i].mean() for i in range(3))
    f[..., 2] = f[..., 2] + red_comp * (g - r) * (1 - f[..., 2]) * f[..., 1]
    m = f.reshape(-1, 3).mean(0)
    f = f * (m.mean() / np.maximum(m, 1e-6))
    return _u8(f)


def wb_grayworld(img):
    f = _f(img)
    m = f.reshape(-1, 3).mean(0)
    return _u8(f * (m.mean() / np.maximum(m, 1e-6)))


def clahe_lab(img, clip=2.0, tile=8):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def gamma_correct(img, gamma=0.8):
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def denoise_nlm(img, h=3):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def unsharp(img, amount=0.6, sigma=1.5):
    """Pertajam tepi ringan (membantu objek kecil di air berkabut)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ----------------------------------------------------------------------------- dehaze (DCP / UDCP)
def _guided_filter(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k)
    mI, mp = mean(I), mean(p)
    cov = mean(I * p) - mI * mp
    var = mean(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def _dark_channel(f, patch, channels):
    m = f[..., list(channels)].min(axis=2)
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))


def _atmosphere(f, dark, top=0.001):
    n = max(1, int(dark.size * top))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = f.reshape(-1, 3)[idx].mean(0)
    return np.maximum(A, 0.1).astype(np.float32)


def _dehaze(img, channels, omega, t0, patch, max_side=640):
    f = _f(img)
    H, W = f.shape[:2]
    small, s = _small(f, max_side)
    dark = _dark_channel(small, patch, channels)
    A = _atmosphere(small, dark)
    t = 1.0 - omega * _dark_channel(small / A, patch, channels)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    t = _guided_filter(gray, t.astype(np.float32), r=max(8, patch * 2), eps=1e-3)
    t = np.clip(t, t0, 1.0)
    if s < 1.0:
        t = cv2.resize(t, (W, H), interpolation=cv2.INTER_LINEAR)
    J = (f - A) / t[..., None] + A
    return _u8(J)


def dcp_dehaze(img, omega=0.8, t0=0.25, patch=15):
    """Dark Channel Prior (He dkk.) — menghilangkan 'kabut' / backscatter. Estimasi di 640px lalu diterapkan ke resolusi penuh."""
    return auto_exposure(_dehaze(img, (0, 1, 2), omega, t0, patch))


def udcp_dehaze(img, omega=0.8, t0=0.25, patch=15):
    """Underwater DCP (Drews dkk.): dark channel hanya dari kanal G & B, karena R sudah melemah di air."""
    return auto_exposure(_dehaze(img, (0, 1), omega, t0, patch))


# ----------------------------------------------------------------------------- retinex
def retinex_msrcp(img, sigmas=(15, 80, 250), low=1.0, high=99.0):
    """Multi-Scale Retinex with Color Preservation: meratakan pencahayaan tidak merata, menjaga rona warna."""
    f = img.astype(np.float32)
    H, W = f.shape[:2]
    inten = f.sum(2) / 3.0 + 1.0
    small, s = _small(inten, 640)
    acc = np.zeros_like(inten)
    for sg in sigmas:
        L = cv2.GaussianBlur(small, (0, 0), max(1.0, sg * s))
        if s < 1.0:
            L = cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)
        acc += np.log(inten) - np.log(L + 1e-6)
    acc /= len(sigmas)
    lo, hi = np.percentile(acc, [low, high])
    msr = np.clip((acc - lo) / (hi - lo + 1e-6), 0, 1) * 255.0
    amp = np.minimum(255.0 / (f.max(2) + 1.0), msr / inten)
    return np.clip(f * amp[..., None], 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- fusion (Ancuti dkk., reimplementasi sederhana)
def _gpyr(x, n):
    g = [x]
    for _ in range(n - 1):
        g.append(cv2.pyrDown(g[-1]))
    return g


def _lpyr(x, n):
    g = _gpyr(x, n)
    l = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(n - 1)]
    l.append(g[-1])
    return l


def fusion_enhance(img, levels=5):
    """I1 = koreksi warna; I2 = I1 -> bilateral -> CLAHE. Bobot: Laplacian + kontras lokal + saliency + exposedness."""
    i1 = wb_underwater(img)
    i2 = clahe_lab(cv2.bilateralFilter(i1, 5, 30, 30))
    ins, ws = [_f(i1), _f(i2)], []
    for x in ins:
        gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        wl = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        wlc = (gray - cv2.GaussianBlur(gray, (0, 0), 3)) ** 2
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
        sal = np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 3) - lab.reshape(-1, 3).mean(0), axis=2)
        sal /= sal.max() + 1e-6
        we = np.exp(-((gray - 0.5) ** 2) / (2 * 0.25 ** 2))
        ws.append(wl / (wl.max() + 1e-6) + wlc / (wlc.max() + 1e-6) + sal + we)
    s = ws[0] + ws[1] + 1e-6
    ws = [w / s for w in ws]
    n = max(2, min(levels, int(math.log2(min(img.shape[:2]))) - 2))
    fused = None
    for x, w in zip(ins, ws):
        lp, gp = _lpyr(x, n), _gpyr(w, n)
        cur = [l * g[..., None] for l, g in zip(lp, gp)]
        fused = cur if fused is None else [a + b for a, b in zip(fused, cur)]
    out = fused[-1]
    for k in range(n - 2, -1, -1):
        out = cv2.pyrUp(out, dstsize=(fused[k].shape[1], fused[k].shape[0])) + fused[k]
    return _u8(out)


# ----------------------------------------------------------------------------- resolusi kerja & WB cepat (stabil antar frame)
def prescale(img, long_side):
    """Perkecil ke sisi panjang `long_side` (INTER_AREA). WAJIB dipanggil SEBELUM enhancement, baik saat membuat
    dataset training maupun saat inference -> parameter berbasis piksel (unsharp, blur, patch) setara."""
    if not long_side:
        return img
    s = float(long_side) / float(max(img.shape[:2]))
    return img if s >= 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _wb_gain(img):
    """Gain gray-world per kanal (BGR) dari thumbnail 160x90: murah dan bisa dihaluskan antar frame."""
    t = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32).mean(0) + 1e-6
    return np.clip(t.mean() / t, 0.5, 3.0).astype(np.float32)


def _apply_gain(img, gain):
    return np.clip(img.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def wb_fast(img):
    return _apply_gain(img, _wb_gain(img))


# ----------------------------------------------------------------------------- resep
RECIPES = {   # nama varian -> fungsi (None = tidak diubah)
    "original":       None,
    "clahe":          lambda im: clahe_lab(im),
    "gamma":          lambda im: gamma_correct(im, 0.8),
    "wb":             lambda im: wb_underwater(im),
    "wb_clahe":       lambda im: clahe_lab(wb_underwater(im)),
    "wb_fast":        lambda im: wb_fast(im),
    "wb_clahe_fast":  lambda im: clahe_lab(wb_fast(im)),
    "wb_clahe_sharp": lambda im: unsharp(clahe_lab(wb_underwater(im))),
    "denoise_clahe":  lambda im: clahe_lab(denoise_nlm(im)),
    "dcp":            lambda im: dcp_dehaze(im),
    "udcp":           lambda im: udcp_dehaze(im),
    "udcp_clahe":     lambda im: clahe_lab(udcp_dehaze(im)),
    "wb_dcp":         lambda im: dcp_dehaze(wb_underwater(im)),
    "retinex":        lambda im: retinex_msrcp(wb_underwater(im)),
    "fusion":         lambda im: fusion_enhance(im),
}
RECIPE_INFO = {
    "original":       "tanpa perubahan (pembanding wajib)",
    "clahe":          "kontras lokal pada luminans",
    "gamma":          "terangkan gambar gelap (gamma 0.8)",
    "wb":             "koreksi warna bawah air (kompensasi merah + gray-world)",
    "wb_clahe":       "koreksi warna + CLAHE — ringan, cocok Orange Pi",
    "wb_fast":        "gray-world cepat dari thumbnail (stabil bila dihaluskan EMA di ROV) — paling murah",
    "wb_clahe_fast":  "wb_fast + CLAHE — kandidat utama realtime",
    "wb_clahe_sharp": "wb_clahe + penajaman tepi ringan",
    "denoise_clahe":  "denoise NLM + CLAHE — lambat",
    "dcp":            "dehaze Dark Channel Prior — melawan kabut/backscatter",
    "udcp":           "dehaze khusus bawah air (kanal G,B) — melawan kabut + warna",
    "udcp_clahe":     "UDCP + CLAHE",
    "wb_dcp":         "koreksi warna lalu DCP",
    "retinex":        "koreksi warna + Multi-Scale Retinex (ratakan pencahayaan)",
    "fusion":         "fusi multi-skala (lambat)",
}


def apply_recipe(name, img):
    fn = RECIPES[name]
    return img if fn is None else fn(img)


class StreamEnhancer:
    """Enhancement untuk aliran video di ROV: prescale -> resep. Untuk resep *_fast gain warna dihaluskan antar frame (EMA)
    supaya warna tidak berkedip. Saat TRAINING gain dihitung per-frame (tanpa EMA); rata-ratanya sama, selisihnya kecil."""

    def __init__(self, recipe, long_side=None, alpha=0.1):
        assert recipe in RECIPES, recipe
        self.recipe, self.long_side, self.alpha, self.gain = recipe, long_side, alpha, None

    def reset(self):
        self.gain = None

    def __call__(self, img):
        img = prescale(img, self.long_side)
        if self.recipe in ("wb_fast", "wb_clahe_fast"):
            g = _wb_gain(img)
            self.gain = g if self.gain is None else (1.0 - self.alpha) * self.gain + self.alpha * g
            out = _apply_gain(img, self.gain)
            return clahe_lab(out) if self.recipe == "wb_clahe_fast" else out
        return apply_recipe(self.recipe, img)


# ----------------------------------------------------------------------------- simulasi air keruh
def simulate_turbidity(img, strength=0.5, seed=0):
    """Degradasi sintetis berbasis model pembentukan citra bawah air:  I = J*t + B*(1-t).

    t = exp(-beta_c * d) per kanal (merah melemah paling cepat), d = kedalaman semu (jauh di atas, dekat di bawah +
    noise frekuensi rendah), B = warna backscatter (biru/hijau/cokelat acak), ditambah blur hamburan, noise sensor, dan
    'marine snow'. strength 0 = tidak berubah, 1 = sangat keruh. Deterministik terhadap `seed`.
    Ini APROKSIMASI untuk uji stres/augmentasi — bukan pengganti rekaman air keruh nyata.
    """
    if strength <= 0:
        return img.copy()
    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    f = _f(img)
    H, W = f.shape[:2]
    h, w = max(4, int(H * min(1, 320 / max(H, W)))), max(4, int(W * min(1, 320 / max(H, W))))
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32)
    noise = cv2.resize(rng.rand(4, 4).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    d = 1.0 - yy * rng.uniform(0.4, 0.8) + 0.2 * rng.uniform(-1, 1) * xx + 0.4 * (noise - 0.5)
    d = cv2.resize(np.clip(d, 0.1, 1.6), (W, H), interpolation=cv2.INTER_LINEAR)

    beta = (0.15 + 2.6 * float(strength)) * np.array(
        [rng.uniform(0.4, 0.7), rng.uniform(0.6, 0.9), rng.uniform(1.3, 1.9)], dtype=np.float32)   # B, G, R
    t = np.exp(-beta[None, None, :] * d[..., None])
    water = [np.array(c, np.float32) for c in
             ([0.60, 0.50, 0.12], [0.30, 0.60, 0.22], [0.18, 0.34, 0.38])]       # BGR: biru-hijau, hijau, cokelat
    Binf = water[rng.randint(len(water))] * rng.uniform(0.5, 0.95) * (1.0 - 0.35 * strength)

    tm = t.mean(2)
    sigma = (0.002 + 0.006 * strength) * max(H, W)
    if sigma > 0.4:
        blur = cv2.GaussianBlur(f, (0, 0), sigma)
        wgt = np.clip(1.3 * (1 - tm), 0, 0.9)[..., None]
        f = f * (1 - wgt) + blur * wgt
    out = f * t + Binf[None, None, :] * (1 - t)

    n_snow = int(60 * strength * H * W / (640 * 480))
    if n_snow > 0:
        snow = np.zeros((H, W), np.float32)
        for _ in range(n_snow):
            cv2.circle(snow, (int(rng.randint(0, W)), int(rng.randint(0, H))), int(rng.randint(1, max(2, max(H, W) // 300 + 2))),
                       float(rng.uniform(0.3, 0.8)), -1)
        snow = cv2.GaussianBlur(snow, (0, 0), 1.0)
        out = out + 0.5 * snow[..., None] * (0.4 + 0.6 * Binf.mean())
    out = out + rng.normal(0, 0.004 + 0.014 * strength, out.shape).astype(np.float32)
    return _u8(out)
