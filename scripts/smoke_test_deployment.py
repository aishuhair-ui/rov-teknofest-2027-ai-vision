#!/usr/bin/env python3
"""Smoke-test enhancement modules without loading model weights or opening a camera."""
from pathlib import Path
import sys
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deployment"
sys.path.insert(0, str(DEPLOY))

import uw_enhance as uw
from adaptive_enhancement import AdaptiveStreamEnhancer


def main():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    fixed = uw.StreamEnhancer("wb_clahe_fast", long_side=320)
    fixed_out = fixed(frame)
    adaptive = AdaptiveStreamEnhancer(long_side=320, window=3)
    adaptive_out = adaptive(frame)
    assert fixed_out.shape == adaptive_out.shape == frame.shape
    assert fixed_out.dtype == adaptive_out.dtype == np.uint8
    assert adaptive.last_method in {"original", "clahe", "wb_clahe_fast"}
    adaptive.reset()
    assert len(adaptive.history) == 0
    print("PASS: fixed/adaptive enhancement shape, dtype, selector and reset")


if __name__ == "__main__":
    main()
