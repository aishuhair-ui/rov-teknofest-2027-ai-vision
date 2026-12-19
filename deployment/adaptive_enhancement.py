"""Lightweight per-frame adaptive underwater enhancement for ROV inference.

Uses low-resolution image-quality metrics to choose among existing OpenCV recipes.
This is a heuristic selector, not a learned restoration model. Severe blur/backscatter
cannot be reconstructed. All input/output frames are BGR uint8.
"""
from collections import Counter, deque
import cv2
import numpy as np
import uw_enhance as uw


class AdaptiveStreamEnhancer:
    def __init__(self, long_side=640, window=5, blur_floor=12.0,
                 dark_threshold=65.0, low_contrast=38.0,
                 contrast_threshold=52.0, color_cast_threshold=28.0):
        self.long_side = long_side
        self.history = deque(maxlen=max(1, int(window)))
        self.blur_floor = blur_floor
        self.dark_threshold = dark_threshold
        self.low_contrast = low_contrast
        self.contrast_threshold = contrast_threshold
        self.color_cast_threshold = color_cast_threshold
        self.fast_enhancer = uw.StreamEnhancer("wb_clahe_fast", long_side=None, alpha=0.1)

    def reset(self):
        self.history.clear()
        self.fast_enhancer.reset()

    @staticmethod
    def assess(bgr):
        small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        means = small.astype(np.float32).mean(axis=(0, 1))  # B,G,R
        # Positive means blue/green channels dominate red.
        color_cast = float((means[0] + means[1]) * 0.5 - means[2])
        return {
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "blur_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "blue_green_cast": color_cast,
        }

    def choose(self, metrics):
        # Enhancement is deliberately bypassed when blur is severe: sharpening cannot
        # recover information that the camera did not capture.
        if metrics["blur_laplacian_var"] < self.blur_floor:
            return "original"
        if (metrics["brightness"] < self.dark_threshold
                or metrics["contrast"] < self.low_contrast
                or metrics["blue_green_cast"] > self.color_cast_threshold):
            return "wb_clahe_fast"
        if metrics["contrast"] < self.contrast_threshold:
            return "clahe"
        return "original"

    def __call__(self, frame_bgr):
        working = uw.prescale(frame_bgr, self.long_side)
        metrics = self.assess(working)
        proposed = self.choose(metrics)
        self.history.append(proposed)
        selected = Counter(self.history).most_common(1)[0][0]
        if selected == "original":
            output = working
        elif selected == "clahe":
            output = uw.clahe_lab(working)
        elif selected == "wb_clahe_fast":
            output = self.fast_enhancer(working)
        else:
            raise RuntimeError("Unsupported adaptive recipe: " + selected)
        self.last_metrics = metrics
        self.last_method = selected
        return output
