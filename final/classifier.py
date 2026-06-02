"""
classifier.py
====================================================================
Loads the trained model bundle (scaler + feature selector + MLP)
and exposes a single .predict(20s_signal) -> (class_index, confidence) call.
"""
import pickle
import numpy as np
from features import rich_features

CLASS_NAMES = {0: "Relax", 1: "Focus", 2: "Blink"}
CLASS_ZH = {0: "放鬆", 1: "專注", 2: "眨眼"}


class TrainedClassifier:
    def __init__(self, model_path: str):
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        self.scaler = bundle["scaler"]
        self.selector = bundle["selector"]
        self.model = bundle["model"]

    def predict_segment(self, segment_20s: np.ndarray):
        """
        Input: a numpy array of ~10240 samples (20 s at 512 Hz from brainlink.exe).
        Output: (class_idx, confidence, all_probs)
        """
        feats = rich_features(segment_20s).reshape(1, -1)
        Xs = self.scaler.transform(feats)
        Xk = self.selector.transform(Xs)
        probs = self.model.predict_proba(Xk)[0]
        idx = int(np.argmax(probs))
        return idx, float(probs[idx]), probs

    def predict_file(self, txt_path: str):
        """Convenience: load a .txt file the way brainlink.exe writes it."""
        data = np.loadtxt(txt_path)
        return self.predict_segment(data)
