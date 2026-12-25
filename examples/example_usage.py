"""Minimal example on a synthetic PPG window (no dataset needed).

Run from the repository root:   python examples/example_usage.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import ppg_age


def synthetic_ppg(fs, seconds=300, heart_rate=70.0, resp_rate=15.0, seed=0):
    """A simple pulse train with respiratory modulation, for demonstration only."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    f_resp = resp_rate / 60.0
    phase = 2 * np.pi * np.cumsum(heart_rate / 60.0 * (1 + 0.05 * np.sin(2 * np.pi * f_resp * t))) / fs
    pulse = np.exp(3.0 * (np.cos(phase) - 1)) + 0.35 * np.exp(3.0 * (np.cos(phase - 1.6) - 1))
    return (1 + 0.15 * np.sin(2 * np.pi * f_resp * t)) * pulse + 0.1 * np.sin(2 * np.pi * f_resp * t) + 0.01 * rng.standard_normal(len(t))


if __name__ == "__main__":
    fs = ppg_age.config.DEFAULT_FS["pulsedb_vitaldb"]          # 125 Hz; use the sampling rate of your own data
    ppg = synthetic_ppg(fs)

    # 1) quality check on the raw window
    print("window kept by the quality check:", ppg_age.keep_window(ppg))

    # 2) the 206 features
    out = ppg_age.extract_window_features(ppg, fs)
    print("groups available:", {k: out[k] for k in ("has_morphology", "has_respiratory", "has_prv")})
    for name in ("sys_time_median", "area_onset_sys_median", "riav_median_rr_segment", "prv_MeanNN", "prv_RMSSD"):
        print(f"  {name:28s} {out['features'][name]:.4f}")

    # 3) input of the age model: 64 Hz, z-scored
    x, keep = ppg_age.prepare_age_model_input(ppg, fs)
    print("age-model input:", x.shape)

    try:
        import torch
        from ppg_age.age_model import build_age_model
        model = build_age_model().eval()                       # untrained weights: the output is not a real age
        with torch.no_grad():
            print("age-model output shape:", tuple(model(torch.from_numpy(x)).shape))
    except ImportError:
        print("torch is not installed: skipping the age model")
