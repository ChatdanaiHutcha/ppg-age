"""Smoke tests on synthetic signals. Run from the repository root:  python -m pytest tests  (or  python tests/test_smoke.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))

import numpy as np
import ppg_age
from example_usage import synthetic_ppg


def test_feature_names():
    assert len(ppg_age.FEATURE_NAMES) == 206 and len(set(ppg_age.FEATURE_NAMES)) == 206
    assert [len(v) for v in ppg_age.FEATURE_GROUPS.values()] == [133, 28, 45]


def test_extract_and_inversion():
    fs = 125; ppg = synthetic_ppg(fs)
    a = ppg_age.extract_window_features(ppg, fs)
    assert a["has_morphology"] and a["has_respiratory"] and a["has_prv"]
    va = ppg_age.features_to_vector(a); assert va.shape == (206,) and np.isfinite(va).mean() > 0.9
    assert 55 < 60000.0 / a["features"]["prv_MeanNN"] < 85                      # heart rate of the synthetic signal is 70
    b = ppg_age.extract_window_features(-ppg, fs, invert=True)                   # an upside-down recording gives the same features
    assert np.allclose(va, ppg_age.features_to_vector(b), equal_nan=True)


def test_quality_and_age_input():
    fs = 125; ppg = synthetic_ppg(fs)
    assert ppg_age.keep_window(ppg) and not ppg_age.keep_window(np.zeros_like(ppg))
    spiky = ppg.copy(); spiky[1000] += 100.0; assert not ppg_age.keep_window(spiky)
    x, keep = ppg_age.prepare_age_model_input(np.stack([ppg, np.zeros_like(ppg)]), fs)
    assert x.shape == (1, 64 * 300) and keep.tolist() == [True, False] and abs(float(x.mean())) < 1e-4 and abs(float(x.std()) - 1) < 1e-3


def test_event_free_windows():
    bad = ppg_age.event_second_mask([(100.0, 20.5), (900.0, 10.0)], 1300)
    assert ppg_age.event_free_windows(bad) == [(121, 421), (421, 721), (910, 1210)]


def test_bp_segments():
    fs = 125; n = 10 * fs; ppg = synthetic_ppg(fs, seconds=30).reshape(3, n)
    abp = 80 + 40 * (ppg - ppg.min()) / (ppg.max() - ppg.min())
    flat = abp.copy(); flat[2, :] = 90.0                                         # a flat ABP segment is removed
    out = ppg_age.clean_bp_segments(ppg, flat, np.zeros(3))
    assert out["keep"].tolist() == [True, True, False] and out["reason"][2] == "flat_or_clipped"
    assert out["ppg"].shape == (4, 5 * fs) and out["source_row"].tolist() == [0, 0, 1, 1] and float(out["ppg"].min()) == 0.0 and float(out["ppg"].max()) == 1.0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
