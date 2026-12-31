"""All 206 features of one 300-second PPG window.

Groups: PPG morphology (133), PPG respiratory (28), pulse rate variability (45).
A group is returned as NaN when the window does not support it (see
:func:`extract_window_features`).
"""

import numpy as np

from . import config as C
from . import morphology, respiratory, prv
from .preprocessing import clean_ppg

MORPHOLOGY_FEATURES = list(morphology.morphology_feature_names())      # 133
RESPIRATORY_FEATURES = list(respiratory.RESP_FEATURE_NAMES)          # 28
PRV_FEATURES = list(prv.PRV_FEATURE_NAMES)                           # 45
FEATURE_GROUPS = {"PPG morphology": MORPHOLOGY_FEATURES,
                  "PPG respiratory": RESPIRATORY_FEATURES,
                  "PRV": PRV_FEATURES}
FEATURE_NAMES = MORPHOLOGY_FEATURES + RESPIRATORY_FEATURES + PRV_FEATURES   # 206


def feature_names(group=None):
    """Names of the 206 features, or of one group ("PPG morphology", "PPG respiratory", "PRV")."""
    return list(FEATURE_NAMES) if group is None else list(FEATURE_GROUPS[group])


def extract_window_features(ppg, fs, invert=False, min_coverage=C.RESP_MIN_COVERAGE):
    """Extract the 206 features from one raw PPG window.

    Parameters
    ----------
    ppg : 1-D array, one raw window (300 seconds in the paper).
    fs : sampling rate in Hz.
    invert : True when the recording is upside down (systolic peaks pointing down).
    min_coverage : the respiratory group is kept only when the detected breaths
        cover at least this share of the window in all three respiratory signals.

    Returns
    -------
    dict with
        ``features``      : {name: value} for the 206 features (NaN where a group is missing)
        ``has_morphology``: at least one valid cardiac cycle was found
        ``has_respiratory``: coverage of RIAV, RIIV and RIFV is at least *min_coverage*
        ``has_prv``       : at least 10 peak-to-peak intervals
        ``n_cycles``      : number of valid cardiac cycles
        ``resp_coverage`` : (RIAV, RIIV, RIFV) coverage
        ``n_beats``       : number of beats used for PRV
    """
    raw = np.asarray(ppg, dtype=float)
    if invert:
        raw = -raw

    # ---- morphology ----
    try:
        _filtered, scaled = clean_ppg(raw, fs)
        vrow, _waves, n_cycles = morphology.segment_morphology_features(scaled, fs)
        vrow = np.asarray(vrow, np.float32)
    except Exception:
        vrow, n_cycles = np.full(len(MORPHOLOGY_FEATURES), np.nan, np.float32), 0
    has_morph = int(n_cycles) >= C.MORPH_MIN_CYCLES

    # ---- respiratory ----
    try:
        sf = respiratory.segment_respiratory_features(raw, fs)
        cov = sf["coverage"]
        cov3 = (cov["riav"], cov["riiv"], cov["rifv"])
        has_resp = min(cov3) >= float(min_coverage)
        rrow = (np.asarray([sf["features"][k] for k in RESPIRATORY_FEATURES], np.float32)
                if has_resp else np.full(len(RESPIRATORY_FEATURES), np.nan, np.float32))
    except Exception:
        cov3, has_resp = (np.nan, np.nan, np.nan), False
        rrow = np.full(len(RESPIRATORY_FEATURES), np.nan, np.float32)

    # ---- pulse rate variability ----
    try:
        prow, n_beats, _frac, has_prv = prv.segment_prv_features(raw, fs)
    except Exception:
        prow, n_beats, has_prv = np.full(len(PRV_FEATURES), np.nan, np.float32), 0, False

    values = np.concatenate([vrow, rrow, prow]).astype(float)
    return {"features": dict(zip(FEATURE_NAMES, values)),
            "has_morphology": bool(has_morph), "has_respiratory": bool(has_resp), "has_prv": bool(has_prv),
            "n_cycles": int(n_cycles), "resp_coverage": tuple(float(c) for c in cov3), "n_beats": int(n_beats)}


def features_to_vector(result):
    """The 206 values of :func:`extract_window_features` as an array, in the order of ``FEATURE_NAMES``."""
    return np.array([result["features"][n] for n in FEATURE_NAMES], dtype=float)
