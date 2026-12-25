"""Pulse rate variability (PRV) features (45 per window).

The peak-to-peak intervals of a window are used to compute 45 variability
indices in the time, frequency, and nonlinear domains.

Entry point: :func:`segment_prv_features`. :func:`features_from_nn` computes the
same 45 indices from any interval series in milliseconds.
"""

import numpy as np

from .preprocessing import clean_ppg


_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


_TIME = ["MeanNN", "MedianNN", "SDNN", "RMSSD", "SDSD", "pNN50", "pNN20", "CVNN", "CVSD", "HTI"]


_FREQ = ["VLF", "LF", "HF", "TP", "LFHF", "LFnu", "HFnu"]


_NONLIN = ["SD1", "SD2", "SD1SD2", "SampEn", "DFA_a1"]


_EXT_POINCARE = ["CSI", "CVI", "GI", "SI", "AI", "PIP", "IALS", "PSS", "PAS"]


_EXT_MFDFA = ["MFDFA_a1_Width", "MFDFA_a1_Peak", "MFDFA_a1_Delta", "MFDFA_a1_Asymmetry"]


_EXT_ROBUST = ["MadNN", "IQRNN", "Prc20NN", "Prc80NN", "MinNN", "MaxNN", "MCVNN"]


_EXT_FRACTAL = ["HFD", "KFD", "LZC"]


FEAT_NAMES = (_TIME + _FREQ + _NONLIN + _EXT_POINCARE + _EXT_MFDFA + _EXT_ROBUST + _EXT_FRACTAL)


PRV_FEATURE_NAMES = [f"prv_{n}" for n in FEAT_NAMES]


MIN_CORE = 10


MIN_FREQ = 20


MIN_EXT = 20


HR_LO_MS, HR_HI_MS = 333.0, 1500.0


def _dfa_a1(x):
    x = np.asarray(x, float); N = len(x)
    y = np.cumsum(x - x.mean())
    scales = [s for s in range(4, 17) if s <= N // 4]
    if len(scales) < 4:
        return np.nan
    F = []
    for s in scales:
        nseg = N // s
        rms = []
        for k in range(nseg):
            seg = y[k * s:(k + 1) * s]; t = np.arange(s)
            fit = np.polyval(np.polyfit(t, seg, 1), t)
            rms.append(np.sqrt(np.mean((seg - fit) ** 2)))
        F.append(np.sqrt(np.mean(np.square(rms))))
    F = np.asarray(F)
    if np.any(F <= 0):
        return np.nan
    return float(np.polyfit(np.log(scales), np.log(F), 1)[0])


def _hra_frag(nn):
    """Heart-rate-asymmetry (GI/SI/AI) + fragmentation (PIP/IALS/PSS/PAS) by hand."""
    out = {k: np.nan for k in ("GI", "SI", "AI", "PIP", "IALS", "PSS", "PAS")}
    x, y = nn[:-1], nn[1:]
    if len(x) < 3:
        return out
    # --- HRA on the Poincaré cloud, relative to line of identity y = x ---
    diff = y - x
    dist = diff / np.sqrt(2.0)                          # signed distance to LI
    up = diff > 0                                       # decelerations (above LI)
    denom = np.sum(dist ** 2)
    if denom > 0:
        out["GI"] = float(100.0 * np.sum(dist[up] ** 2) / denom)
    # slope index: phase angle of each point vs the 45deg line
    ang = np.degrees(np.arctan2(y, x)) - 45.0
    da = np.sum(ang ** 2)
    if da > 0:
        out["SI"] = float(100.0 * np.sum(ang[up] ** 2) / da)
    # area index: triangle area contributed by each point-pair vs LI (~ dist * radius)
    r = np.sqrt(x ** 2 + y ** 2)
    area = 0.5 * np.abs(dist) * r
    ta = np.sum(area)
    if ta > 0:
        out["AI"] = float(100.0 * np.sum(area[up]) / ta)
    # --- fragmentation (spec §3.4) ---
    d = np.diff(nn)
    s = np.sign(d); s[s == 0] = 1
    inflect = np.sum(s[1:] != s[:-1])                  # sign changes of diff(nn)
    out["PIP"] = float(100.0 * inflect / len(nn))
    # acceleration/deceleration run lengths (segments between inflection points)
    idx = np.where(s[1:] != s[:-1])[0] + 1
    seg_bounds = np.concatenate([[0], idx, [len(s)]])
    seglens = np.diff(seg_bounds)
    seglens = seglens[seglens > 0]
    if len(seglens):
        out["IALS"] = float(1.0 / seglens.mean())
        out["PSS"] = float(100.0 * seglens[seglens < 3].sum() / seglens.sum())
    # PAS: % of intervals inside alternation segments (>=4 intervals alternating each beat)
    alt = 0
    run = 1
    for i in range(1, len(s)):
        if s[i] != s[i - 1]:
            run += 1
        else:
            if run >= 4:
                alt += run
            run = 1
    if run >= 4:
        alt += run
    out["PAS"] = float(100.0 * alt / len(d)) if len(d) else np.nan
    return out


def features_from_nn(nn_ms):
    """All 45 PRV/HRV features from an interval series in ms. Returns (feat_dict, qc)."""
    import warnings
    nn = np.asarray(nn_ms, float)
    nn = nn[np.isfinite(nn) & (nn > 0)]
    feat = {k: np.nan for k in FEAT_NAMES}
    qc = {"n_beats": int(len(nn) + 1) if len(nn) else 0,
          "frac_corrected": float(np.mean((nn < HR_LO_MS) | (nn > HR_HI_MS))) if len(nn) else np.nan,
          "valid": False}
    if len(nn) < MIN_CORE:
        return feat, qc
    qc["valid"] = True
    d = np.diff(nn)
    # ---- time domain (10) ----
    feat["MeanNN"] = float(nn.mean()); feat["MedianNN"] = float(np.median(nn))
    feat["SDNN"] = float(nn.std(ddof=1)); feat["RMSSD"] = float(np.sqrt(np.mean(d ** 2)))
    feat["SDSD"] = float(d.std(ddof=1)) if len(d) > 1 else np.nan
    feat["pNN50"] = float(np.mean(np.abs(d) > 50) * 100); feat["pNN20"] = float(np.mean(np.abs(d) > 20) * 100)
    feat["CVNN"] = float(feat["SDNN"] / feat["MeanNN"] * 100) if feat["MeanNN"] else np.nan
    feat["CVSD"] = float(feat["RMSSD"] / feat["MeanNN"]) if feat["MeanNN"] else np.nan
    try:
        bins = np.arange(nn.min(), nn.max() + 7.8125, 7.8125)
        hcnt = np.histogram(nn, bins)[0]
        feat["HTI"] = float(len(nn) / hcnt.max()) if hcnt.max() > 0 else np.nan
    except Exception:
        pass
    # ---- frequency domain (7) ----
    span_s = float(np.sum(nn) / 1000.0)
    if len(nn) >= MIN_FREQ and span_s >= 30.0:
        try:
            import scipy.signal as sg
            from scipy.interpolate import interp1d
            t = np.cumsum(nn) / 1000.0; t -= t[0]
            ti = np.arange(0.0, t[-1], 1 / 4.0)
            nn_i = interp1d(t, nn, kind="cubic", bounds_error=False,
                            fill_value=(nn[0], nn[-1]))(ti)
            nn_i = sg.detrend(nn_i, type="linear")
            nperseg = int(min(len(nn_i), 4.0 * 60))
            fr, psd = sg.welch(nn_i, fs=4.0, nperseg=nperseg,
                               noverlap=nperseg // 2, detrend="constant")
            band = lambda lo, hi: float(_trapz(psd[(fr >= lo) & (fr < hi)], fr[(fr >= lo) & (fr < hi)]))
            vlf, lf, hf = band(0.0033, 0.04), band(0.04, 0.15), band(0.15, 0.40)
            feat["VLF"], feat["LF"], feat["HF"] = vlf, lf, hf
            feat["TP"] = vlf + lf + hf
            feat["LFHF"] = lf / hf if hf > 0 else np.nan
            feat["LFnu"] = 100 * lf / (lf + hf) if (lf + hf) > 0 else np.nan
            feat["HFnu"] = 100 * hf / (lf + hf) if (lf + hf) > 0 else np.nan
        except Exception:
            pass
    # ---- nonlinear (5) ----
    if np.isfinite(feat["SDSD"]):
        feat["SD1"] = float(np.sqrt(0.5) * feat["SDSD"])
        feat["SD2"] = float(np.sqrt(max(2 * feat["SDNN"] ** 2 - 0.5 * feat["SDSD"] ** 2, 0.0)))
        feat["SD1SD2"] = float(feat["SD1"] / feat["SD2"]) if feat["SD2"] > 0 else np.nan
    try:
        import neurokit2 as nk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            se = nk.entropy_sample(nn, dimension=2, tolerance=0.2 * feat["SDNN"])
            se = se[0] if isinstance(se, tuple) else se
        feat["SampEn"] = float(se) if np.isfinite(se) else np.nan
    except Exception:
        pass
    try:
        feat["DFA_a1"] = _dfa_a1(nn)
    except Exception:
        pass
    # ---- extended: HRA + fragmentation (9) ----
    if len(nn) >= MIN_EXT:
        try:
            if np.isfinite(feat.get("SD1")) and np.isfinite(feat.get("SD2")):
                feat["CSI"] = float((4 * feat["SD2"]) / (4 * feat["SD1"])) if feat["SD1"] > 0 else np.nan
                feat["CVI"] = float(np.log10((4 * feat["SD2"]) * (4 * feat["SD1"]))) \
                    if (feat["SD1"] > 0 and feat["SD2"] > 0) else np.nan
            feat.update({k: v for k, v in _hra_frag(nn).items()})
        except Exception:
            pass
    # ---- MFDFA (4) ----
    if len(nn) >= MIN_EXT:
        try:
            import neurokit2 as nk
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info = nk.fractal_dfa(nn, multifractal=True,
                                         q=np.arange(-5, 6), scale=np.arange(4, 17))
            def _pick(keys):
                for k in info:
                    kl = str(k).lower()
                    if any(t in kl for t in keys):
                        try: return float(np.ravel(info[k])[0])
                        except Exception: return np.nan
                return np.nan
            feat["MFDFA_a1_Width"] = _pick(["width"])
            feat["MFDFA_a1_Peak"] = _pick(["peak"])
            feat["MFDFA_a1_Delta"] = _pick(["delta"])
            feat["MFDFA_a1_Asymmetry"] = _pick(["asymmetr"])
        except Exception:
            pass
    # ---- robust NN (7) ----
    try:
        med = np.median(nn)
        feat["MadNN"] = float(np.median(np.abs(nn - med)))
        feat["IQRNN"] = float(np.percentile(nn, 75) - np.percentile(nn, 25))
        feat["Prc20NN"] = float(np.percentile(nn, 20)); feat["Prc80NN"] = float(np.percentile(nn, 80))
        feat["MinNN"] = float(nn.min()); feat["MaxNN"] = float(nn.max())
        feat["MCVNN"] = float(feat["MadNN"] / med) if med else np.nan
    except Exception:
        pass
    # ---- fractal / complexity (3) ----
    try:
        import neurokit2 as nk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feat["HFD"] = float(nk.fractal_higuchi(nn, k_max=10)[0])
            feat["KFD"] = float(nk.fractal_katz(nn)[0])
            feat["LZC"] = float(nk.complexity_lempelziv(nn)[0])
    except Exception:
        pass
    # coerce non-finite to NaN
    for k in feat:
        if feat[k] is not None and not np.isfinite(feat[k]):
            feat[k] = np.nan
    return feat, qc


def ppi_from_ppg(ppg_segment, fs):
    """Peak-to-peak interval series (ms) from one PPG window (band-pass, min-max, Elgendi peaks)."""
    import neurokit2 as nk
    import warnings
    _, scaled = clean_ppg(ppg_segment, fs)              # Cheby-II 0.5-8 Hz + min-max
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = nk.ppg_findpeaks(scaled, sampling_rate=fs, method="elgendi")["PPG_Peaks"]
    if peaks is None or len(peaks) < 4:
        return np.array([])
    ppi = np.diff(np.asarray(peaks, float)) / fs * 1000.0
    return ppi[np.isfinite(ppi) & (ppi > 0)]


def segment_prv_features(ppg_segment, fs):
    """45 PRV features for one PPG segment. Returns (row[45], n_beats, frac_corrected, valid)."""
    ppi = ppi_from_ppg(ppg_segment, fs)
    feat, qc = features_from_nn(ppi)
    row = np.array([feat[n] for n in FEAT_NAMES], dtype=np.float32)
    return row, qc["n_beats"], qc["frac_corrected"], qc["valid"]
