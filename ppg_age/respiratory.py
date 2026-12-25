"""PPG respiratory features (28 per window).

Three respiratory signals are derived beat by beat from the cardiac cycles:
RIAV (respiratory-induced amplitude variation, onset-to-peak amplitude), RIIV
(respiratory-induced intensity variation, pulse onset value), and RIFV
(respiratory-induced frequency variation, peak-to-peak interval). Each signal is
interpolated to 4 Hz, breaths are detected on it, and the features describe the
breath waveform and the respiratory rate.

Entry point: :func:`segment_surrogate_features`.
"""

import numpy as np
from scipy import signal as _sg
from scipy.interpolate import PchipInterpolator

from . import morphology
from .preprocessing import clean_ppg

# numpy 2.x renamed trapz -> trapezoid
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


SURR_FS = 4.0


SEG_SECONDS = 300


def beat_surrogates(scaled, fs):
    """Per-beat RIAV / RIIV / RIFV samples from a cleaned (min-max) PPG segment.

    Cycles are cut with :func:`morphology.cut_into_cycle_modify` (same detector as
    the morphology features): derivative-based onsets + ``nk.ppg_findpeaks``
    systolic peaks. For each valid cycle we keep the highest systolic peak inside
    it and pair it with the cycle's onset.

    Returns a dict with the min-max ``norm`` signal, ``fs``, matched
    ``onset_i`` / ``peak_i`` sample indices, and the per-beat surrogate samples
    ``(t_riav, riav)``, ``(t_riiv, riiv)``, ``(t_rifv, rifv)`` (times in seconds).
    """
    fs = float(fs)
    fs_int = int(round(fs))
    _cycles, onsets, sys_peaks, norm = morphology.cut_into_cycle_modify(
        scaled, sampling=fs_int, return_indices=True)
    bounds = morphology._rebuild_bounds_from_onsets(onsets)
    sys_peaks = np.asarray(sys_peaks, dtype=int)

    onset_i, peak_i = [], []
    for (s, e) in bounds:
        inb = sys_peaks[(sys_peaks > s) & (sys_peaks < e)]
        if len(inb) == 0:
            continue
        pk = int(inb[int(np.argmax(norm[inb]))])          # highest peak in cycle
        onset_i.append(int(s))
        peak_i.append(pk)
    onset_i = np.asarray(onset_i, dtype=int)
    peak_i = np.asarray(peak_i, dtype=int)

    out = {"norm": np.asarray(norm, float), "fs": fs,
           "onset_i": onset_i, "peak_i": peak_i}
    empty = np.array([], dtype=float)
    if len(peak_i) == 0:
        out.update({"t_riav": empty, "riav": empty, "t_riiv": empty,
                    "riiv": empty, "t_rifv": empty, "rifv": empty})
        return out

    # RIAV: amplitude (peak - onset), at the systolic-peak time.
    out["t_riav"] = peak_i / fs
    out["riav"] = norm[peak_i] - norm[onset_i]
    # RIIV: baseline = onset value, at the onset time.
    out["t_riiv"] = onset_i / fs
    out["riiv"] = norm[onset_i].astype(float)
    # RIFV: PPI = peak_{i+1}-peak_i (s), at the midpoint between the two peaks.
    if len(peak_i) >= 2:
        ppi = np.diff(peak_i) / fs
        mids = (peak_i[:-1] + peak_i[1:]) / (2.0 * fs)
        out["t_rifv"] = mids
        out["rifv"] = ppi
    else:
        out["t_rifv"] = empty
        out["rifv"] = empty
    return out


def interp_to_grid(t, v, grid, method):
    """Interpolate irregular per-beat samples ``(t, v)`` onto *grid* (seconds).

    *method* is ``"linear"`` (``np.interp``, edges held) or ``"pchip"``
    (``PchipInterpolator``, no extrapolation, edges then held constant to match
    linear). Returns all-NaN if fewer than 2 usable samples.
    """
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    m = np.isfinite(t) & np.isfinite(v)
    t, v = t[m], v[m]
    grid = np.asarray(grid, float)
    if len(t) < 2:
        return np.full(len(grid), np.nan)
    order = np.argsort(t)
    t, v = t[order], v[order]
    keep = np.concatenate(([True], np.diff(t) > 0))       # drop duplicate times
    t, v = t[keep], v[keep]
    if len(t) < 2:
        return np.full(len(grid), np.nan)
    if method == "linear":
        return np.interp(grid, t, v)                      # holds edges
    if method == "pchip":
        f = PchipInterpolator(t, v, extrapolate=False)
        out = f(grid)
        out[grid <= t[0]] = v[0]                          # hold edges like linear
        out[grid >= t[-1]] = v[-1]
        return out
    raise ValueError(f"unknown interp method {method!r}")


def surrogate_grid(seg_seconds=SEG_SECONDS, surr_fs=SURR_FS):
    """The uniform surrogate time grid (seconds)."""
    return np.arange(0.0, seg_seconds, 1.0 / surr_fs)


def segment_resp_surrogates_v3(raw_ppg, fs, interp="linear", surr_fs=SURR_FS,
                               seg_seconds=SEG_SECONDS, apply_filter=True,
                               band=(0.08, 0.70), order=2, amp_signal="minmax"):
    """RIAV / RIIV(peak) / RIFV as 4 Hz signals from one PPG segment (NOT z-scored).

    Preprocessing + cycle cut = the vascular feature pipeline (``clean_ppg`` ->
    ``cut_into_cycle_modify``). If *apply_filter*, each 4 Hz signal is band-passed
    with an *order*-order Butterworth ``band`` (Hz), zero-phase (``filtfilt``);
    otherwise it is left as the raw interpolated signal. Returns ``scaled`` /
    ``fs`` / ``grid`` / ``beats`` and ``riav`` / ``riiv`` / ``rifv``.
    """
    filtered, scaled = clean_ppg(raw_ppg, fs)
    b = beat_surrogates(scaled, fs)
    grid = surrogate_grid(seg_seconds, surr_fs)
    oi, pk, norm = b["onset_i"], b["peak_i"], b["norm"]
    # amplitude source: "minmax" = per-segment min-max [0,1] (norm); "filtered" =
    # the band-passed (NOT min-max) cleaned PPG, keeping absolute amplitude.
    amp_sig = filtered if amp_signal == "filtered" else norm
    fsf = float(fs)
    if len(pk):
        t_av, v_av = pk / fsf, (amp_sig[pk] - amp_sig[oi]).astype(float)
        t_iv, v_iv = pk / fsf, amp_sig[pk].astype(float)
    else:
        t_av = v_av = t_iv = v_iv = np.array([], float)
    if len(pk) >= 2:
        t_fv = (pk[:-1] + pk[1:]) / (2.0 * fsf)
        v_fv = np.diff(pk) / fsf
    else:
        t_fv = v_fv = np.array([], float)

    ba = _sg.butter(order, list(band), btype="band", fs=surr_fs) if apply_filter else None

    def proc(t, v):
        s = interp_to_grid(t, v, grid, interp)          # 4 Hz, no normalization
        if apply_filter and np.isfinite(s).all() and len(s) > 3 * (2 * order + 1):
            s = _sg.filtfilt(ba[0], ba[1], s)           # zero-phase Butterworth
        return s

    return {"scaled": scaled, "fs": fsf, "grid": grid, "beats": b,
            "riav": proc(t_av, v_av), "riiv": proc(t_iv, v_iv),
            "rifv": proc(t_fv, v_fv)}


def _resolve_prominence(prominence, x):
    """Resolve *prominence* to an absolute value for :func:`scipy.signal.find_peaks`.

    ``None`` -> None (off). A number -> used as-is. A string ``"<frac>*IQR"`` /
    ``"<frac>*std"`` (``*`` and spaces optional, case-insensitive) -> *frac* times
    the signal's IQR / std (IQR is symmetric, so the same value applies to peaks
    and troughs). ``"IQR"`` alone means frac = 1.
    """
    if prominence is None:
        return None
    if isinstance(prominence, str):
        s = prominence.strip().lower().replace("*", "").replace(" ", "")
        if s.endswith("iqr"):
            frac = float(s[:-3]) if s[:-3] else 1.0
            p75, p25 = np.nanpercentile(x, [75, 25])
            return frac * float(p75 - p25)
        if s.endswith("std"):
            frac = float(s[:-3]) if s[:-3] else 1.0
            return frac * float(np.nanstd(x))
        return float(s)
    return float(prominence)


def resp_cycle_detail(sig, fs=SURR_FS, distance=6, prominence=None,
                      rr_range=(5.0, 40.0)):
    """find_peaks-based respiratory cycles for a surrogate signal.

    Peaks = ``find_peaks(sig)`` and troughs = ``find_peaks(-sig)`` (same
    *distance* in samples and *prominence*). *prominence* may be a number, or a
    string like ``"0.3*IQR"`` / ``"0.3*std"`` resolved per-signal (see
    :func:`_resolve_prominence`). A cycle spans **trough -> next trough**; it is
    valid only if it contains **>= 1 peak** (the highest is kept) and its
    instantaneous RR = ``60 / (trough-to-trough seconds)`` lies within *rr_range*
    bpm -- cycles outside the range are discarded. Returns
    ``{peaks, troughs, cycles}`` where each cycle is
    ``{start, end, peak, rr, dur}`` (sample indices).
    """
    from scipy.signal import find_peaks
    x = np.asarray(sig, float)
    if not np.isfinite(x).all() or len(x) < 4:
        return {"peaks": np.array([], int), "troughs": np.array([], int),
                "cycles": []}
    prom = _resolve_prominence(prominence, x)
    peaks, _ = find_peaks(x, distance=distance, prominence=prom)
    troughs, _ = find_peaks(-x, distance=distance, prominence=prom)
    peaks = np.sort(peaks.astype(int))
    troughs = np.sort(troughs.astype(int))
    cycles = []
    for i in range(len(troughs) - 1):
        s, e = int(troughs[i]), int(troughs[i + 1])
        inpk = peaks[(peaks > s) & (peaks < e)]
        if len(inpk) == 0:
            continue                                   # no peak -> invalid
        pk = int(inpk[int(np.argmax(x[inpk]))])        # highest peak in cycle
        dur = (e - s) / float(fs)
        rr = 60.0 / dur if dur > 0 else np.nan
        if not (rr_range[0] <= rr <= rr_range[1]):
            continue                                   # RR out of range -> discard
        cycles.append({"start": s, "end": e, "peak": pk, "rr": float(rr),
                       "dur": float(dur)})
    return {"peaks": peaks, "troughs": troughs, "cycles": cycles}


def _agg(vals, stat):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    if stat == "median":
        return float(np.median(v))
    if stat == "mean":
        return float(np.mean(v))
    if stat == "iqr":
        p75, p25 = np.percentile(v, [75, 25])
        return float(p75 - p25)
    if stat == "sd":
        return float(np.std(v, ddof=1)) if v.size >= 2 else np.nan
    if stat == "cv":
        m = np.mean(v)
        return float(np.std(v, ddof=1) / m) if (v.size >= 2 and m != 0) else np.nan
    if stat == "rmssd":
        return float(np.sqrt(np.mean(np.diff(v) ** 2))) if v.size >= 2 else np.nan
    raise ValueError(stat)


def surrogate_cycle_metrics(sig, fs=SURR_FS, distance=6, prominence=None,
                            rr_range=(5.0, 40.0)):
    """Per-cycle morphology metrics for a surrogate signal (findpeaks cycles).

    Returns ``(metrics, detail)`` where *metrics* is a list of dicts
    ``{start, peak, end, amplitude, rising_time, falling_time, rising_slope,
    falling_slope, rising_area, falling_area, rr}`` and *detail* is
    :func:`resp_cycle_detail` output.
    """
    det = resp_cycle_detail(sig, fs, distance, prominence, rr_range)
    x = np.asarray(sig, float)
    dx = 1.0 / float(fs)
    out = []
    for cyc in det["cycles"]:
        s, pk, e = cyc["start"], cyc["peak"], cyc["end"]
        amp = float(x[pk] - x[s])                          # peak - start trough
        rt, ft = (pk - s) / fs, (e - pk) / fs
        out.append({
            "start": s, "peak": pk, "end": e, "amplitude": amp,
            "dur": float((e - s) / fs),
            "rising_time": float(rt), "falling_time": float(ft),
            "rising_slope": float(amp / rt) if rt > 0 else np.nan,
            "falling_slope": float((x[pk] - x[e]) / ft) if ft > 0 else np.nan,
            "rising_area": float(_trapz(x[s:pk + 1], dx=dx)),
            "falling_area": float(_trapz(x[pk:e + 1], dx=dx)),
            "rr": cyc["rr"],
        })
    return out, det


def surrogate_features_amp(metrics, prefix):
    """The 11 RIAV/RIIV segment features from per-cycle *metrics*."""
    g = lambda k: [m[k] for m in metrics]
    return {
        f"{prefix}_amplitude_median_segment": _agg(g("amplitude"), "median"),
        f"{prefix}_amplitude_iqr_segment": _agg(g("amplitude"), "iqr"),
        f"{prefix}_rising_area_median_segment": _agg(g("rising_area"), "median"),
        f"{prefix}_falling_area_median_segment": _agg(g("falling_area"), "median"),
        f"{prefix}_rising_slope_median_segment": _agg(g("rising_slope"), "median"),
        f"{prefix}_falling_slope_median_segment": _agg(g("falling_slope"), "median"),
        f"{prefix}_rising_time_median_segment": _agg(g("rising_time"), "median"),
        f"{prefix}_falling_time_median_segment": _agg(g("falling_time"), "median"),
        f"{prefix}_median_rr_segment": _agg(g("rr"), "median"),
        f"{prefix}_iqr_rr_segment": _agg(g("rr"), "iqr"),
        f"{prefix}_rmssd_rr_segment": _agg(g("rr"), "rmssd"),
    }


def surrogate_features_rifv(metrics, prefix="rifv"):
    """The 6 RIFV segment RR features from per-cycle *metrics*."""
    rr = [m["rr"] for m in metrics]
    return {
        f"{prefix}_median_rr_segment": _agg(rr, "median"),
        f"{prefix}_mean_rr_segment": _agg(rr, "mean"),
        f"{prefix}_sd_rr_segment": _agg(rr, "sd"),
        f"{prefix}_iqr_rr_segment": _agg(rr, "iqr"),
        f"{prefix}_rmssd_rr_segment": _agg(rr, "rmssd"),
        f"{prefix}_cv_rr_segment": _agg(rr, "cv"),
    }


def segment_surrogate_features(raw_ppg, fs, interp="linear", surr_fs=SURR_FS,
                               seg_seconds=SEG_SECONDS, band=(0.08, 0.70), order=2,
                               distance=6, prominence="0.3*IQR", rr_range=(5.0, 40.0),
                               amp_signal="minmax"):
    """All RIAV/RIIV/RIFV cycle features for one PPG segment (filtered surrogates).

    *amp_signal* = ``"minmax"`` (per-segment [0,1]) or ``"filtered"`` (band-passed,
    non-normalized amplitude). Returns ``{res, metrics, features, coverage,
    n_cycles}``.
    """
    res = segment_resp_surrogates_v3(raw_ppg, fs, interp, surr_fs, seg_seconds,
                                     apply_filter=True, band=band, order=order,
                                     amp_signal=amp_signal)
    metrics, feats, coverage, n_cycles = {}, {}, {}, {}
    for key in ("riav", "riiv", "rifv"):
        m, det = surrogate_cycle_metrics(res[key], surr_fs, distance, prominence, rr_range)
        metrics[key] = (m, det)
        coverage[key] = (sum(mm["dur"] for mm in m) / float(seg_seconds)) if m else 0.0
        n_cycles[key] = len(m)
        feats.update(surrogate_features_amp(m, key) if key != "rifv"
                     else surrogate_features_rifv(m, "rifv"))
    return {"res": res, "metrics": metrics, "features": feats,
            "coverage": coverage, "n_cycles": n_cycles}


def _amp_feat_names(prefix):
    return [f"{prefix}_amplitude_median_segment", f"{prefix}_amplitude_iqr_segment",
            f"{prefix}_rising_area_median_segment", f"{prefix}_falling_area_median_segment",
            f"{prefix}_rising_slope_median_segment", f"{prefix}_falling_slope_median_segment",
            f"{prefix}_rising_time_median_segment", f"{prefix}_falling_time_median_segment",
            f"{prefix}_median_rr_segment", f"{prefix}_iqr_rr_segment", f"{prefix}_rmssd_rr_segment"]


RIFV_FEAT_NAMES = ["rifv_median_rr_segment", "rifv_mean_rr_segment", "rifv_sd_rr_segment",
                   "rifv_iqr_rr_segment", "rifv_rmssd_rr_segment", "rifv_cv_rr_segment"]


SURR_FEATURE_NAMES = _amp_feat_names("riav") + _amp_feat_names("riiv") + RIFV_FEAT_NAMES
