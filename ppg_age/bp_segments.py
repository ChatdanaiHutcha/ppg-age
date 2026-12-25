"""Cleaning of 10-second PPG / arterial blood pressure (ABP) segments and their
division into 5-second pieces, as used for the blood pressure experiment.

The input is the segment layout of PulseDB: PPG and ABP sampled at 125 Hz, 1250
samples per segment, with the PPG-ABP lag stored per segment.

Steps, in this order (a segment is dropped at the first rule it fails):

1. non-finite values in PPG, ABP or lag
2. fewer than two systolic peaks (Elgendi) in the filtered PPG
3. flat or clipped PPG or ABP (stored signals)
4. negative skewness of the filtered PPG in either 5-second half
5. stored lag longer than one second
6. correlation between the filtered PPG and the lag-aligned filtered ABP below 0.9

Each kept segment gives two 5-second pieces. The PPG of a piece is the filtered
signal, min-max scaled over the piece. Both pieces carry the systolic and
diastolic pressure of their segment.
"""

import numpy as np
import scipy.signal as sg
from scipy.stats import skew

from . import config as C

REASONS = ["nonfinite", "few_peaks", "flat_or_clipped", "skew_lt0", "lag_gt_1s", "corr_lt_min"]


def _runs(x):
    """Per row of x (n, L): the longest run of identical consecutive values, and
    the longest run of values equal to the row minimum or maximum."""
    n, L = x.shape; run = np.ones(n, np.int32); longest = np.ones(n, np.int32); ext = np.zeros(n, np.int32)
    lo, hi = x.min(1), x.max(1); at = (x == lo[:, None]) | (x == hi[:, None]); ext = np.maximum(ext, at[:, 0].astype(np.int32))
    for j in range(1, L):
        run = np.where(x[:, j] == x[:, j - 1], run + 1, 1); longest = np.maximum(longest, run); ext = np.maximum(ext, np.where(at[:, j], run, 0))
    return longest, ext


def _n_peaks(pf, fs):
    import neurokit2 as nk
    try:
        pk = nk.ppg_findpeaks(pf, sampling_rate=fs, method="elgendi").get("PPG_Peaks")
        return 0 if pk is None else int(len(pk))
    except Exception:
        return 0


def _lag_corr(pf, af, lag, fs):
    """Pearson r between the filtered PPG and the filtered ABP shifted by the stored
    lag (PPG[t] <-> ABP[t - lag]), on the part left after cutting the second that holds the padding."""
    L = len(pf); s = np.zeros(L); lag = int(lag)
    if lag > 0: s[lag:] = af[:L - lag]; sl = slice(fs, L)            # ABP delayed: padding at the front -> cut the first second
    elif lag < 0: s[:L + lag] = af[-lag:]; sl = slice(0, L - fs)     # ABP advanced: padding at the end -> cut the last second
    else: s[:] = af; sl = slice(0, L - fs)
    a, b = pf[sl], s[sl]
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def clean_bp_segments(ppg, abp, lag, fs=C.BP_FS, band=C.PPG_BAND_HZ, order=C.PPG_FILTER_ORDER,
                      rs_db=C.PPG_CHEBY2_RS_DB, min_peaks=C.BP_MIN_PEAKS, extreme_run=C.BP_EXTREME_RUN,
                      flat_seconds=C.BP_FLAT_SECONDS, skew_min=C.BP_SKEW_MIN, corr_min=C.BP_CORR_MIN,
                      max_lag_seconds=C.BP_MAX_LAG_SECONDS, piece_seconds=C.BP_PIECE_SECONDS):
    """Clean 10-second segments and cut the kept ones into 5-second pieces.

    Parameters
    ----------
    ppg, abp : arrays (n_segments, n_samples), the stored PPG and ABP segments.
    lag : array (n_segments,), the stored PPG-ABP lag in samples.
    fs : sampling rate in Hz (125 for PulseDB).

    Returns
    -------
    dict with
        ``ppg``        : (n_pieces, piece_len) filtered PPG, min-max scaled per piece (float32)
        ``abp``        : (n_pieces, piece_len) stored ABP of the same samples (float32)
        ``source_row`` : (n_pieces,) index of the segment each piece comes from
        ``half``       : (n_pieces,) 0 for the first piece of a segment, 1 for the second
        ``keep``       : (n_segments,) True for kept segments
        ``reason``     : (n_segments,) "" for kept segments, otherwise the rule that removed it
    Labels (systolic and diastolic pressure) are per segment: use ``labels[out["source_row"]]``.
    """
    P = np.asarray(ppg, dtype=np.float64); A = np.asarray(abp, dtype=np.float64); lag = np.asarray(lag, dtype=float).reshape(-1)
    n, seg_len = P.shape; fs = int(fs); piece_len = int(piece_seconds * fs)
    assert A.shape == P.shape and len(lag) == n and seg_len % piece_len == 0
    sos = sg.cheby2(order, rs_db, band, btype="band", fs=fs, output="sos")
    reason = np.full(n, "", dtype=object); ok = np.ones(n, bool)

    def _drop(mask, name):
        m = ok & mask; reason[m] = name; ok[m] = False

    _drop(~(np.isfinite(P).all(1) & np.isfinite(A).all(1) & np.isfinite(lag)), "nonfinite")
    PF = np.zeros_like(P); AF = np.zeros_like(A); fin = np.isfinite(P).all(1) & np.isfinite(A).all(1)
    if fin.any(): PF[fin] = sg.sosfiltfilt(sos, P[fin], axis=1); AF[fin] = sg.sosfiltfilt(sos, A[fin], axis=1)        # ABP is filtered for the correlation check only
    npk = np.zeros(n, np.int32)
    for i in np.where(ok)[0]: npk[i] = _n_peaks(PF[i], fs)
    _drop(npk < min_peaks, "few_peaks")
    flat = np.zeros(n, bool)
    for X in (P, A):                                                                                                  # stored signals
        longest, ext = _runs(np.nan_to_num(X)); flat |= (ext > extreme_run) | (longest > flat_seconds * fs)
    _drop(flat, "flat_or_clipped")
    sk = np.stack([skew(PF[:, k * piece_len:(k + 1) * piece_len], axis=1) for k in range(seg_len // piece_len)], 1)
    _drop(~(sk >= skew_min).all(1), "skew_lt0")
    _drop(np.abs(lag) > max_lag_seconds * fs, "lag_gt_1s")
    r = np.full(n, np.nan)
    for i in np.where(ok)[0]: r[i] = _lag_corr(PF[i], AF[i], lag[i], fs)
    _drop(~(r >= corr_min), "corr_lt_min")

    keep = np.where(ok)[0]; k = len(keep); n_piece = seg_len // piece_len
    p = PF[keep].reshape(k, n_piece, piece_len); lo, hi = p.min(2, keepdims=True), p.max(2, keepdims=True); p = (p - lo) / np.where(hi > lo, hi - lo, 1.0)
    a = A[keep].reshape(k, n_piece, piece_len)
    return {"ppg": p.reshape(-1, piece_len).astype(np.float32), "abp": a.reshape(-1, piece_len).astype(np.float32),
            "source_row": np.repeat(keep, n_piece).astype(np.int32), "half": np.tile(np.arange(n_piece, dtype=np.int8), k),
            "keep": ok, "reason": reason}
