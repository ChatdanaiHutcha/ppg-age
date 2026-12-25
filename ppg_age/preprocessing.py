"""Preprocessing of PPG: filtering, peak detection, quality check, resampling,
polarity check, event-free windows, and the input of the age model.

All functions work on NumPy arrays and take the sampling rate as an argument,
so they can be used with any dataset.
"""

import warnings

import numpy as np
from scipy import signal as _sg
from scipy.stats import skew as _skew

from . import config as C


# --------------------------------------------------------------------------- #
# filtering and scaling
# --------------------------------------------------------------------------- #
def clean_ppg(ppg_segment, fs, invert=False, band=C.PPG_BAND_HZ,
              order=C.PPG_FILTER_ORDER, rs_db=C.PPG_CHEBY2_RS_DB):
    """Band-pass (Chebyshev Type II, zero-phase) and min-max scale one PPG window.

    Parameters
    ----------
    ppg_segment : array, the raw PPG window.
    fs : sampling rate in Hz.
    invert : set True when the recording is upside down (systolic peaks pointing
        down). See :func:`needs_inversion`.

    Returns
    -------
    (filtered, scaled) : the band-passed signal, and the same signal scaled to
        [0, 1] over the window. The features and the peak detector use *scaled*.
    """
    x = np.asarray(ppg_segment, dtype=float)
    if invert:
        x = -x
    sos = _sg.cheby2(order, rs_db, band, btype="band", fs=fs, output="sos")
    filtered = _sg.sosfiltfilt(sos, x)     # zero-phase (forward-backward)
    rng = filtered.max() - filtered.min()
    scaled = (filtered - filtered.min()) / rng if rng > 0 else np.zeros_like(filtered)
    return filtered, scaled


def detect_peaks(scaled_ppg, fs):
    """Systolic peaks (sample indices) with the Elgendi method of NeuroKit2."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = nk.ppg_findpeaks(scaled_ppg, sampling_rate=fs, method="elgendi")["PPG_Peaks"]
    return np.asarray(peaks, dtype=int) if peaks is not None else np.array([], dtype=int)


# --------------------------------------------------------------------------- #
# low-quality windows
# --------------------------------------------------------------------------- #
def window_quality(ppg_windows):
    """Standard deviation and largest absolute z-score of each window.

    *ppg_windows* is one window (1-D) or several (2-D, one window per row).
    Returns ``(std, max_abs_z)``, one value per window.
    """
    p = np.atleast_2d(np.asarray(ppg_windows, dtype=float))
    sd = p.std(1)
    z = np.abs(p - p.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)[:, None]
    return sd, z.max(1)


def keep_window(ppg_windows, flat_std=C.FLAT_STD, spike_z=C.SPIKE_Z):
    """True for windows that are neither flat nor contain a spike.

    Flat: standard deviation below *flat_std*. Spike: any sample more than
    *spike_z* standard deviations from the window mean. The check is applied to
    the window as stored, before filtering.
    """
    sd, zmax = window_quality(ppg_windows)
    keep = (sd >= flat_std) & (zmax <= spike_z)
    return keep if np.ndim(ppg_windows) > 1 else bool(keep[0])


# --------------------------------------------------------------------------- #
# resampling
# --------------------------------------------------------------------------- #
def resample_signal(sig, fs_from, fs_to):
    """Polyphase (anti-aliased) resampling along the last axis -> ``(signal, fs_to)``."""
    fs_from, fs_to = int(round(fs_from)), int(round(fs_to))
    x = np.asarray(sig, dtype=float)
    if fs_from == fs_to:
        return x, fs_to
    g = np.gcd(fs_from, fs_to)
    return _sg.resample_poly(x, fs_to // g, fs_from // g, axis=-1), fs_to


def prepare_age_model_input(ppg_windows, fs, fs_out=C.AGE_MODEL_FS,
                            flat_std=C.FLAT_STD, spike_z=C.SPIKE_Z):
    """Input of the age model from raw 300-second windows.

    Steps: remove flat or spiky windows, resample to *fs_out* (64 Hz), z-score
    each window on its own.

    Returns ``(x, keep)``: *x* has one row per kept window (float32), *keep* is
    the boolean mask over the input windows.
    """
    p = np.atleast_2d(np.asarray(ppg_windows, dtype=float))
    keep = np.atleast_1d(keep_window(p, flat_std, spike_z))
    if not keep.any():
        n_out = int(round(p.shape[1] * fs_out / fs))
        return np.zeros((0, n_out), np.float32), keep
    x, _ = resample_signal(p[keep], fs, fs_out)
    x = x.astype(np.float32)
    s = x.std(1, keepdims=True)
    x = ((x - x.mean(1, keepdims=True)) / np.where(s > 0, s, 1.0)).astype(np.float32)
    return x, keep


# --------------------------------------------------------------------------- #
# polarity of a recording
# --------------------------------------------------------------------------- #
def _bandpass_skew(seg, fs):
    sos = _sg.cheby2(C.PPG_FILTER_ORDER, C.PPG_CHEBY2_RS_DB, C.PPG_BAND_HZ,
                     btype="band", fs=fs, output="sos")
    return float(_skew(_sg.sosfiltfilt(sos, np.asarray(seg, float))))


def needs_inversion(ppg, fs, windows, window_seconds=C.WINDOW_SECONDS, max_probe=25):
    """Decide whether a recording is upside down.

    A correctly oriented PPG (systolic peaks up) is right-skewed after band-pass
    filtering. Up to *max_probe* windows are checked and the sign of the median
    skewness decides. *windows* is a list of ``(start_second, end_second)``.
    Returns True when the signal should be multiplied by -1.
    """
    seg_len = int(window_seconds) * int(round(fs))
    if not windows:
        return False
    idx = np.linspace(0, len(windows) - 1, min(max_probe, len(windows))).astype(int)
    sk = []
    for j in idx:
        ss = int(windows[j][0]) * int(round(fs))
        seg = ppg[ss:ss + seg_len]
        if len(seg) < seg_len:
            continue
        try:
            sk.append(_bandpass_skew(seg, fs))
        except Exception:
            continue
    if not sk:
        return False
    return bool(np.median(sk) < 0)


# --------------------------------------------------------------------------- #
# event-free windows (sleep recordings)
# --------------------------------------------------------------------------- #
def event_second_mask(events, total_seconds):
    """Per-second boolean mask, True for every second touched by a scored event.

    *events* is a list of ``(onset_seconds, duration_seconds)``. In the paper the
    scored respiratory events, arousals, and limb movements were used.
    """
    bad = np.zeros(int(total_seconds), dtype=bool)
    for onset, dur in events:
        s = int(np.floor(onset))
        e = max(s + 1, int(np.ceil(onset + dur)))
        if 0 <= s < total_seconds:
            bad[s:min(int(total_seconds), e)] = True
    return bad


def event_free_windows(bad_seconds, window_seconds=C.WINDOW_SECONDS, step_seconds=None):
    """Windows of *window_seconds* placed inside every event-free stretch.

    *bad_seconds* is the mask from :func:`event_second_mask`. Inside each clean
    stretch a window starts at the beginning of the stretch and is moved by
    *step_seconds* (default: no overlap) while it still fits.
    Returns a list of ``(start_second, end_second)``.
    """
    seg_sec = int(window_seconds)
    step_sec = seg_sec if step_seconds is None else int(step_seconds)
    good = ~np.asarray(bad_seconds, dtype=bool)
    n = len(good)
    windows = []
    i = 0
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i
        while j < n and good[j]:
            j += 1
        start = i
        while start + seg_sec <= j:
            windows.append((start, start + seg_sec))
            start += step_sec
        i = j
    return windows
