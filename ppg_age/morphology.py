"""PPG morphology features (133 per window).

Each 300-second window is divided into cardiac cycles (pulse onset to the next
onset). Nineteen features are taken from every cycle: twelve waveform features
(timing, width, area, slope) and seven features from the decomposition of the
cycle into an incident and a reflected wave with two Gaussian functions. The 19
cycle features are then summarised over the window with seven statistics.

Entry point: :func:`segment_vascular_features`.
"""

import numpy as np
import neurokit2 as nk
from scipy import signal as _sig
from scipy.signal import find_peaks, cheby2, filtfilt
from scipy.stats import skew as _skew
from scipy.optimize import nnls
from sklearn.mixture import GaussianMixture


WIDTH_PERCENT = [0.2, 0.4, 0.6, 0.8]


FULL_WAVEFORM_FEATURES = [
    "pulse_interval", "sys_time",
    "sys_widt_20", "sys_widt_40", "sys_widt_60", "sys_widt_80",
    "sys_to_off", "inst_rate",
    "r1_20", "r1_40", "r1_60", "r1_80",
    "r2_20", "r2_40", "r2_60", "r2_80",
    "r3", "r4",
    "area_pulse_interval", "area_onset_max", "area_max_sys", "area_onset_sys",
    "mean_slope_onset_sys", "mean_slope_sys_offset",
]


EXCLUDE_FEATURES = [
    "pulse_interval", "inst_rate", "r1_20", "r1_40", "r1_60", "r1_80",
    "r2_20", "r2_40", "r2_60", "r2_80", "r3", "area_pulse_interval",
]


WAVEFORM_FEATURES = [f for f in FULL_WAVEFORM_FEATURES if f not in EXCLUDE_FEATURES]


GMM_FEATURES = ["area_recon", "area_ppg", "area_overlap", "skew_ppg",
                "skew_recon", "sys_amp", "area_ref_rt_inc"]


BASE_FEATURES = WAVEFORM_FEATURES + GMM_FEATURES


STAT_NAMES = ["median", "iqr", "mean", "std", "p05", "p95", "p95_05"]


def vascular_feature_names():
    """The 133 ``feature_vascular`` column names (feature-major, stat-minor)."""
    return [f"{feat}_{stat}" for feat in BASE_FEATURES for stat in STAT_NAMES]


GMM_M = 2000


GMM_N_INIT = 3


GMM_CORR_THRESHOLD = 0.90


def normalize(data):
    """Min-max scale to [0, 1]; zeros for a constant signal."""
    data = np.asarray(data, dtype=float)
    lo, hi = np.min(data), np.max(data)
    if hi == lo:
        return np.zeros_like(data)
    return (data - lo) / (hi - lo)


def resample(segment, sampling):
    """Resample a single-cycle waveform to *sampling* points."""
    return _sig.resample(segment, sampling)


def cheby2_bandpass(sig, fs, lowcut=0.5, highcut=8.0, order=4, rs=20):
    """4th-order Chebyshev Type II band-pass (0.5-8 Hz), zero-phase."""
    nyq = 0.5 * fs
    b, a = cheby2(order, rs, [lowcut / nyq, highcut / nyq], btype="bandpass")
    return filtfilt(b, a, sig)


def resample_to_original_length(resampled_cycle, start_idx, end_idx):
    """Restore a length-normalised cycle to its original (end-start+1) samples."""
    L_original = int(end_idx) - int(start_idx) + 1
    return _sig.resample(resampled_cycle, L_original)


def calculate_interval(start_idx, next_idx, fs):
    """Time (s) between two raw sample indices."""
    return (next_idx - start_idx) / fs


def calculate_systolic_amp(ppg_1cycle, sys_idx, start_idx):
    """Normalised systolic amplitude = peak - foot (foot at local index 0)."""
    norm_signal = normalize(ppg_1cycle)
    foot = norm_signal[0]
    peak = norm_signal[sys_idx - start_idx]
    return peak - foot


def calculate_sys_width(ppg, percent_h, sys_amp, peak_idx_local):
    """Systolic width at a relative height (interpolated rising/falling crossings).

    Returns ``(width_samples, rise, fall, norm_ppg, target_h)`` or
    ``(None, None, None)`` when a crossing is missing (caller treats the short
    tuple as a failure and skips the cycle, exactly as the reference does).
    """
    ppg = normalize(ppg)
    onset_val = ppg[0]
    target_height = onset_val + percent_h * sys_amp
    rising_cross = None
    for i in range(1, peak_idx_local + 1):
        if ppg[i - 1] <= target_height <= ppg[i]:
            frac = (target_height - ppg[i - 1]) / (ppg[i] - ppg[i - 1])
            rising_cross = (i - 1) + frac
            break
    falling_cross = None
    for i in range(peak_idx_local + 1, len(ppg)):
        if ppg[i - 1] >= target_height >= ppg[i]:
            frac = (target_height - ppg[i]) / (ppg[i - 1] - ppg[i])
            falling_cross = i - frac
            break
    if rising_cross is None or falling_cross is None:
        return None, None, None
    width_samples = falling_cross - rising_cross
    return width_samples, round(rising_cross), round(falling_cross), ppg, target_height


def max_slope_with_index(ppg, idx_start, idx_end, fs):
    """Max forward-difference slope and its global index over [idx_start, idx_end)."""
    dt = 1.0 / fs
    slopes = (ppg[1:] - ppg[:-1]) / dt
    interval_slopes = slopes[idx_start:idx_end]
    if len(interval_slopes) == 0:
        return np.nan, None
    local_idx = int(np.argmax(interval_slopes))
    return interval_slopes[local_idx], idx_start + local_idx


def cut_into_cycle_modify(ppg_signal, sampling, return_indices=False):
    """Cut a PPG segment into cardiac cycles using derivative-based onsets.

    Mirrors the reference ``cut_into_cycle_modify``: systolic peaks via
    ``nk.ppg_findpeaks``; onset = nearest 3rd-derivative peak left of each
    systolic peak with an upstroke >= 120 ms; a cycle spans consecutive valid
    onsets. Each cycle is resampled to *sampling* points. With
    *return_indices* also returns ``(onsets, systolic_peaks, norm_signal)``.
    """
    MIN_UPSTROKE_SAMPLES = int(0.12 * sampling)          # 120 ms criterion
    store_segment = []
    x = np.asarray(ppg_signal, dtype=float)
    lo, hi = np.min(x), np.max(x)
    norm_signal = np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)

    # Derivatives (band-passed + min-max at each stage).
    ppg_1 = normalize(cheby2_bandpass(np.gradient(norm_signal), sampling))
    ppg_2 = normalize(cheby2_bandpass(np.gradient(ppg_1), sampling))
    ppg_3 = normalize(cheby2_bandpass(np.gradient(ppg_2), sampling))

    systolic_peaks_indx = nk.ppg_findpeaks(norm_signal, sampling_rate=sampling)["PPG_Peaks"]
    p1_candidates, _ = find_peaks(ppg_3, distance=int(0.2 * sampling))
    onsets = []
    for peak in systolic_peaks_indx:
        local_p1 = p1_candidates[p1_candidates < peak]
        if len(local_p1) == 0:
            continue
        onset_candidate = local_p1[-1]
        if (peak - onset_candidate) >= MIN_UPSTROKE_SAMPLES:
            onsets.append(onset_candidate)
        else:
            onsets.append(-1)

    for i in range(len(onsets) - 1):
        start, end = onsets[i], onsets[i + 1]
        if start == -1 or end == -1 or end <= start + 1:
            continue
        store_segment.append(resample(norm_signal[start:end], sampling))

    if return_indices:
        return store_segment, onsets, systolic_peaks_indx, norm_signal
    return store_segment


def _rebuild_bounds_from_onsets(onsets):
    """(start, end) bounds for the valid cycles, same rules as the cutter."""
    bounds = []
    for i in range(len(onsets) - 1):
        s, e = onsets[i], onsets[i + 1]
        if s == -1 or e == -1 or e <= s + 1:
            continue
        bounds.append((int(s), int(e)))
    return bounds


def extract_feature_interval(ppg_cycle_resampled, start_idx, end_idx, sys_idx,
                             width_percent, fs):
    """Interval features: intervals, widths at % heights, and ratios r1..r4."""
    ppg_cycle = normalize(resample_to_original_length(ppg_cycle_resampled,
                                                      start_idx, end_idx))
    pulse_interval = calculate_interval(start_idx, end_idx, fs)
    sys_time = calculate_interval(start_idx, sys_idx, fs)
    sys_to_off = calculate_interval(sys_idx, end_idx, fs)
    sys_amp = calculate_systolic_amp(ppg_cycle, sys_idx, start_idx)

    width_list, r1_list, r2_list = [], [], []
    for perc in width_percent:
        width_samples, _, _, _, _ = calculate_sys_width(
            ppg_cycle, percent_h=perc, sys_amp=sys_amp,
            peak_idx_local=sys_idx - start_idx)
        sys_width = width_samples / fs if width_samples is not None else np.nan
        width_list.append(sys_width)
        r1_list.append(sys_width / pulse_interval)
        r2_list.append(sys_width / sys_time)

    inst_rate = 60 / pulse_interval
    r3 = sys_time / pulse_interval
    r4 = sys_to_off / pulse_interval
    return (pulse_interval, sys_time, width_list, sys_to_off, inst_rate,
            r1_list, r2_list, r3, r4)


def extract_feature_area(ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs):
    """Area features by rectangle integration of the normalised cycle."""
    ppg_cycle = normalize(resample_to_original_length(ppg_cycle_resampled,
                                                      start_idx, end_idx))
    dt = 1.0 / fs
    sys_idx_local = sys_idx - start_idx
    area_pulse_interval = np.sum(ppg_cycle) * dt
    area_onset_sys = np.sum(ppg_cycle[:sys_idx_local + 1]) * dt
    _, max_idx_local = max_slope_with_index(ppg_cycle, 0, sys_idx_local, fs)
    area_onset_max = np.sum(ppg_cycle[:max_idx_local + 1]) * dt
    area_max_sys = np.sum(ppg_cycle[max_idx_local:sys_idx_local + 1]) * dt
    return area_pulse_interval, area_onset_max, area_max_sys, area_onset_sys


def extract_feature_slope(ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs):
    """Mean upstroke / downstroke slope of the normalised cycle."""
    ppg_cycle = normalize(resample_to_original_length(ppg_cycle_resampled,
                                                      start_idx, end_idx))
    sys_idx_local = sys_idx - start_idx
    end_idx_local = end_idx - start_idx
    dt = 1.0 / fs
    dy1 = ppg_cycle[sys_idx_local] - ppg_cycle[0]
    dt1 = sys_idx_local * dt
    mean_slope_onset_sys = dy1 / dt1
    dy2 = ppg_cycle[end_idx_local] - ppg_cycle[sys_idx_local]
    dt2 = (end_idx_local - sys_idx_local) * dt
    mean_slope_sys_offset = dy2 / dt2
    return mean_slope_onset_sys, mean_slope_sys_offset


def _waveform_cycle_features(ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs):
    """The kept (12) source-1 features for one cycle, or None on any failure."""
    (pulse_interval, sys_time, width_list, sys_to_off, inst_rate,
     r1, r2, r3, r4) = extract_feature_interval(
        ppg_cycle_resampled, start_idx, end_idx, sys_idx, WIDTH_PERCENT, fs)
    (area_pulse_interval, area_onset_max, area_max_sys,
     area_onset_sys) = extract_feature_area(
        ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs)
    (mean_slope_onset_sys, mean_slope_sys_offset) = extract_feature_slope(
        ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs)

    full = {
        "pulse_interval": pulse_interval, "sys_time": sys_time,
        "sys_widt_20": width_list[0], "sys_widt_40": width_list[1],
        "sys_widt_60": width_list[2], "sys_widt_80": width_list[3],
        "sys_to_off": sys_to_off, "inst_rate": inst_rate,
        "r1_20": r1[0], "r1_40": r1[1], "r1_60": r1[2], "r1_80": r1[3],
        "r2_20": r2[0], "r2_40": r2[1], "r2_60": r2[2], "r2_80": r2[3],
        "r3": r3, "r4": r4,
        "area_pulse_interval": area_pulse_interval,
        "area_onset_max": area_onset_max, "area_max_sys": area_max_sys,
        "area_onset_sys": area_onset_sys,
        "mean_slope_onset_sys": mean_slope_onset_sys,
        "mean_slope_sys_offset": mean_slope_sys_offset,
    }
    return {k: full[k] for k in WAVEFORM_FEATURES}


def gmm_two_gaussians_resample(ppg_cycle, n_components=2, M=GMM_M,
                               random_state=0, n_init=GMM_N_INIT,
                               corr_threshold=GMM_CORR_THRESHOLD,
                               enforce_reflected_smaller=True, eps=1e-12):
    """Decompose one cycle into incident + reflected Gaussians via a resampled GMM.

    Returns ``(incident, reflected, recon, params, corr, ok, reason)``.
    """
    y = np.asarray(ppg_cycle, float)
    N = y.size
    t = np.linspace(0.0, 1.0, N)

    y0 = y - y.min()
    p = y0 / (y0.sum() + eps)
    if not np.isfinite(p).all() or p.sum() <= 0:
        p = np.ones_like(p) / N

    rng = np.random.default_rng(random_state)
    idx = rng.choice(N, size=M, replace=True, p=p)
    t_rep = t[idx].reshape(-1, 1)

    gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                          n_init=n_init, init_params="kmeans",
                          random_state=random_state)
    gmm.fit(t_rep)

    mus = gmm.means_.ravel()
    sig2 = np.array([gmm.covariances_[k].ravel()[0] for k in range(n_components)])
    sig = np.sqrt(np.maximum(sig2, 1e-6))

    order = np.argsort(mus)                    # early = incident, late = reflected
    mus, sig = mus[order], sig[order]

    g1 = np.exp(-0.5 * ((t - mus[0]) / sig[0]) ** 2)
    g2 = np.exp(-0.5 * ((t - mus[1]) / sig[1]) ** 2)
    G = np.vstack([g1, g2]).T
    a, _ = nnls(G, y)

    incident = a[0] * g1
    reflected = a[1] * g2
    recon = incident + reflected

    def corrcoef(x, z):
        x = x - x.mean(); z = z - z.mean()
        return float(np.dot(x, z) / ((np.linalg.norm(x) * np.linalg.norm(z)) + eps))

    corr = corrcoef(y, recon)
    ok, reason = True, None
    if corr < corr_threshold:
        ok, reason = False, f"corr<{corr_threshold:.2f} (corr={corr:.3f})"
    if ok and enforce_reflected_smaller and (reflected.max() > incident.max()):
        ok, reason = False, "max(reflected) > max(incident)"
    return incident, reflected, recon, {"mu": mus, "sigma": sig, "A": a}, corr, ok, reason


def overlap_area(incident, reflected, dt):
    """Area of min(incident, reflected) by the rectangle rule."""
    inc = np.asarray(incident, float)
    ref = np.asarray(reflected, float)
    return float(np.sum(np.minimum(inc, ref)) * dt)


def get_area_under_wave(wave, sampling):
    return float(np.sum(wave) * (1.0 / sampling))


def get_RT_gaussian(wave, sampling):
    return float(np.argmax(wave) / sampling)


def _gmm_cycle_features(ppg_cycle_resampled, start_idx, end_idx, sys_idx, fs,
                        gmm_M=GMM_M, gmm_n_init=GMM_N_INIT,
                        corr_threshold=GMM_CORR_THRESHOLD):
    """The 7 GMM features + the (incident, reflected, recon) waves for one cycle.

    Returns ``(feat_dict, incident, reflected, recon)`` or ``None`` if the GMM
    reconstruction is rejected (``ok == False``). *ppg_cycle_resampled* is the
    length-normalised (L-sample) cycle; *L* also serves as the GMM sampling rate.
    """
    L = len(ppg_cycle_resampled)
    ppg_1cycle = normalize(ppg_cycle_resampled)
    incident, reflected, recon, _params, _corr, ok, _reason = gmm_two_gaussians_resample(
        ppg_1cycle, n_components=2, M=gmm_M, random_state=0, n_init=gmm_n_init,
        corr_threshold=corr_threshold, enforce_reflected_smaller=True)
    if not ok:
        return None

    area_ovl = overlap_area(incident, reflected, dt=1.0 / L)
    area_ppg = get_area_under_wave(ppg_1cycle, sampling=L)
    area_recon = get_area_under_wave(recon, sampling=L)
    skew_ppg = float(_skew(ppg_1cycle))
    skew_recon = float(_skew(recon))
    original_ppg = normalize(resample_to_original_length(ppg_1cycle, start_idx, end_idx))
    sys_amp = calculate_systolic_amp(original_ppg, sys_idx, start_idx)
    area_ref_rt_inc = get_area_under_wave(reflected, sampling=L) / get_RT_gaussian(incident, sampling=L)

    feat = {
        "area_recon": area_recon, "area_ppg": area_ppg, "area_overlap": area_ovl,
        "skew_ppg": skew_ppg, "skew_recon": skew_recon, "sys_amp": sys_amp,
        "area_ref_rt_inc": area_ref_rt_inc,
    }
    return feat, incident, reflected, recon


def _agg_stats(values):
    """7 summary statistics of a 1-D array over its finite entries."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [np.nan] * len(STAT_NAMES)
    p05, p25, p75, p95 = np.percentile(v, [5, 25, 75, 95])
    std = float(np.std(v, ddof=1)) if v.size >= 2 else np.nan
    return [float(np.median(v)), float(p75 - p25), float(np.mean(v)), std,
            float(p05), float(p95), float(p95 - p05)]


def segment_vascular_features(ppg_segment, fs, resample_len=None,
                              gmm_M=GMM_M, gmm_n_init=GMM_N_INIT,
                              corr_threshold=GMM_CORR_THRESHOLD):
    """Cycle-cut one cleaned PPG segment and aggregate to the 133-value row.

    *ppg_segment* is the cleaned (Cheby II + min-max) segment; *fs* its true
    sampling rate. Cycles are resampled to *resample_len* (default ``round(fs)``)
    for the GMM working length. Only cycles valid in **both** sources contribute.

    Returns ``(stats_row, waves, n_valid)`` where *stats_row* is a length-133
    float array (all-NaN if no valid cycle), *waves* is a list of
    ``(incident, reflected, recon)`` tuples (one per valid cycle, each length
    *resample_len*), and *n_valid* the number of valid cycles.
    """
    L = int(round(fs)) if resample_len is None else int(resample_len)
    n_feat, n_stat = len(BASE_FEATURES), len(STAT_NAMES)

    cycles, onsets, sys_peaks, _ = cut_into_cycle_modify(
        ppg_segment, sampling=L, return_indices=True)
    bounds = _rebuild_bounds_from_onsets(onsets)
    m = min(len(cycles), len(bounds))

    per_cycle = []          # list of length-19 feature vectors (valid cycles)
    waves = []
    for k in range(m):
        (start, end) = bounds[k]
        # systolic peak inside this cycle (first one), or -1 if none.
        sys_in = [int(pk) for pk in sys_peaks if start <= pk <= end]
        sys_idx = sys_in[0] if sys_in else -1
        if sys_idx < 0 or not (start < sys_idx < end):
            continue
        cyc = cycles[k]
        try:
            wav = _waveform_cycle_features(cyc, start, end, sys_idx, fs)
        except Exception:
            continue                                  # source-1 failed -> drop
        gmm_out = _gmm_cycle_features(cyc, start, end, sys_idx, fs,
                                      gmm_M=gmm_M, gmm_n_init=gmm_n_init,
                                      corr_threshold=corr_threshold)
        if gmm_out is None:
            continue                                  # GMM rejected -> drop
        gmm_feat, inc, ref, rec = gmm_out
        per_cycle.append([wav[f] for f in WAVEFORM_FEATURES]
                         + [gmm_feat[f] for f in GMM_FEATURES])
        waves.append((inc.astype(np.float32), ref.astype(np.float32),
                      rec.astype(np.float32)))

    if not per_cycle:
        return np.full(n_feat * n_stat, np.nan, dtype=np.float32), [], 0

    mat = np.asarray(per_cycle, dtype=float)          # (n_valid, 19)
    row = np.empty(n_feat * n_stat, dtype=np.float32)
    for j in range(n_feat):
        row[j * n_stat:(j + 1) * n_stat] = _agg_stats(mat[:, j])
    return row, waves, len(per_cycle)
