# Feature definitions

206 features are extracted from each 300-second PPG window, in three groups. The complete list, one row per feature, is in [feature_list.csv](feature_list.csv).

| Group | Features | Built from |
|---|---|---|
| PPG morphology | 133 | 19 cycle features x 7 window statistics |
| PPG respiratory | 28 | RIAV, RIIV, and RIFV signals |
| PRV | 45 | Peak-to-peak intervals |

A group is computed for a window only when the signal supports it: at least one valid cardiac cycle for morphology, breaths covering at least 60% of the window in all three respiratory signals, and at least 10 peak-to-peak intervals for PRV. Otherwise the features of that group are NaN.

## 1. PPG morphology (133)

The window is band-pass filtered, min-max scaled, and divided into cardiac cycles. A cycle runs from one pulse onset to the next. Systolic peaks come from NeuroKit2; the onset is the nearest peak of the third derivative before each systolic peak. Each cycle is min-max scaled before its features are taken.

### Waveform features (12 per cycle)

| Name | Definition |
|---|---|
| `sys_time` | Systolic time: time from pulse onset to the systolic peak (s) |
| `sys_widt_20` | Pulse width at 20% of the systolic amplitude (s) |
| `sys_widt_40` | Pulse width at 40% of the systolic amplitude (s) |
| `sys_widt_60` | Pulse width at 60% of the systolic amplitude (s) |
| `sys_widt_80` | Pulse width at 80% of the systolic amplitude (s) |
| `sys_to_off` | Time from the systolic peak to the end of the cycle (s) |
| `r4` | Ratio of the peak-to-end time to the cycle duration |
| `area_onset_max` | Area under the cycle from pulse onset to the point of maximum upslope |
| `area_max_sys` | Area under the cycle from the point of maximum upslope to the systolic peak |
| `area_onset_sys` | Area under the cycle from pulse onset to the systolic peak |
| `mean_slope_onset_sys` | Mean slope from pulse onset to the systolic peak |
| `mean_slope_sys_offset` | Mean slope from the systolic peak to the end of the cycle |

### Wave-decomposition features (7 per cycle)

Each cycle is resampled to a fixed length and decomposed into an incident and a reflected wave with a mixture of two Gaussian functions. A cycle is used only when the sum of the two waves correlates at least 0.90 with the cycle.

| Name | Definition |
|---|---|
| `area_recon` | Area under the sum of the two fitted Gaussian waves |
| `area_ppg` | Area under the length-normalised cycle |
| `area_overlap` | Overlap area between the incident and the reflected wave |
| `skew_ppg` | Skewness of the cycle |
| `skew_recon` | Skewness of the sum of the two fitted Gaussian waves |
| `sys_amp` | Systolic amplitude: peak minus onset value of the scaled cycle |
| `area_ref_rt_inc` | Area of the reflected wave divided by the time to the peak of the incident wave |

### Window statistics (7)

Every cycle feature is summarised over the cycles of the window. The feature name is `<cycle feature>_<statistic>`, for example `sys_time_median`.

| Suffix | Statistic |
|---|---|
| `median` | median |
| `iqr` | interquartile range |
| `mean` | mean |
| `std` | standard deviation |
| `p05` | 5th percentile |
| `p95` | 95th percentile |
| `p95_05` | 95th minus 5th percentile |

## 2. PPG respiratory (28)

Three respiratory signals are derived beat by beat from the same cardiac cycles:

- **RIAV**, respiratory-induced amplitude variation: the onset-to-peak amplitude of each pulse.
- **RIIV**, respiratory-induced intensity variation: the value at each pulse onset.
- **RIFV**, respiratory-induced frequency variation: the peak-to-peak interval.

Each signal is interpolated to 4 Hz and band-pass filtered (0.08-0.70 Hz, second-order Butterworth, zero-phase). Breaths are detected as peak-to-trough cycles, and breaths outside 5 to 40 breaths per minute are discarded.

RIAV and RIIV each give 11 features (`riav_...`, `riiv_...`):

| Name ending | Definition |
|---|---|
| `amplitude_median_segment` | Median breath amplitude (peak minus starting trough) |
| `amplitude_iqr_segment` | Interquartile range of the breath amplitude |
| `rising_area_median_segment` | Median area under the rising part of the breath |
| `falling_area_median_segment` | Median area under the falling part of the breath |
| `rising_slope_median_segment` | Median slope of the rising part of the breath |
| `falling_slope_median_segment` | Median slope of the falling part of the breath |
| `rising_time_median_segment` | Median duration of the rising part of the breath (s) |
| `falling_time_median_segment` | Median duration of the falling part of the breath (s) |
| `median_rr_segment` | Median respiratory rate (breaths per minute) |
| `iqr_rr_segment` | Interquartile range of the respiratory rate |
| `rmssd_rr_segment` | Root mean square of successive differences of the respiratory rate |

RIFV gives 6 features (`rifv_...`):

| Name ending | Definition |
|---|---|
| `median_rr_segment` | Median respiratory rate (breaths per minute) |
| `mean_rr_segment` | Mean respiratory rate (breaths per minute) |
| `sd_rr_segment` | Standard deviation of the respiratory rate |
| `iqr_rr_segment` | Interquartile range of the respiratory rate |
| `rmssd_rr_segment` | Root mean square of successive differences of the respiratory rate |
| `cv_rr_segment` | Coefficient of variation of the respiratory rate |

## 3. Pulse rate variability (45)

Systolic peaks are detected with the Elgendi method of NeuroKit2 on the filtered, scaled window, and the peak-to-peak intervals (ms) are used. The frequency-domain indices need at least 20 intervals spanning 30 seconds; the intervals are interpolated to 4 Hz (cubic) and the spectrum is estimated with the Welch method. Feature names carry the prefix `prv_`.

| Name | Definition |
|---|---|
| `prv_MeanNN` | Mean of the intervals (ms) |
| `prv_MedianNN` | Median of the intervals (ms) |
| `prv_SDNN` | Standard deviation of the intervals (ms) |
| `prv_RMSSD` | Root mean square of successive differences (ms) |
| `prv_SDSD` | Standard deviation of successive differences (ms) |
| `prv_pNN50` | Share of successive differences above 50 ms (%) |
| `prv_pNN20` | Share of successive differences above 20 ms (%) |
| `prv_CVNN` | SDNN divided by MeanNN (%) |
| `prv_CVSD` | RMSSD divided by MeanNN |
| `prv_HTI` | Triangular index: number of intervals divided by the height of their histogram (bin 7.8125 ms) |
| `prv_VLF` | Power in 0.0033-0.04 Hz |
| `prv_LF` | Power in 0.04-0.15 Hz |
| `prv_HF` | Power in 0.15-0.40 Hz |
| `prv_TP` | Total power (VLF + LF + HF) |
| `prv_LFHF` | LF divided by HF |
| `prv_LFnu` | LF in normalised units: 100 x LF / (LF + HF) |
| `prv_HFnu` | HF in normalised units: 100 x HF / (LF + HF) |
| `prv_SD1` | Poincare plot: spread perpendicular to the line of identity |
| `prv_SD2` | Poincare plot: spread along the line of identity |
| `prv_SD1SD2` | SD1 divided by SD2 |
| `prv_SampEn` | Sample entropy (dimension 2, tolerance 0.2 x SDNN) |
| `prv_DFA_a1` | Short-term detrended fluctuation exponent (scales 4-16 beats) |
| `prv_CSI` | Cardiac sympathetic index: SD2 / SD1 |
| `prv_CVI` | Cardiac vagal index: log10(16 x SD1 x SD2) |
| `prv_GI` | Asymmetry index (Guzik): share of the squared distances to the line of identity contributed by points above it (%); equal to the C1d index |
| `prv_SI` | Asymmetry index (slope): share of the squared phase angles relative to the line of identity contributed by points above it (%) |
| `prv_AI` | Asymmetry index (area): share of the sector areas contributed by points above the line of identity (%) |
| `prv_PIP` | Percentage of inflection points |
| `prv_IALS` | Inverse of the average length of acceleration / deceleration runs |
| `prv_PSS` | Percentage of intervals in short runs (fewer than 3) |
| `prv_PAS` | Percentage of intervals in alternation runs (4 or more) |
| `prv_MFDFA_a1_Width` | Multifractal DFA: width of the singularity spectrum |
| `prv_MFDFA_a1_Peak` | Multifractal DFA: position of the spectrum peak |
| `prv_MFDFA_a1_Delta` | Multifractal DFA: height difference of the spectrum ends |
| `prv_MFDFA_a1_Asymmetry` | Multifractal DFA: asymmetry of the spectrum |
| `prv_MadNN` | Median absolute deviation of the intervals (ms) |
| `prv_IQRNN` | Interquartile range of the intervals (ms) |
| `prv_Prc20NN` | 20th percentile of the intervals (ms) |
| `prv_Prc80NN` | 80th percentile of the intervals (ms) |
| `prv_MinNN` | Shortest interval (ms) |
| `prv_MaxNN` | Longest interval (ms) |
| `prv_MCVNN` | MadNN divided by MedianNN |
| `prv_HFD` | Higuchi fractal dimension (k max 10) |
| `prv_KFD` | Katz fractal dimension |
| `prv_LZC` | Lempel-Ziv complexity |
