# Age-Related Changes in PPG Across Sleep and Surgical Datasets and Their Effect on Blood Pressure Estimation

Code and result tables for the paper "Age-Related Changes in PPG Across Sleep and Surgical Datasets and Their Effect on Blood Pressure Estimation" (Chatdanai Hutchaleelaha, Sorrakrit Wannawong, Theerawit Wilaiprasitporn, under review).

This repository contains:

- the **preprocessing** of the PPG signals,
- the **feature extraction** (206 features per 300-second window) with the definition of every feature,
- the **age model** (network definition),
- the **result tables** of Experiment 1 and Experiment 3.

It does not contain the datasets, the dataset loaders, or the training scripts.

## Contents

| Path | What it is |
|---|---|
| [ppg_age/preprocessing.py](ppg_age/preprocessing.py) | Filtering, peak detection, quality check, resampling, polarity check, event-free windows, input of the age model |
| [ppg_age/features.py](ppg_age/features.py) | `extract_window_features`: the 206 features of one window |
| [ppg_age/morphology.py](ppg_age/morphology.py) | PPG morphology features (133) |
| [ppg_age/respiratory.py](ppg_age/respiratory.py) | PPG respiratory features (28) |
| [ppg_age/prv.py](ppg_age/prv.py) | Pulse rate variability features (45) |
| [ppg_age/bp_segments.py](ppg_age/bp_segments.py) | Cleaning of 10-second PPG / blood pressure segments and division into 5-second pieces |
| [ppg_age/age_model.py](ppg_age/age_model.py) | Two-scale network that estimates age from one window |
| [ppg_age/config.py](ppg_age/config.py) | Default settings used in the paper (sampling rates, filter, thresholds) |
| [docs/feature_definitions.md](docs/feature_definitions.md) | Definition of every feature |
| [docs/feature_list.csv](docs/feature_list.csv) | The 206 feature names, one row each, with group and definition |
| [docs/experiment2_flowchart.png](docs/experiment2_flowchart.png) | Procedure of Experiment 2 (schematic) |
| [results/experiment1_age_association.csv](results/experiment1_age_association.csv) | Experiment 1: every feature in every dataset |
| [results/experiment3_bp_age_gap.csv](results/experiment3_bp_age_gap.csv) | Experiment 3: the eight comparisons |
| [examples/example_usage.py](examples/example_usage.py) | Runnable example on a synthetic signal |
| [tests/test_smoke.py](tests/test_smoke.py) | Small tests on synthetic signals |

## Installation

```bash
git clone https://github.com/ChatdanaiHutcha/ppg-age.git
cd ppg-age
pip install -r requirements.txt
```

The results in the paper were produced with Python 3.11, NumPy 2.4, SciPy 1.16, scikit-learn 1.8, NeuroKit2 0.2.10, and PyTorch 2.7. Other versions of NeuroKit2 or scikit-learn can change the detected peaks or the Gaussian fit slightly.

## Quick start

```python
import ppg_age

fs = 125                      # sampling rate of your PPG in Hz
ppg = ...                     # one raw 300-second window, 1-D NumPy array

if ppg_age.keep_window(ppg):                              # not flat, no spike
    out = ppg_age.extract_window_features(ppg, fs)        # set invert=True for an upside-down recording
    features = out["features"]                            # {name: value}, 206 entries
    print(features["sys_time_median"], out["has_respiratory"])

x, keep = ppg_age.prepare_age_model_input(ppg, fs)        # 64 Hz, z-scored: input of the age model
```

A complete example that runs without any dataset:

```bash
python examples/example_usage.py
python tests/test_smoke.py
```

Extracting the 206 features takes about 4 seconds per window on one CPU core.

## Sampling rates

Every function takes the sampling rate as an argument (`fs`), so the code works with any rate. The rates used in the paper are the defaults in [ppg_age/config.py](ppg_age/config.py):

| Dataset | Rate used | Note |
|---|---|---|
| MESA | 128 Hz | Recorded at 256 Hz, resampled to 128 Hz |
| CFS | 128 Hz | |
| HomePAP home | 75 Hz | |
| HomePAP lab | 75 Hz | Recorded at 16 to 256 Hz depending on the recording, resampled to 75 Hz |
| PulseDB (VitalDB, MIMIC) | 125 Hz | |

To use another rate, pass it to the function (`extract_window_features(ppg, fs=100)`) or change `DEFAULT_FS` in the config file. `ppg_age.resample_signal(signal, fs_from, fs_to)` resamples a signal.

## Datasets

The datasets are not distributed here. They can be requested from their sources:

- MESA, CFS, and HomePAP: National Sleep Research Resource, https://sleepdata.org
- PulseDB (VitalDB and MIMIC subsets): https://github.com/pulselabteam/PulseDB

## Preprocessing

**Windows.** PPG is analysed in 300-second windows.

- Sleep datasets (MESA, CFS, HomePAP): windows are taken only from periods free of scored respiratory events, arousals, and limb movements (`event_second_mask`, `event_free_windows`). Recordings with inverted polarity are flipped (`needs_inversion`).
- PulseDB-VitalDB: PulseDB stores 10-second segments at 125 Hz. A window is built by joining 30 consecutive segments of the same surgical case. When a subject has more than one case, only the first is used.

**Filtering and peaks** (`clean_ppg`, `detect_peaks`). Each window is filtered with a zero-phase 4th-order Chebyshev Type II band-pass filter (0.5 to 8 Hz, 20 dB stop-band attenuation) and min-max scaled. Systolic peaks are detected with the Elgendi method in NeuroKit2.

**Low-quality windows** (`keep_window`). A window is removed when it is flat (standard deviation below 1e-4) or contains a spike (any sample more than 10 standard deviations from the window mean).

**Input of the age model** (`prepare_age_model_input`). The remaining windows are resampled to 64 Hz and z-scored one window at a time.

**Blood pressure segments** (`clean_bp_segments`). The 10-second PulseDB segments are filtered in the same way. A segment is kept only if it has at least two systolic peaks, no flat or clipped part in the PPG or the arterial blood pressure signal, a non-negative PPG skewness in both 5-second halves, a stored PPG-to-pressure lag of at most one second, and a correlation of at least 0.9 between the filtered PPG and the lag-aligned pressure signal. Each kept segment is cut into two 5-second pieces, the PPG of each piece is min-max scaled, and both pieces take the systolic and diastolic pressure of their segment as labels.

## Features

206 features in three groups. All definitions are in [docs/feature_definitions.md](docs/feature_definitions.md).

| Group | Features | Built from |
|---|---|---|
| PPG morphology | 133 | 19 cycle features x 7 window statistics |
| PPG respiratory | 28 | RIAV, RIIV, and RIFV signals |
| PRV | 45 | Peak-to-peak intervals |

A group is computed for a window only when the signal supports it: at least one valid cardiac cycle for morphology, breaths covering at least 60% of the window in all three respiratory signals, and at least 10 peak-to-peak intervals for PRV. `extract_window_features` returns NaN for a missing group and reports it in `has_morphology`, `has_respiratory`, and `has_prv`.

The respiratory features assume a 300-second window: the respiratory signals are built on a fixed 300-second grid and the coverage is measured against 300 seconds. A shorter window loses the respiratory group (its coverage falls below 60%), and only the first 300 seconds of a longer window are used for it. The morphology and PRV features work with any window length.

## Age model (Experiment 2)

[ppg_age/age_model.py](ppg_age/age_model.py) holds the network definition (356,513 parameters):

1. Four strided convolution layers encode the pulse shape and reduce the signal from 64 Hz to 4 Hz.
2. Eight residual blocks with dilation doubling from 1 to 128 extend the receptive field over the whole window.
3. The output is pooled over time by its mean and standard deviation (dropout 0.1) and passed to a linear layer.

```python
from ppg_age.age_model import build_age_model
model = build_age_model()          # input (batch, 19200) -> output (batch,) age in years
```

The network was trained with the mean absolute error and the Adam optimizer for up to 300 epochs, stopping when the per-subject validation error did not improve for 75 epochs. Learning rate, weight decay, and batch size were tuned with Bayesian optimization (Optuna, TPE sampler, 20 trials, the first 10 drawn at random, no pruning). One trial trains the five folds, and its score is the mean per-subject validation error over the folds. The search ranges were:

| Setting | Search range |
|---|---|
| Learning rate | 1e-4 to 1e-2 (log scale) |
| Weight decay | 1e-6 to 1e-2 (log scale) |
| Batch size | 16, 32, or 64 |

The age of a subject is the mean prediction over all of the subject's windows. Trained weights are not included.

### How Experiment 2 uses the age model

Experiment 2 asks how large an age difference the PPG can distinguish. It has three steps:

![Procedure of Experiment 2](docs/experiment2_flowchart.png)

1. **Estimate age.** The age model gives one age for every 300-second window. The predicted age of a subject is the mean over the subject's windows. One model was trained on MESA and one on PulseDB-VitalDB, each with five-fold cross-validation, and only the predictions for the validation subjects are used.
2. **Check each pair.** Every two validation subjects in the same fold and the same BMI class form a pair. The pair is correct when the subject who is older is also predicted as older, and wrong when the order is reversed. The predicted ages are those of step 1.
3. **Find the age gap.** The probability of a correct order is modeled against the age difference of the pair with a logistic generalized additive model. The age gap is the age difference at which this probability reaches 0.8. Its 95% confidence interval comes from 2,000 bootstrap samples over subjects.

The figure is a schematic: the ages in step 2 and the curve in step 3 are examples, not results. In step 2, the open circle is the younger subject of the pair and the filled circle is the older one. The code for the pairing and the model fit of steps 2 and 3 is not included in this repository.

## Blood pressure model (Experiment 3)

The blood pressure model is the one-dimensional ResNet of the public BP benchmark, https://github.com/inventec-ai-center/bp-benchmark, and is not copied here. It was used with that repository's configuration for 5-second, 125 Hz input (32 base filters, first kernel 13, kernel 5, stride 4, 2 groups, 8 blocks, squeeze-and-excitation blocks), with two outputs (systolic and diastolic pressure) trained on standardized labels.

## Result tables

**[results/experiment1_age_association.csv](results/experiment1_age_association.csv)** has one row per feature (206 rows). For each of the five datasets it gives:

| Column | Meaning |
|---|---|
| `<dataset>_n_subjects`, `<dataset>_n_windows` | Subjects and windows in the model of that feature |
| `<dataset>_age_form` | Form of the age term chosen for the feature group (by the Akaike information criterion) |
| `<dataset>_fit` | `ok`: the model converged. `unstable`: the model did not converge, so its p-value is not reliable. `failed`: the model could not be fitted and has no p-value |
| `<dataset>_p` | p-value of the likelihood-ratio test for the age term |
| `<dataset>_p_corrected` | p-value after Benjamini-Hochberg correction within the feature group |
| `<dataset>_significant` | Corrected p-value below 0.05 and `<dataset>_fit` is `ok` |
| `n_datasets_significant` | Number of datasets (0 to 5) in which the feature is significant |

Each feature was tested with a linear mixed model with age as the fixed effect of interest, BMI class (normal, overweight, obese) as a covariate, and a random intercept per subject. Nine features are significant in all five datasets.

**[results/experiment3_bp_age_gap.csv](results/experiment3_bp_age_gap.csv)** has one row per comparison (2 test datasets x 2 age ranges x 2 targets = 8 rows). "Matched" is the model trained on the same age range as the test subjects; "mismatched" is the model trained on the other age range.

| Column | Meaning |
|---|---|
| `mae_matched`, `mae_mismatched` | Mean absolute error in mmHg, computed per subject and then averaged over subjects, with 95% bootstrap confidence limits (`_ci_low`, `_ci_high`) |
| `mae_difference` | Mismatched minus matched, with 95% confidence limits |
| `p`, `p_bonferroni`, `significant` | Paired bootstrap over subjects (20,000 samples); Bonferroni correction over the eight comparisons; significant when the corrected p-value is below 0.05 |
| `mean_error_matched`, `mean_error_mismatched` | Mean of predicted minus true pressure in mmHg |
| `mae_training_mean_matched`, `mae_training_mean_mismatched` | Error of always predicting the mean of the model's training labels |

The prediction of a model is the mean of its five cross-validation models.

## Citation

The paper is under review. Until it is published, please cite it as:

```bibtex
@unpublished{hutchaleelaha2026ppgage,
  title  = {Age-Related Changes in {PPG} Across Sleep and Surgical Datasets and Their Effect on Blood Pressure Estimation},
  author = {Hutchaleelaha, Chatdanai and Wannawong, Sorrakrit and Wilaiprasitporn, Theerawit},
  note   = {Under review},
  year   = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
