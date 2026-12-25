"""Default settings used in the paper. Every function also takes these values as
arguments, so they can be changed per call without editing this file."""

# Sampling rate (Hz) at which the PPG of each dataset was analysed.
# Change a value here, or pass ``fs=...`` to the functions, when your data differ.
DEFAULT_FS = {
    "mesa": 128,           # recorded at 256 Hz, resampled to 128 Hz
    "cfs": 128,            # recorded at 128 Hz
    "homepap_home": 75,    # recorded at 75 Hz
    "homepap_lab": 75,     # recorded at 16 to 256 Hz depending on the recording, resampled to 75 Hz
    "pulsedb_vitaldb": 125,
    "pulsedb_mimic": 125,
}

# ---- 300-second analysis window ----
WINDOW_SECONDS = 300

# ---- band-pass filter: zero-phase Chebyshev Type II ----
PPG_BAND_HZ = (0.5, 8.0)
PPG_FILTER_ORDER = 4
PPG_CHEBY2_RS_DB = 20          # stop-band attenuation (dB)

# ---- low-quality window check ----
FLAT_STD = 1e-4                # flat: standard deviation of the window below this
SPIKE_Z = 10.0                 # spike: any sample further than this many SDs from the window mean

# ---- input of the age model ----
AGE_MODEL_FS = 64              # windows are resampled to 64 Hz and z-scored one by one

# ---- when a feature group is computed for a window ----
RESP_MIN_COVERAGE = 0.60       # respiratory: breaths must cover at least 60 % of all three respiratory signals
PRV_MIN_INTERVALS = 10         # PRV: at least 10 peak-to-peak intervals
MORPH_MIN_CYCLES = 1           # morphology: at least one valid cardiac cycle

# ---- blood-pressure segments (PulseDB, 10 s at 125 Hz) ----
BP_FS = 125
BP_SEGMENT_SECONDS = 10
BP_PIECE_SECONDS = 5           # two pieces per kept segment
BP_MIN_PEAKS = 2               # at least two systolic peaks in the segment
BP_EXTREME_RUN = 3             # clipped: more than this many consecutive samples at the segment minimum or maximum
BP_FLAT_SECONDS = 1.0          # flat: the same value for longer than this
BP_SKEW_MIN = 0.0              # skewness of the filtered PPG in each 5-second half must be at least this
BP_CORR_MIN = 0.9              # correlation between filtered PPG and lag-aligned filtered ABP must be at least this
BP_MAX_LAG_SECONDS = 1.0       # segments whose stored PPG-ABP lag is longer than this are dropped
