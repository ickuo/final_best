"""
features.py
====================================================================
EEG signal preprocessing and feature extraction.
Must match exactly what main_improved.py used at training time, otherwise
the saved model will see different statistics and break.
"""
import numpy as np
from scipy import signal, stats

FS = 512                   # BrainLink fixed sample rate
_NYQ = 0.5 * FS

# Pre-design filters once at module load (filtfilt is zero-phase)
_BP_B, _BP_A = signal.butter(4, [1/_NYQ, 40/_NYQ], btype='band')
_NOTCH_B, _NOTCH_A = signal.iirnotch(60, 30, FS)


def clean_signal(sig_arr, normalize=True):
    """
    Remove DC, bandpass 1-40 Hz, 60 Hz notch (zero-phase), then optionally
    z-score normalize the amplitude.

    Why normalize: the training dataset came from brainlink.exe (small,
    pre-scaled integer units, std ~30-260), but live capture via the
    BrainLinkParser raw_callback is ~12-bit ADC values (±2048, std ~400).
    Amplitude-dependent features (rms, ptp, variance, Hjorth, absolute band
    power) would otherwise be ~15x larger live than in training, pushing
    every window into the high-activity classes (Focus/Blink) with saturated
    confidence. Dividing by the per-window std makes the features depend on
    the signal's SHAPE / spectral distribution rather than its absolute
    scale, so the same model works regardless of source units.

    This is applied at BOTH training and inference time (rich_features calls
    it), so the statistics stay consistent.
    """
    s = sig_arr - np.mean(sig_arr)
    s = signal.filtfilt(_BP_B, _BP_A, s)
    s = signal.filtfilt(_NOTCH_B, _NOTCH_A, s)
    if normalize:
        sd = np.std(s)
        if sd > 1e-8:
            s = s / sd
    return s


def _band_power(psd, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    if not m.any():
        return 0.0
    return float(np.trapezoid(psd[m], freqs[m]))


def _hjorth(x):
    """Hjorth Activity / Mobility / Complexity — classic time-domain features."""
    var0 = np.var(x)
    if var0 == 0:
        return 0.0, 0.0, 0.0
    d1 = np.diff(x); var1 = np.var(d1)
    d2 = np.diff(d1); var2 = np.var(d2)
    mob = np.sqrt(var1 / var0) if var0 > 0 else 0.0
    com = (np.sqrt(var2 / var1) / mob) if (var1 > 0 and mob > 0) else 0.0
    return float(var0), float(mob), float(com)


def rich_features(seg, fs=FS):
    """
    Extract a 24-dimensional, SCALE-INVARIANT feature vector from one EEG
    segment. Used at both training (train_loso.py) and inference (reader.py).

    Design note (important): the training dataset is brainlink.exe output
    (std ~30-260) while live capture via BrainLinkParser raw_callback is
    ~12-bit ADC (±2048, std ~400) — about 15x larger. To make the SAME model
    work on both, every feature here is independent of absolute amplitude:
      - the signal is z-scored in clean_signal() (std -> 1), and
      - we only use shape / ratio / relative-power features, never absolute
        amplitude (no raw rms / ptp / variance / absolute band power).
    This trades a few % of dataset accuracy (which came from an amplitude
    cue that does NOT transfer across capture sources) for cross-device
    robustness, so live classification no longer collapses to Focus/Blink.
    """
    s = clean_signal(seg)              # zero-phase filtered AND z-scored

    # ---- Time-domain shape features (all scale-free) ----
    rms = float(np.sqrt(np.mean(s ** 2)))      # ~1 after z-score, kept for stability
    ptp = float(np.ptp(s))
    crest = float(ptp / (rms + 1e-10))         # crest factor — peakiness (blink spikes)
    sk = float(stats.skew(s))
    kt = float(stats.kurtosis(s))              # high for spiky blink signals
    zcr = float(np.mean(np.abs(np.diff(np.sign(s))) > 0))
    # Hjorth mobility & complexity are ratios of variances -> scale-free.
    # (Activity = variance is dropped because after z-score it is ~constant.)
    _, h_mob, h_com = _hjorth(s)
    # Fraction of samples beyond 2 std — another peakiness/outlier measure
    p_out = float(np.mean(np.abs(s) > 2.0))

    # ---- Spectral features ----
    freqs, psd = signal.welch(s, fs, nperseg=min(fs * 2, len(s)))
    delta = _band_power(psd, freqs, 1, 4)
    theta = _band_power(psd, freqs, 4, 8)
    alpha = _band_power(psd, freqs, 8, 13)
    beta = _band_power(psd, freqs, 13, 30)
    gamma = _band_power(psd, freqs, 30, 40)
    total = delta + theta + alpha + beta + gamma + 1e-10

    # Relative band power (sums to ~1, scale-free)
    rd, rt, ra, rb, rg = (delta/total, theta/total, alpha/total,
                          beta/total, gamma/total)

    # Classic attention / engagement ratios (scale-free)
    theta_beta = theta / (beta + 1e-10)
    alpha_beta = alpha / (beta + 1e-10)
    engagement = beta / (alpha + theta + 1e-10)
    delta_theta = delta / (theta + 1e-10)

    # Spectral entropy on 1-40 Hz (normalized PSD -> scale-free)
    psd_n = psd[(freqs >= 1) & (freqs <= 40)]
    psd_n = psd_n / (psd_n.sum() + 1e-10)
    spec_ent = float(-np.sum(psd_n * np.log(psd_n + 1e-10)))

    # Spectral centroid & peak alpha frequency (Hz positions -> scale-free)
    fr = (freqs >= 1) & (freqs <= 40)
    spec_cent = float(np.sum(freqs[fr] * psd_n) ) if fr.any() else 10.0
    am = (freqs >= 8) & (freqs <= 13)
    paf = float(freqs[am][np.argmax(psd[am])]) if am.any() else 10.0

    # Total of 24 features, all amplitude-independent
    return np.array([
        crest, sk, kt, zcr, p_out,          # 5 time-domain shape
        h_mob, h_com,                        # 2 Hjorth (ratios)
        rd, rt, ra, rb, rg,                  # 5 relative band power
        theta_beta, alpha_beta, engagement, delta_theta,  # 4 ratios
        spec_ent, spec_cent, paf,            # 3 spectral shape
        ra/(rt+1e-10), rb/(rd+1e-10),        # 2 extra band ratios
        ra+rb, rt+rd,                        # 2 grouped relative powers
        rms,                                 # 1 (≈1; harmless anchor)
    ])
