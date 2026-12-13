"""Audio loading, mel spectrogram features, augmentation, and caching.

Pipeline for one clip (same for training and the demo):
    load (22050 Hz mono) -> trim silence -> pad or crop to 3 s
    -> mel spectrogram (128 bands) -> dB -> normalize (mean 0, std 1)
Output shape: (N_MELS, N_FRAMES) = (128, 130).

Run `python src/features.py` to cache every clip in metadata.csv into mels.npy.
"""
import csv
import time

import librosa
import numpy as np

try:
    from . import config
except ImportError:  # allows `python src/features.py`
    import config

N_FRAMES = 1 + config.NUM_SAMPLES // config.HOP_LENGTH  # 130 frames for 3 s


# ---------- Waveform steps ----------

def load_audio(path):
    """Load a file as mono float32 at the project sample rate."""
    y, _ = librosa.load(path, sr=config.SAMPLE_RATE, mono=True)
    return y


def trim_silence(y):
    """Remove leading and trailing silence quieter than TRIM_TOP_DB below the peak."""
    y_trim, _ = librosa.effects.trim(y, top_db=config.TRIM_TOP_DB)
    return y_trim if len(y_trim) > 0 else y


def fix_length(y, n=config.NUM_SAMPLES):
    """Pad with zeros at the end, or keep the center part, so len(y) == n."""
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    return np.pad(y, (0, n - len(y)))


# ---------- Spectrogram steps ----------

def mel_spectrogram(y):
    """Log mel spectrogram in dB, shape (N_MELS, N_FRAMES)."""
    m = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS,
    )
    return librosa.power_to_db(m, ref=np.max)


def normalize(spec, eps=1e-6):
    """Scale one spectrogram to mean 0 and std 1."""
    return (spec - spec.mean()) / (spec.std() + eps)


def wave_to_features(y):
    """Raw waveform to model input. Use this in the demo too."""
    y = fix_length(trim_silence(y))
    return normalize(mel_spectrogram(y)).astype(np.float32)


def extract_features(path):
    """Audio file path to model input, shape (128, 130)."""
    return wave_to_features(load_audio(path))


# ---------- Augmentation (train set only) ----------

def add_noise(y, rng, snr_db_range=(15, 30)):
    """Add white noise at a random signal to noise ratio (in dB)."""
    snr_db = rng.uniform(*snr_db_range)
    signal_power = np.mean(y ** 2) + 1e-10
    noise_power = signal_power / (10 ** (snr_db / 10))
    return y + rng.normal(0, np.sqrt(noise_power), size=y.shape).astype(y.dtype)


def pitch_shift(y, rng, max_steps=2.0):
    """Shift pitch up or down by up to max_steps semitones. Slow, so use offline."""
    steps = rng.uniform(-max_steps, max_steps)
    return librosa.effects.pitch_shift(y, sr=config.SAMPLE_RATE, n_steps=steps)


def time_shift(spec, rng, max_frames=15):
    """Roll the spectrogram left or right along time by up to max_frames."""
    return np.roll(spec, rng.integers(-max_frames, max_frames + 1), axis=1)


def spec_augment(spec, rng, n_freq_masks=2, max_freq=15, n_time_masks=2, max_time=20):
    """SpecAugment: blank out random frequency bands and time strips with 0 (the mean)."""
    spec = spec.copy()
    n_mels, n_frames = spec.shape
    for _ in range(n_freq_masks):
        w = rng.integers(0, max_freq + 1)
        f0 = rng.integers(0, n_mels - w + 1)
        spec[f0:f0 + w, :] = 0.0
    for _ in range(n_time_masks):
        w = rng.integers(0, max_time + 1)
        t0 = rng.integers(0, n_frames - w + 1)
        spec[:, t0:t0 + w] = 0.0
    return spec


# ---------- Caching ----------

def cache_all(metadata_csv=config.METADATA_CSV, out_npy=config.MELS_NPY):
    """Compute features for every row of metadata.csv and save one stacked array."""
    from tqdm import tqdm

    with open(metadata_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    mels = np.zeros((len(rows), config.N_MELS, N_FRAMES), dtype=np.float32)
    for i, row in enumerate(tqdm(rows, desc="mel spectrograms")):
        mels[i] = extract_features(config.ROOT / row["path"])
    np.save(out_npy, mels)
    return mels


if __name__ == "__main__":
    t0 = time.time()
    mels = cache_all()
    print(f"Saved {mels.shape} {mels.dtype} to {config.MELS_NPY} in {time.time() - t0:.0f} s")
    print(f"Size on disk: {config.MELS_NPY.stat().st_size / 1e6:.1f} MB")
    print(f"Mean {mels.mean():.3f}, std {mels.std():.3f}, any NaN: {np.isnan(mels).any()}")
