"""Load, clean and augment lung-sound recordings.

All functions work on mono NumPy arrays sampled at `sample_rate` Hz.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SUPPORTED = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def load_audio_file(file_path, sample_rate: int = 22050, duration: float | None = None):
    """Load an audio file as a mono float array in [-1, 1].

    Returns (audio, sample_rate), or (None, None) if the file cannot be read.
    """
    path = Path(file_path)
    try:
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Unsupported audio format: {path.suffix}")
        audio, sr = librosa.load(str(path), sr=sample_rate, mono=True, duration=duration)
        if audio.size == 0:
            raise ValueError("Audio file is empty")
        return audio, sr
    except Exception as exc:  # noqa: BLE001 - report and carry on with other files
        print(f"Error loading audio file {path}: {exc}")
        return None, None


def save_audio_file(audio: np.ndarray, sample_rate: int, output_path) -> bool:
    """Save audio as a WAV file."""
    try:
        sf.write(str(output_path), audio, sample_rate)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"Error saving audio file: {exc}")
        return False


def bandpass_filter(audio: np.ndarray, sr: int, low: float = 100.0, high: float = 2000.0, order: int = 4) -> np.ndarray:
    """Keep the 100-2,000 Hz band where breath sounds, wheezes and crackles live."""
    nyquist = sr / 2
    high = min(high, nyquist * 0.99)
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, audio)


def normalize_audio(audio: np.ndarray, target_level: float = -20.0) -> np.ndarray:
    """Scale audio so its RMS level is `target_level` dB, then clip to [-1, 1]."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms == 0:
        return audio
    gain = 10 ** ((target_level - 20 * np.log10(rms)) / 20)
    return np.clip(audio * gain, -1.0, 1.0)


def remove_silence(audio: np.ndarray, sr: int, threshold: float = 0.01,
                   frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Trim quiet parts at the start and end of a recording."""
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    loud = np.where(rms > threshold)[0]
    if loud.size == 0:
        return audio
    start = librosa.frames_to_samples(loud[0], hop_length=hop_length)
    end = min(librosa.frames_to_samples(loud[-1], hop_length=hop_length) + hop_length, len(audio))
    trimmed = audio[start:end]
    return trimmed if trimmed.size else audio


def fix_length(audio: np.ndarray, sr: int, seconds: float = 3.0) -> np.ndarray:
    """Pad with zeros or cut so every clip is exactly `seconds` long."""
    return librosa.util.fix_length(audio, size=int(sr * seconds))


def augment_audio(audio: np.ndarray, sr: int, kind: str = "noise", rng: np.random.Generator | None = None) -> np.ndarray:
    """Make a slightly changed copy of a recording to enlarge small classes.

    kind: "noise" | "pitch_shift" | "time_stretch" | "volume"
    """
    rng = rng or np.random.default_rng()
    if kind == "noise":
        return audio + rng.normal(0, 0.005, len(audio))
    if kind == "pitch_shift":
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=rng.uniform(-2, 2))
    if kind == "time_stretch":
        return librosa.effects.time_stretch(audio, rate=rng.uniform(0.8, 1.2))
    if kind == "volume":
        return audio * rng.uniform(0.7, 1.3)
    raise ValueError(f"Unknown augmentation: {kind}")


def validate_audio_file(file_path, min_duration: float = 0.5, max_duration: float = 60.0):
    """Check a recording is loadable, long enough and not silent. Returns (ok, message)."""
    audio, sr = load_audio_file(file_path)
    if audio is None:
        return False, "Cannot load audio file"
    duration = len(audio) / sr
    if duration < min_duration:
        return False, f"Audio too short: {duration:.2f}s (minimum {min_duration}s)"
    if duration > max_duration:
        return False, f"Audio too long: {duration:.2f}s (maximum {max_duration}s)"
    if np.max(np.abs(audio)) < 0.001:
        return False, "Audio level too low (almost silent)"
    return True, "Valid audio file"
