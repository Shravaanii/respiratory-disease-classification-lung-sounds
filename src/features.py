"""Turn lung-sound recordings into features for the CNN, LSTM and CNN-LSTM models.

* `summary_features`   – one row of numbers per recording (MFCC, spectral, ZCR, RMS, chroma, ...)
* `mel_spectrogram`    – 128 x 128 image for the CNN and the CNN-LSTM
* `mfcc_sequence`      – 128 time steps x 40 coefficients for the LSTM
* `AudioProcessor`     – builds a scaled feature matrix and train / validation / test splits
"""
from __future__ import annotations

import warnings

import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .audio_utils import fix_length, load_audio_file

warnings.filterwarnings("ignore", category=UserWarning)

N_FFT = 1024
HOP = 512
N_MELS = 128
N_MFCC = 40


def summary_features(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Mean and spread of common acoustic features across a recording."""
    f: dict[str, float] = {}

    def add(name: str, values: np.ndarray) -> None:
        f[f"{name}_mean"] = float(np.mean(values))
        f[f"{name}_std"] = float(np.std(values))

    add("zcr", librosa.feature.zero_crossing_rate(audio))
    add("rms", librosa.feature.rms(y=audio))
    add("spectral_centroid", librosa.feature.spectral_centroid(y=audio, sr=sr))
    add("spectral_rolloff", librosa.feature.spectral_rolloff(y=audio, sr=sr))
    add("spectral_bandwidth", librosa.feature.spectral_bandwidth(y=audio, sr=sr))
    add("spectral_contrast", librosa.feature.spectral_contrast(y=audio, sr=sr))
    add("chroma", librosa.feature.chroma_stft(y=audio, sr=sr))
    add("tonnetz", librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr))
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    for i, row in enumerate(mfccs):
        add(f"mfcc_{i}", row)
    try:
        tempo = librosa.feature.rhythm.tempo(y=audio, sr=sr)
        f["tempo"] = float(np.atleast_1d(tempo)[0])
    except Exception:  # noqa: BLE001 - very short clips have no tempo
        f["tempo"] = 0.0
    return f


def get_audio_features(file_path, sample_rate: int = 22050) -> dict[str, float]:
    """Load a file and return its duration, sample rate and summary features."""
    audio, sr = load_audio_file(file_path, sample_rate=sample_rate)
    if audio is None:
        return {}
    return {"duration": len(audio) / sr, "sample_rate": sr, **summary_features(audio, sr)}


def mel_spectrogram(audio: np.ndarray, sr: int, size: int = 128) -> np.ndarray:
    """Log-power mel spectrogram resized to size x size (input for the CNN)."""
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    db = librosa.power_to_db(mel, ref=np.max)
    db = librosa.util.fix_length(db, size=size, axis=1)  # pad or cut the time axis
    return ((db - db.min()) / (db.max() - db.min() + 1e-8)).astype(np.float32)


def mfcc_sequence(audio: np.ndarray, sr: int, steps: int = 128) -> np.ndarray:
    """MFCCs as a (time steps x 40) sequence (input for the LSTM)."""
    m = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    m = librosa.util.fix_length(m, size=steps, axis=1)
    return m.T.astype(np.float32)


class AudioProcessor:
    """Build a scaled feature matrix and stratified splits from a list of labelled files.

    Each item in `file_list` is a dict with "path" and "label".
    """

    def __init__(self, sample_rate: int = 22050, duration: float = 3.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: list[str] = []

    def load(self, path):
        audio, sr = load_audio_file(path, sample_rate=self.sample_rate)
        if audio is None:
            return None, None
        return fix_length(audio, sr, self.duration), sr

    def prepare_dataset(self, file_list: list[dict]):
        rows, labels = [], []
        for item in file_list:
            audio, sr = self.load(item["path"])
            if audio is None:
                continue
            feats = summary_features(audio, sr)
            self.feature_names = list(feats)
            rows.append(list(feats.values()))
            labels.append(item["label"])
        if not rows:
            raise ValueError("No usable audio files were found.")
        X = self.scaler.fit_transform(np.array(rows, dtype=np.float64))
        y = self.label_encoder.fit_transform(np.array(labels))
        return X, y

    @staticmethod
    def split_dataset(X, y, test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
        """Train / validation / test split that keeps the class balance in each part."""
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=val_size / (1 - test_size), random_state=random_state, stratify=y_tmp)
        return X_train, X_val, X_test, y_train, y_val, y_test


def class_counts(file_list: list[dict]) -> dict[str, int]:
    """How many recordings each class has (to spot imbalance before training)."""
    labels, counts = np.unique([item["label"] for item in file_list], return_counts=True)
    return {str(k): int(v) for k, v in zip(labels, counts)}
