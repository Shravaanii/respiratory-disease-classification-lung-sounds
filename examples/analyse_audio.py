"""Analyse one lung-sound recording.

    python examples/analyse_audio.py path/to/recording.wav

Prints the main acoustic features and saves interactive waveform and
mel-spectrogram charts as HTML files next to the recording.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import bandpass_filter, load_audio_file, normalize_audio, validate_audio_file  # noqa: E402
from src.features import mel_spectrogram, mfcc_sequence, summary_features  # noqa: E402
from src.visualizations import create_mel_spectrogram_plot, create_waveform_plot  # noqa: E402


def main(path: str) -> None:
    ok, message = validate_audio_file(path)
    print(f"Check: {message}")
    if not ok:
        return
    audio, sr = load_audio_file(path)
    clean = normalize_audio(bandpass_filter(audio, sr))
    print(f"Duration: {len(audio) / sr:.2f} s at {sr} Hz")

    feats = summary_features(clean, sr)
    for name in ["zcr_mean", "rms_mean", "spectral_centroid_mean", "spectral_rolloff_mean", "mfcc_0_mean"]:
        print(f"{name:>24}: {feats[name]:.4f}")
    print(f"CNN input (mel spectrogram): {mel_spectrogram(clean, sr).shape}")
    print(f"LSTM input (MFCC sequence):  {mfcc_sequence(clean, sr).shape}")

    out = Path(path).with_suffix("")
    create_waveform_plot(clean, sr, Path(path).name).write_html(f"{out}_waveform.html")
    create_mel_spectrogram_plot(clean, sr, Path(path).name).write_html(f"{out}_mel.html")
    print(f"Saved {out}_waveform.html and {out}_mel.html")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
