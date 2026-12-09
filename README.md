# Respiratory Disease Classification from Lung Sounds

**A comparative study of CNN, LSTM and hybrid CNN-LSTM models for classifying respiratory diseases from stethoscope recordings.**
Final-year B.E. project, CSE (Artificial Intelligence & Machine Learning), Smt. Indira Gandhi College of Engineering, University of Mumbai, 2025–26.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Librosa](https://img.shields.io/badge/Audio-Librosa-4B8BBE)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

![The Streamlit app running the hybrid CNN-LSTM model on a lung-sound recording](docs/images/app-hybrid.png)

## The problem

Doctors diagnose lung conditions partly by listening with a stethoscope. Wheezes, crackles and other abnormal sounds point to diseases such as COPD, pneumonia and asthma, but recognising them depends heavily on the listener's experience, and specialists are scarce in many places. This project explores whether deep learning can classify these conditions automatically from a recording.

## The approach

Lung sounds carry information in two ways: **what** the sound looks like across frequencies, and **how** it changes over a breath. The project compares three models, each built to capture one or both:

| Model | Input | What it learns |
|---|---|---|
| **CNN** | Mel spectrogram (128 × 128) | Spectral patterns, such as the narrow bands of a wheeze or the short bursts of crackles |
| **LSTM** | MFCC sequence (128 steps × 40) | How the sound changes over time, such as a long expiration |
| **Hybrid CNN-LSTM** | Spectrogram split into 16 time slices | Both: a shared CNN reads each slice, then an LSTM reads them in order |

Full layer-by-layer designs, diagrams and the training plan are in **[docs/architecture.md](docs/architecture.md)**.

**Dataset:** [ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge): 920 recordings from 126 patients, recorded with several stethoscope types.

**Pipeline:** resample to 22,050 Hz, band-pass filter (100–2,000 Hz), normalise loudness, fix the length, then extract mel spectrograms, MFCCs and spectral features. Class imbalance is handled with class weights and audio augmentation.

## The app

A Streamlit interface lets you upload a recording (WAV, MP3, FLAC, OGG or M4A), listen to it, view its waveform and spectrogram (mel, log-power STFT or chromagram), choose a model and see the probability for each of the eight ICBHI diagnosis classes.

| CNN | LSTM | Hybrid CNN-LSTM |
|---|---|---|
| ![CNN](docs/images/app-cnn.png) | ![LSTM](docs/images/app-lstm.png) | ![Hybrid](docs/images/app-hybrid.png) |

## What's in this repository

```
├── src/
│   ├── audio_utils.py      # load audio, band-pass filter, normalise, trim silence, augment, validate
│   ├── features.py         # MFCC and spectral features, mel spectrograms (CNN input), MFCC sequences (LSTM input)
│   └── visualizations.py   # interactive waveform, spectrogram, confusion-matrix and training-curve charts
├── examples/
│   └── analyse_audio.py    # analyse one recording from the command line
├── docs/
│   ├── architecture.md     # model designs and training plan
│   └── images/             # app screenshots
└── requirements.txt
```

### Try the audio pipeline

```bash
git clone https://github.com/Shravaanii/respiratory-disease-classification-lung-sounds.git
cd respiratory-disease-classification-lung-sounds
pip install -r requirements.txt
python examples/analyse_audio.py path/to/recording.wav
```

It checks the recording, prints its main acoustic features, shows the shapes of the CNN and LSTM inputs, and saves an interactive waveform and mel spectrogram as HTML files.

## Project status

This was a final-year group project. **The trained model weights and the training code were not kept**, so this repository contains the audio-processing and feature-extraction code, the model designs and screenshots of the app. No accuracy figures are claimed here, because they can't be reproduced from what's in this repository.

## Related patent

This project explored the deep-learning classification approach behind an Indian patent application led by the project guide:

| | |
|---|---|
| **Title** | Real-Time IoT-Based Deep Learning System for Automated Respiratory Disease Diagnosis from Lung Sounds |
| **Field** | Biomedical Engineering |
| **Inventors** | Dr. Venkat Patil, Shravani Chavan, Sneha Rathod, Vaidehi Jadhav |
| **Status** | Application filed with the Indian Patent Office |

The patent covers a real-time IoT system for lung-sound diagnosis. This repository covers the student project on the classification models.

## Built with

- **Python** for all audio processing and modelling
- **TensorFlow / Keras** for the CNN, LSTM and CNN-LSTM models
- **Librosa, SciPy, NumPy** for audio loading, filtering and feature extraction
- **scikit-learn** for scaling, data splits and evaluation metrics
- **Plotly** for interactive charts
- **Streamlit** for the web app
- **Google Colab (NVIDIA T4 GPU)** for training

## Team

**Shravani Chavan**, Sneha Rathod and Vaidehi Jadhav, guided by **Dr. Venkat Patil**, Department of CSE (AI & ML), Smt. Indira Gandhi College of Engineering, Navi Mumbai.

---

*This is a research and learning project, not a medical device. It must not be used to diagnose anyone.*
