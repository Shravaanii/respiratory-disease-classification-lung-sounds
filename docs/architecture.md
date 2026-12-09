# Model designs

Three deep-learning models were designed to answer one question: does a model that learns
**both** what a lung sound looks like (spectral patterns) **and** how it changes over a breath
(temporal patterns) classify respiratory disease better than a model that learns only one?

All three models share the same preprocessing.

## Preprocessing

```mermaid
flowchart LR
    A[Lung-sound recording<br/>WAV / MP3] --> B[Resample to 22,050 Hz<br/>mono]
    B --> C[Band-pass filter<br/>100 – 2,000 Hz]
    C --> D[Normalise loudness]
    D --> E[Cut or pad to<br/>fixed length]
    E --> F[Mel spectrogram<br/>128 × 128]
    E --> G[MFCC sequence<br/>128 steps × 40]
    F --> CNN[CNN]
    F --> HYB[CNN-LSTM]
    G --> LSTM[LSTM]
```

Settings: `n_fft = 1024`, `hop_length = 512`, `n_mels = 128`, `n_mfcc = 40`
(implemented in [`src/features.py`](../src/features.py)).

## Model A: CNN (spectral patterns)

Treats the mel spectrogram as an image. Wheezes show up as narrow horizontal bands and
crackles as short vertical bursts, the kind of local shapes convolution filters detect.

```mermaid
flowchart TB
    I[Mel spectrogram 128×128×1] --> C1[Conv2D 32, 3×3 · BatchNorm · ReLU · MaxPool 2×2]
    C1 --> C2[Conv2D 64, 3×3 · BatchNorm · ReLU · MaxPool 2×2]
    C2 --> C3[Conv2D 128, 3×3 · BatchNorm · ReLU · MaxPool 2×2]
    C3 --> F[Flatten]
    F --> D1[Dense 256 · ReLU · Dropout 0.4]
    D1 --> D2[Dense 128 · ReLU · Dropout 0.3]
    D2 --> O[Dense · Softmax, one output per class]
```

## Model B: LSTM (temporal patterns)

Reads the recording as a sequence of MFCC frames and remembers how the sound changes over
time, for example the long expiration typical of COPD.

```mermaid
flowchart TB
    I[MFCC sequence 128 × 40] --> L1[LSTM 128, return sequences]
    L1 --> D0[Dropout 0.3]
    D0 --> L2[LSTM 64]
    L2 --> D1[Dropout 0.3]
    D1 --> D2[Dense 64 · ReLU]
    D2 --> O[Dense · Softmax, one output per class]
```

## Model C: Hybrid CNN-LSTM (both)

Splits the spectrogram into 16 time slices. A shared CNN reads each slice, and an LSTM reads
the 16 results in order, so the model learns what patterns appear and how they evolve.

```mermaid
flowchart TB
    I[Mel spectrogram split into 16 slices<br/>16 × 128 × 8 × 1] --> T1[TimeDistributed Conv2D 32, 3×3 · BatchNorm · ReLU]
    T1 --> T2[TimeDistributed MaxPool 2×2]
    T2 --> T3[TimeDistributed Conv2D 64, 3×3 · BatchNorm · ReLU]
    T3 --> T4[TimeDistributed Flatten]
    T4 --> L1[LSTM 128, return sequences]
    L1 --> L2[LSTM 64]
    L2 --> D[Dense 64 · ReLU · Dropout 0.4]
    D --> O[Dense · Softmax, one output per class]
```

## Training plan

| Setting | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimiser | Adam, learning rate 0.001 |
| Loss | Categorical cross-entropy |
| Batch size | 32 |
| Max epochs | 50, with early stopping (patience 10) and learning-rate reduction on plateau |
| Class imbalance | Class weights plus audio augmentation (noise, pitch shift, time stretch, volume) |
| Evaluation | Accuracy, precision, recall, F1-score and confusion matrix per model |
| Hardware | Google Colab, NVIDIA Tesla T4 GPU |

## Classes

The app used the eight diagnosis labels of the ICBHI 2017 Respiratory Sound Database:
Asthma, Bronchiectasis, Bronchiolitis, COPD, Healthy, LRTI, Pneumonia and URTI.
Note that ICBHI is heavily imbalanced: most recordings are COPD, and some classes
(for example Asthma) have very few patients.
