# drone-detection

Acoustic drone detection and classification. Given a long audio recording, the system finds the time segments where a drone is audible and identifies what type of drone it is.

## Pipeline

```
long audio recording
        │
        ▼
┌──────────────────────┐
│    Preprocessing     │  resample, convert to mono, split into fixed-length windows,
│                      │  extract features (e.g. mel spectrogram / MFCC), normalize
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│ Stage 1: Detector    │  binary model: is there a drone in this window?
└──────────┬───────────┘
           │ positive windows only
           ▼
┌──────────────────────┐
│ Stage 2: Classifier  │  multi-class model: which drone type is it?
└──────────┬───────────┘
           ▼
timeline of detections: [start, end, drone type, confidence]
```

Splitting the task into two stages means the classifier only needs to learn the differences between drone types, while the detector handles the much more common "no drone" case. Each model can be trained, tuned and evaluated on its own.

## Repository structure

```
drone-detection/
├── data/                       # All audio data (contents not tracked by git)
│   ├── raw/                    #   original, unmodified audio
│   │   ├── detection/          #     training data for stage 1
│   │   │   ├── drone/          #       recordings containing any drone
│   │   │   └── no_drone/       #       background noise, other sounds
│   │   └── classification/     #     training data for stage 2, one subfolder per drone type
│   ├── processed/              #   extracted features produced by preprocessing
│   ├── splits/                 #   train / validation / test file lists
│   └── inference/              #   long recordings to run the full pipeline on
│
├── models/                     # Trained model weights (not tracked by git)
│   ├── detector/
│   └── classifier/
│
├── notebooks/                  # Experiments and model training (see below)
│
├── scripts/                    # One-off helper scripts
│   └── download_dads.py        #   downloads the DADS dataset into data/raw/detection/
│
├── src/drone_detection/        # Code shared between notebooks and the final pipeline
│   ├── preprocessing/
│   │   ├── loading.py          #   reading and resampling audio
│   │   ├── segmentation.py     #   splitting recordings into windows
│   │   └── features.py         #   feature extraction and normalization
│   └── pipeline.py             #   loads both trained models and runs the full pipeline on a recording
│
├── tests/                      # Unit tests
├── results/                    # Metrics, plots, confusion matrices, pipeline outputs
└── pyproject.toml
```

### Notebooks vs `src/`

Training and experimentation happen in `notebooks/`; hyperparameters live in the notebooks themselves. Trained models are saved to `models/detector/` and `models/classifier/`.

Anything that must behave identically during training and inference, mainly preprocessing, lives in `src/drone_detection/` and is imported by both the notebooks and `pipeline.py`. Preprocessing should never be copy-pasted into a notebook: if training and inference diverge even slightly (different sample rate, window length, normalization), the models will receive inputs unlike the ones they were trained on.

Suggested notebooks:

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | listen to samples, plot spectrograms, check class balance |
| `02_preprocessing.ipynb` | run preprocessing on `data/raw`, save to `data/processed`, create `data/splits` |
| `03_train_detector.ipynb` | train and evaluate stage 1, save to `models/detector/` |
| `04_train_classifier.ipynb` | train and evaluate stage 2, save to `models/classifier/` |
| `05_pipeline_demo.ipynb` | run the full pipeline on recordings from `data/inference` |

## Data

Audio files are not stored in git; only the folder structure is kept (via `.gitkeep` files). `.gitignore` excludes everything under `data/` except those `.gitkeep` files, so downloaded audio is never committed.

- **Detector data** goes into `data/raw/detection/drone/` and `data/raw/detection/no_drone/`. The `no_drone` set should cover the sounds the model will hear in practice: wind, traffic, birds, speech, silence.
  - Source: [DADS (Drone Audio Detection Samples)](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples), MIT license. 163,591 drone clips (27 h, avg. 0.6 s) and 16,729 no-drone clips (34 h, avg. 7.3 s); 16 kHz, 16-bit, mono WAV. Note the clip-count imbalance is the reverse of the duration imbalance.
  - Download it with the script below.
- **Classifier data** goes into `data/raw/classification/<drone_type>/`, one folder per class. The folder name is the label.
- **Recordings to analyse** go into `data/inference/`.

### Downloading DADS

```bash
uv run scripts/download_dads.py
```

The script declares its own dependencies (`huggingface_hub`, `pyarrow`, `tqdm`) inline, so `uv run` installs them automatically. It downloads the dataset's 39 Parquet shards (~6.8 GB in total) one at a time, writes each clip out as a WAV file and then deletes the shard:

```
data/raw/detection/drone/dads_<shard>_<row>.wav      # label 1
data/raw/detection/no_drone/dads_<shard>_<row>.wav   # label 0
```

The extracted WAVs need roughly 38 GB of disk space. Finished shards are recorded in `data/raw/detection/.hf_download/`, so if the download is interrupted, re-running the command resumes from the first unfinished shard.

Options:

| Flag | Effect |
|---|---|
| `--max-shards N` | only process the first N shards, useful for a quick test (one shard is ~170 MB) |
| `--keep-parquet` | keep the Parquet shards in `data/raw/detection/.hf_download/` instead of deleting them |
| `--out-dir PATH` | extract somewhere other than `data/raw/detection/` |

## Setup

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
```

## Usage

1. Put the data into `data/raw/` as described above (`uv run scripts/download_dads.py` for the detector data).
2. Run the notebooks in order to preprocess the data and train both models.
3. Run the full pipeline on a long recording:

```bash
uv run python -m drone_detection.pipeline data/inference/<recording>.wav
```

## Evaluation

- **Detector:** precision, recall, F1, ROC-AUC. Recall matters most here, because a drone missed in stage 1 never reaches the classifier.
- **Classifier:** accuracy, per-class F1, confusion matrix.
- **Full pipeline:** event-level metrics on long recordings (were drone segments found, with correct timing and type).

## Status

Repository skeleton only; the implementation is still to be done.
