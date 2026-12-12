# drone-detection

Acoustic drone detection and classification. Given a long audio recording, the system finds the time segments where a drone is audible and identifies what type of drone it is.

## Pipeline

```
long audio recording
        │
        ▼
┌──────────────────────┐
│    Preprocessing     │  clean, split into fixed-length windows, z-score normalize,
│                      │  extract features (log-mel spectrogram / MFCC)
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

## Getting started

### Cloning the repository

To get the project files you need to download the repository you can do that by running these comands in the terminal in the location where you want the files to go. You might need to download git and login into github on the terminal too but I'm hoping AI can help with that if needed :D

```bash
git clone https://github.com/EdvinasKucys/drone-detection.git
cd drone-detection
```

### Installing dependencies

The project uses [uv](https://docs.astral.sh/uv/) for dependency management. Install it once if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, inside the repository:

```bash
uv sync

uv pip install ipykernel

uv run python -m ipykernel install --user --name=drone-detection --display-name="Python (drone-detection)"
```

This creates a `.venv` folder with every dependency. In a notebook, select the `.venv` kernel to use it.

### Updating to the latest version

```bash
git pull
uv sync
```

`uv sync` picks up any dependencies that were added since your last update. Your downloaded and processed data is not affected, because `data/` is not tracked by git.

### Uploading your changes

To upload changes that you have made to the file run:

```bash
git add .
git commit -m "<What you've done>"
git push
```

## Data

Audio is not stored in git; only the folder structure is (via `.gitkeep` files). `.gitignore` excludes everything else under `data/`, so downloaded and generated files are never committed.

- **Detector data** goes into `data/raw/detection/drone/` and `data/raw/detection/no_drone/`. Source: [DADS (Drone Audio Detection Samples)](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples), MIT license, 163,591 drone clips (27 h) and 16,729 no-drone clips (34 h), 16 kHz mono WAV.
- **Classifier data** goes into `data/raw/classification/<drone_type>/`, one folder per class. The folder name is the label.
- **Recordings to analyse** go into `data/inference/`.

### Downloading the data

```bash
uv run scripts/download_dads.py
```

Downloads the dataset (~6.8 GB) from Hugging Face and writes every clip as a WAV file into `data/raw/detection/drone/` or `data/raw/detection/no_drone/`, about 6.7 GB in total. If the download is interrupted, run the command again and it resumes where it stopped.

| Flag | Effect |
|---|---|
| `--max-shards N` | only download the first N of the 39 parts (~170 MB each), for a quick test |
| `--keep-parquet` | keep the downloaded Parquet files instead of deleting them after extraction |
| `--out-dir PATH` | extract somewhere other than `data/raw/detection/` |

### Adding aerial hard negatives (AeroSonicDB & MAD)

To help the detector distinguish drones from helicopters and aircraft, you can ingest flying-vehicle clips from [AeroSonicDB](https://www.kaggle.com/datasets/gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb/data) and [MAD](https://www.kaggle.com/datasets/junewookim/mad-dataset-military-audio-dataset/data) into `data/raw/detection/no_drone/aerial/` (filtered, trimmed, and resampled to 16 kHz mono WAV to match DADS):

```bash
# From locally downloaded folders or .zip archives:
uv run scripts/ingest_aerial_negatives.py \
    --aerosonic-dir ~/Downloads/aerosonicdb \
    --mad-dir ~/Downloads/mad-dataset

# Or auto-download (AeroSonicDB from Zenodo without login + MAD from Kaggle):
uv run scripts/ingest_aerial_negatives.py --download-all
```

Pass `force=True` on your first `prepare_data()` call after adding raw files, and use `source_weights` so subsampling keeps a chosen share of aerial vehicles inside `no_drone`:

```python
data = prepare_data(
    feature=["logmel", "mfcc"],
    window_s=1.0,
    short="drop",
    dataset_size=10_000,
    source_weights={"no_drone": {"aerial": 0.5, "*": 0.5}},
    force=True,  # first run after adding raw files
)
```

## Preparing the data for training

One call in a notebook runs the whole preprocessing and returns train / validation / test datasets:

```python
from drone_detection import prepare_data

data = prepare_data(feature="logmel", window_s=1.0, short="pad", train=0.7, val=0.15, test=0.15)

x, y = data.train[0]                                   # one segment and its label; also data.val, data.test
X_train, y_train = data.train.to_arrays()              # whole split in memory, e.g. for scikit-learn

mfcc_train, mfcc_val, mfcc_test = data.load("mfcc")    # the same segments as MFCCs
wave_train, wave_val, wave_test = data.load("zscore")  # ... or as normalized waveforms
```

For multi-branch models, pass a list of features. Every item then holds all of them for the same segment:

```python
data = prepare_data(feature=["logmel", "mfcc"])           # or ["logmel", "mfcc", "zscore"]

xs, y = data.train[0]                                      # xs = {"logmel": (64, 101) array, "mfcc": (20, 101) array}
loader = torch.utils.data.DataLoader(data.train, batch_size=256, shuffle=True)
xs, y = next(iter(loader))                                 # xs = {"logmel": (256, 64, 101) tensor, "mfcc": (256, 20, 101) tensor}
```

What it does, in order:

1. **Cleaning:** drops recordings that are unreadable, empty (silent), shorter than `min_duration_s`, or exact duplicates. If identical audio appears under two labels, every copy is dropped.
2. **Segmentation, normalization & features (streamed):** cuts each recording into windows of `window_s` seconds, z-score normalizes each window in memory, and writes only the requested feature(s) to disk (as `float16` by default, so no intermediate `segments.npy` or unused waveform arrays take up space). On DADS with 1 s windows, `["logmel", "mfcc"]` takes ~5.1 GB on disk (~3.9 GB for `logmel` alone).
3. **Split:** divides the windows into train / validation / test (stored as lightweight index CSVs). All windows from one recording go to the same split, so the test set never contains part of a recording the model was trained on.

Every step remembers the settings it ran with, so calling `prepare_data()` again with the same settings takes a few seconds, and changing a setting only redoes the steps it affects.

### Arguments

All arguments are optional.

| Argument | Default | Meaning |
|---|---|---|
| `feature` | `"logmel"` | Model input that `data.train` / `data.val` / `data.test` hold: `"logmel"` (log-mel spectrogram, shape `(64, 101)` per 1 s window), `"mfcc"` (MFCCs, `(20, 101)`), `"zscore"` (the normalized waveform, `(16000,)`), or a list of these for multi-branch models. Only the requested feature(s) are written to disk; calling `data.load(...)` computes any other feature on demand. |
| `raw_dir` | `data/raw/detection` | Folder with the audio, one subfolder per label. The subfolder name is the label. |
| `min_duration_s` | `0.5` | Recordings shorter than this many seconds are removed during cleaning. |
| `window_s` | `1.0` | Length of each segment in seconds. Every model input covers this much audio. |
| `hop_s` | `None` | Time between the starts of consecutive segments. `None` means equal to `window_s`, i.e. no overlap; e.g. `0.5` with a 1 s window gives 50 % overlap and about twice as many segments. |
| `short` | `"pad"` | What to do with recordings shorter than `window_s`: `"pad"` fills the rest with silence, `"loop"` repeats the recording until the window is full, `"drop"` leaves them out. |
| `balance_padding` | `True` | When `short="pad"`, cuts long recordings of less-padded classes (such as `no_drone`) into variable-length intervals drawn from the most-padded class's `valid_samples` distribution and right-pads them to `window_s`, so models cannot use padding as a shortcut. |
| `min_std` | `1e-4` | Segments quieter than this (standard deviation on the \([-1, 1)\) audio scale) are set to all zeros instead of being normalized, so near-silence isn't amplified into loud noise. |
| `feature_config` | `FeatureConfig()` | Spectrogram settings: `n_fft=400` (25 ms frames), `hop_length=160` (10 ms between frames), `n_mels=64`, `n_mfcc=20`, `fmin=0`, `fmax=8000`. Change with e.g. `FeatureConfig(n_mels=128)`, imported from `drone_detection.preprocessing.features`. |
| `train`, `val`, `test` | `0.7`, `0.15`, `0.15` | Share of segments in each split. Must sum to 1. Applied to each label separately, so every split has the same drone / no-drone balance. |
| `dataset_size` | `None` | How many segments to keep across all splits: an `int` gives that exact number of observations, a `float` in `(0, 1]` gives that proportion of the dataset, and `None` uses all data. Classes are kept balanced in size within each split without any recording crossing splits. |
| `source_weights` | `None` | Optional per-label source mix, e.g. `{"no_drone": {"aerial": 0.5, "*": 0.5}}` (or fine-grained prefixes like `"aerial/mad_helicopter"`). Stratifies recording splits by source prefix and allocates subsampled segments according to those weights when `dataset_size` is set (`"*"` matches remaining files; weight `0` excludes a source). |
| `seed` | `42` | Random seed for the split (and subsampling when `dataset_size` is set). The same seed always gives the same split. |
| `standardize` | `True` | Scales each log-mel / MFCC frequency band to mean 0 and standard deviation 1, using statistics from the training split only. No effect on `"zscore"`. |
| `dtype` | `"float16"` | On-disk precision for feature arrays: `"float16"` (default, halves disk space) or `"float32"`. Datasets always return `float32` batches. |
| `workers` | all CPU cores | Number of processes used for cleaning. |
| `force` | `False` | Recompute every step, even if its output is up to date. |
| `verbose` | `True` | Print progress and a summary of the split sizes. |

### What you get back

- `data.train`, `data.val`, `data.test`: datasets of the chosen `feature`. `data.train[i]` returns `(x, y)` read from disk on demand, or `({feature: x, ...}, y)` when `feature` is a list; `len(data.train)` is the number of segments; `to_arrays()` loads the whole split into memory (train is about 5.4 GB for `logmel`, 1.7 GB for `mfcc`, 13 GB for `zscore`). They work directly with a PyTorch `DataLoader`, which reads each batch from disk in one go.
- `data.load(feature)`: `(train, val, test)` for another feature or list of features, with the same segments in the same order. If that feature is not on disk yet, it is computed on demand.
- `data.label_map`: `{"no_drone": 0, "drone": 1}`, so drone is the positive class.
- `data.summary()`: input shape, labels and split sizes.

### Things to keep in mind

- **Padding bias with 1 s windows:** 99 % of DADS drone clips are 0.5 s long, while most no-drone clips are several seconds. Without balancing (`balance_padding=False`), 91 % of 1 s drone segments are padded while almost no no-drone segments are, so a model can learn to spot the padding instead of the drone. With `balance_padding=True` (the default when `short="pad"`), long clips in less-padded classes are cut into variable-length chunks matching the most-padded class's `valid_samples` distribution and padded in the same way. Using `window_s=0.5` also avoids padding altogether.
- **Optimistic test scores on DADS:** the split keeps each DADS file in one split, but many drone files were probably cut from the same longer flights, and DADS doesn't say which. Test on recordings from other sources too.

## Example model

`notebooks/01_dual_branch_cnn_example.ipynb` trains a small drone detector end to end: `prepare_data(feature=["logmel", "mfcc"])`, a dual-branch CNN, three training epochs, test metrics and saving to `models/detector/dual_branch_cnn.pt`. It takes about 2.5 minutes on an Apple M5 Pro GPU.

The model is `MultiBranchCNN` in `src/drone_detection/models.py`. Each feature gets its own small CNN branch (2-D for `logmel` / `mfcc`, 1-D for `zscore`); the branch outputs are concatenated and classified together:

```python
from drone_detection.models import MultiBranchCNN

model = MultiBranchCNN(features=["logmel", "mfcc"])              # dual branch, one output for drone / no drone
model = MultiBranchCNN(features=["logmel", "mfcc", "zscore"])    # triple branch
model = MultiBranchCNN(features=["logmel", "mfcc"], n_outputs=5) # e.g. stage 2 with 5 drone types
logits = model(xs)                                               # xs: the dict from a DataLoader batch
```

Results of the notebook with the default 1 s padded segments (test split):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.993 | 0.991 | 0.997 | 0.994 | 0.9997 |

These numbers are flattered by the padding bias described above: the model gets 99.99 % of padded drone segments right but only 97.0 % of unpadded ones, and calls 14 % of the few padded no-drone segments "drone". Train with `window_s=0.5` for a fairer picture.

## Usage

1. Download the data: `uv run scripts/download_dads.py`.
2. In a notebook, call `data = prepare_data(...)` and train on `data.train` / `data.val`, evaluating on `data.test` at the end (see the example notebook). Save trained models to `models/detector/` and `models/classifier/`.
3. Run the full pipeline on a long recording:

```bash
uv run python -m drone_detection.pipeline data/inference/<recording>.wav
```

## Evaluation

- **Detector:** precision, recall, F1, ROC-AUC. Recall matters most here, because a drone missed in stage 1 never reaches the classifier.
- **Classifier:** accuracy, per-class F1, confusion matrix.
- **Full pipeline:** event-level metrics on long recordings (were drone segments found, with correct timing and type).

## Status

Data download, preprocessing (`prepare_data()`) and an example detector (`MultiBranchCNN`) are implemented. `pipeline.py` (inference on long recordings) and the classifier data are still to be done.
