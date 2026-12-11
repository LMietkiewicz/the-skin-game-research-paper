# The Skin Game

Code and run artifacts for the paper "The Skin Game: Redefining Standards for AI Dermatology Model Comparison".

The experiment fine-tunes DINOv2-Large on two dermoscopic datasets, HAM10000 and BCN20000, harmonised to six
shared classes (akiec, bcc, bkl, df, mel, nv), and scores every model on its own held-out data and on the other
dataset's held-out data. All splits are lesion-grouped, the test holdout is carved before anything else, and
results are reported over all five folds.

| Train → test | Macro-F1 (mean ± SD over 5 folds) |
|---|---|
| HAM10000 → HAM10000 | 0.534 ± 0.034 |
| BCN20000 → BCN20000 | 0.432 ± 0.025 |
| HAM10000 → BCN20000 | 0.228 ± 0.023 |
| BCN20000 → HAM10000 | 0.288 ± 0.037 |

## Repository

```
run_experiment.py        entry point: splits, training, configuration selection, 2x2 test grid, Grad-CAM
project_modules/         data loading, splitting, training, metrics, evaluation, XAI
dataset_check.ipynb      data-integrity checks on both datasets
xai_supplement/          corrected XAI run and the checks behind it (see below)
results/run_20260716_174402_602624/   the run every number in the paper comes from
requirements.txt
```

The run directory holds `config.json` (protocol, training arguments, split sizes, software and hardware
versions, written before training starts), `data/{dataset}/splits.pt` (holdout and fold indices),
per-fold metrics, the configuration selection, `test/grid.json` (the 2x2 grid), the confusion matrices,
the original Grad-CAM figures in `xai/`, and the run log. Model weights are not stored in the repository.

## Setup

Install `torch` and `torchvision` for your CUDA version first, then `pip install -r requirements.txt`.
The exact versions used are recorded in the run's `config.json` (Python 3.11, torch 2.11, transformers 5.13,
grad-cam 1.5.5). The run was made on one NVIDIA RTX 5090.

## Data

The datasets are not redistributed. Download them and unpack into `data/`:

```
data/HAM10000/HAM10000_metadata.csv   + the .jpg images in the same folder
data/BCN20000/metadata.csv            + the .jpg images in the same folder
```

Classes outside the shared six (for example HAM10000's `vasc`) are dropped at load time.

## Running

```
python run_experiment.py
```

runs the whole study from the project root: splitting, training both configurations on every fold,
selecting a configuration on validation data, scoring the 2x2 grid, and drawing the Grad-CAM figures.
Outputs go to a new `results/run_<timestamp>/` directory.

## Warning: Grad-CAM in the pipeline

The pipeline's XAI step uses Grad-CAM only, scored with ROAD on class probability. On the models of this
run that combination is unreliable, so the figures in `results/.../xai/` should not be read on their own:

- Many Grad-CAM maps are empty (42 of 120, almost all from the BCN20000-trained model), because the values at
  the recommended layer are negative everywhere and the method's ReLU removes them.
- ROAD on probability reads about 0 for any map when the model is very confident, good or bad.

`xai_supplement/` contains the corrected run on the same 80 samples and checkpoints:

- `01_run.ipynb`: Grad-CAM next to two removal-based maps (leave-one-out and Shapley values over image
  patches), all scored with ROAD on log-odds. Writes `figures/` and `attributions.json`.
- `02_negative_activations.ipynb`: shows why the empty Grad-CAM maps are empty. Writes `raw_cam.json`.
- `03_road.ipynb`: shows why ROAD is scored on log-odds. Reads `attributions.json`, so run `01` first.

Every map explains the model's confidence in a class, not whether the prediction is correct. We recommend
using more than one explanation method and checking what they report against each other.

## Citing

```bibtex
@ARTICLE{Mietkiewicz2025-av,
  title         = "The skin game: Revolutionizing standards for {AI} dermatology
                   model comparison",
  author        = "Miętkiewicz, Łukasz and Ciechanowski, Leon and Jemielniak,
                   Dariusz",
  journal       = "arXiv [eess.IV]",
  month         =  feb,
  year          =  2025,
  archivePrefix = "arXiv",
  primaryClass  = "eess.IV"
}
```

## License

CC BY-NC-SA 4.0, see `LICENSE.md`.
