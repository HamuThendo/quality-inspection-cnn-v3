# Product quality inspection with a CNN

This project classifies photos of manufactured parts as **good** or **defective**, shows which region influenced the decision, and serves the result through a REST API and a web dashboard. A trained model is included.

The model was trained and tested on real factory photos of magnetic tiles. It is a working, measured prototype. **It is not ready to inspect products unattended: it missed about one defect in five on the test tiles.**

![Grad-CAM examples from the test set](reports/gradcam_examples.png)

## Results

Measured on 265 photos of 45 tiles that were never used in training or tuning:

| Metric | Test result | 95% interval |
|---|---|---|
| Defects caught (recall) | 80.4% | 62.7% to 95.2% |
| Defects wrongly passed (false acceptance) | 19.6% | 4.8% to 37.3% |
| Good products wrongly rejected (false rejection) | 11.9% | 5.1% to 20.6% |
| ROC-AUC | 0.922 | 0.819 to 0.987 |

The intervals are wide because 45 tiles is a small test set. All metrics, results per defect type and every individual prediction are in [`reports/`](reports/evaluation_summary.md).

Two points matter when reading these numbers:

- **The rejection limit did not transfer perfectly.** It was set to catch 95% of defects on the validation tiles and caught 80% on the test tiles. With so few defective tiles, a limit chosen on one group fits another only roughly.
- **The result depends on the training run.** The same recipe was trained with three random seeds. The seed with the best validation score was chosen before any test result was seen, and it was kept even though the others caught more defects on the test tiles.

| Seed | Validation ROC-AUC | Test ROC-AUC | Test recall | Test false rejection |
|---|---|---|---|---|
| **2 (included)** | **0.961** | **0.922** | **80.4%** | **11.9%** |
| 1 | 0.950 | 0.933 | 89.7% | 22.0% |
| 42 | 0.936 | 0.920 | 90.7% | 31.0% |

## Quick start

You need Python 3.13. The included model works straight away, with no training.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --port 8000
```

Open http://localhost:8000/dashboard/ for the dashboard or http://localhost:8000/docs for the interactive API documentation.

With Docker: `docker compose up --build`.

![Dashboard showing a cracked tile rejected](reports/dashboard.png)

## How it works

```
photo -> decode and check -> resize to 320x320 -> MobileNetV2 -> score per 16 px patch
      -> mean of the 4 most suspicious patches -> PASS / FAIL
```

**Why patches?** A hairline crack covers a tiny part of the photo. The usual approach pools the whole photo into one vector, and the crack gets lost. On the validation tiles that approach levelled off near 0.80 ROC-AUC, while the patch version reached 0.94 to 0.96.

**Training** has two phases: first only the new head, then the later MobileNetV2 blocks as well, with batch normalisation kept frozen. The dataset's defect masks teach the network where each defect is. A random crop that no longer shows the defect is labelled good, so the network cannot simply memorise which tile is the bad one.

**Preprocessing** to the -1 to 1 range that MobileNetV2 expects is a layer inside the saved model. Training and the API therefore cannot drift apart.

**Splitting** is done by tile. Each tile was photographed about six times, so a random split would put the same tile in training and test. The dataset has no tile numbers, so they are inferred from frame numbers and image similarity. This inference could contain mistakes.

### Grad-CAM

The heatmap shows what raised the defect score. It explains the model and does not prove that a defect is there. As a check, the hottest point was compared with the labelled damage for 77 caught defects. It was on the defect in 65% of them, against 6% for a random point. In the other 35% the heatmap points elsewhere, so do not use it to locate defects.

## Decisions the system makes

| Status | Meaning |
|---|---|
| `PASS` | The defect score is below the rejection limit |
| `FAIL` | The defect score is at or above the limit |
| `REVIEW` | The photo is in colour, blank or tiny, so it cannot be compared with the training data |
| `ERROR` | One file in a batch could not be read |
| `DEMO` | Demo mode: no model ran, and no score is shown |

Without a trained model the API answers HTTP 503. It never invents a result.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service state; 503 when the model is missing or damaged |
| `GET /model/info` | Model version, rejection limit and test results |
| `POST /predict` | Inspect one image (`file`) |
| `POST /predict/gradcam` | Inspect one image and return heatmap images |
| `POST /predict/batch` | Inspect up to 32 images (`files`) |
| `POST /predict/batch-csv` | Inspect images listed in a CSV (`manifest` and `files`) |
| `GET /metrics` | Prometheus metrics |

```bash
curl -F "file=@tile.jpg" http://localhost:8000/predict
curl -F "manifest=@list.csv" -F "files=@a.jpg" -F "files=@b.jpg" \
     http://localhost:8000/predict/batch-csv
```

The CSV needs a `filename` column that matches the uploaded images. Other columns are carried into the result.

Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `QI_MODE` | `model` | `demo` shows the interface without a model |
| `QI_MODEL_DIR` | `saved_model` | Folder with the model and its metadata |
| `QI_ALLOWED_ORIGINS` | none | Other websites allowed to call the API |
| `QI_MAX_UPLOAD_MB` | `10` | Limit per image |
| `QI_MAX_PIXELS` | `40000000` | Limit on image dimensions |
| `QI_MAX_BATCH` | `32` | Images per request |

### Security

Covered: upload size is enforced while reading, image type is decided by content and not by name, decompression bombs are refused from the header, the server never opens a path named in a CSV, spreadsheet formulas in CSV output are neutralised, cross-origin access is off by default, internal errors are not shown to the client, and the container runs without root rights.

**Not covered:** there is no login, HTTPS or rate limiting. Put the service behind a reverse proxy that provides them, and set a request size limit there too, before anyone outside your machine can reach it.

## Reproduce the training

```bash
git clone --depth 1 https://github.com/abin24/Magnetic-tile-defect-datasets. raw/magnetic-tile
python -m scripts.prepare_data --source raw/magnetic-tile
python -m scripts.train            # about 10 minutes on two CPU cores
python -m scripts.evaluate         # writes reports/
```

Training downloads the ImageNet weights once. If that is blocked, pass a local file with `--weights file.h5`. Results can differ slightly on other hardware.

To try the pipeline without real photos, run `python -m scripts.generate_demo_data` and add `--data data_demo --output model_demo` to the training command. Scores from synthetic images say nothing about real products.

### Use your own product

Place photos in `data/{train,validation,test}/{good,defective}/`, then train and evaluate.

- Keep all photos of one physical item in the same split.
- Aim for at least 100 separate defective items. The number of items matters more than the number of photos.
- If you can, mark the damage in black and white masks saved as `data/masks/<photo name>.png`. Without masks, training still runs but has less to learn from.
- Add `data/manifest.csv` with the columns `file`, `split`, `class`, `defect_type` and `tile_id` to get intervals per item.

## Project structure

```
api/          FastAPI service: routes, settings, response schemas
model/        network, preprocessing, dataset checks, Grad-CAM, metrics, inference
scripts/      prepare_data, train, evaluate, generate_demo_data
dashboard/    web interface, served by the API
saved_model/  trained model, its metadata and training history
reports/      test results and figures
notebooks/    executed walkthrough
tests/        automated tests
```

## What has been verified

| Item | State |
|---|---|
| Automated tests and code style checks | Run and passing. `pip install -r requirements-dev.txt`, then `pytest` and `ruff check .` |
| Training and evaluation on real photos | Run. Results above |
| Dashboard | Checked in Chrome with the real model |
| Notebook | Executed from start to end |
| Docker image and GitHub Actions workflow | Written but **not yet run** |
| Use on a production line | Not tested |

## Limitations

- It knows one product, magnetic tiles, photographed in one setup. Other products need their own training data.
- A greyscale photo of something else can still receive `PASS`. The `REVIEW` check only catches obvious cases.
- Scores are not calibrated probabilities. A score of 90% does not mean a 90% chance of a defect.
- The test set holds only 2 to 5 tiles per defect type, so the results per type are rough.
- The model design was chosen by comparing several variants on the validation tiles, so validation scores are optimistic. Use the test scores.

**What would help most:** more defective tiles, then combining the several exposures of each tile into one decision.

## References and licence

- Huang, Y., Qiu, C., Yuan, K. (2020). Surface defect saliency of magnetic tile. *The Visual Computer*, 36, 85-96. [Dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.)
- Sandler, M. et al. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. CVPR.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks. ICCV.

The code is under the [MIT licence](LICENSE). The dataset is not included. Its authors welcome its use and ask for a citation but state no formal licence, so ask them before any commercial use, including use of the model trained on it.
