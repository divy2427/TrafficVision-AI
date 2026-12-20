# TrafficVision AI

**Local traffic video and image review with YOLO vehicle detection and a trained motorcycle helmet detector.** Upload footage, inspect annotated evidence frames, and review possible violations with Uttar Pradesh fine references.

> Automated detections and penalty references are suggestions for human review. This prototype does not establish an offence, impose a fine, or issue an official challan.

## Project overview

TrafficVision AI is a browser-based local application for reviewing traffic footage. It detects cars, motorcycles, buses, and trucks, and can flag possible helmet violations. Optional checks include seat belts, handheld device use, motorcycle passenger count, travel direction, and speed when the video setup is calibrated.

```text
Photo or video
      |
      v
Vehicle detection
      |
      v
Helmet and optional safety checks
      |
      v
Annotated evidence frames
      |
      v
Human review
      |
      v
Possible rule and penalty reference
```

## Features

- Upload photos or videos in a local browser.
- Detect cars, motorcycles, buses, and trucks with YOLOv8.
- Detect possible missing helmets using the included trained checkpoint.
- Sample video frames at a configurable interval.
- Review annotated evidence images with possible UP penalty references.
- Optionally check direction, motorcycle passenger count, handheld devices, and seat belts.
- Calibrate a fixed-camera speed check with two measured road markers.
- Return results as JSON through the local API.
- Run locally at `127.0.0.1`; footage stays on the computer.

## Model and classes

The included `models/edgevision-full.pt` checkpoint uses these classes:

| Class ID | Class | Use in the app |
| ---: | --- | --- |
| 0 | `BikeWithRider` | Motorcycle and rider context |
| 1 | `NoHelmet` | Possible helmet violation |
| 2 | `Helmet` | Helmet detection class |

The app flags detections of `NoHelmet`. Output should be reviewed frame by frame; distance, occlusion, image quality, camera angle, and unusual helmets can affect results.

## Evaluation

### Important: graphs are from the earlier checkpoint

The final bundled checkpoint was trained cumulatively on **10,858 images**: the EdgeVision checkpoint trained on 2,392 images, followed by one training pass over all 8,466 Roboflow images at 256 px. That final pass included the Roboflow train, validation, and test splits. **There is no independent test score for the final checkpoint.**

The graphs and metrics below are from the *earlier* checkpoint, evaluated on the 855-image Roboflow test split before that split was included in the final training pass. They do not measure the final all-images checkpoint and should not be described as its accuracy.

### Earlier checkpoint metrics

| Class | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| --- | ---: | ---: | ---: | ---: |
| BikeWithRider | 0.723 | 0.631 | 0.615 | 0.183 |
| NoHelmet | 0.504 | 0.215 | 0.258 | 0.112 |
| Helmet | 0.376 | 0.614 | 0.440 | 0.156 |
| Overall | 0.534 | 0.487 | 0.438 | 0.150 |

### Evaluation charts

These chart files show the earlier checkpoint's results. They are linked here without embedding images in the README:

- [Precision–recall curve](docs/assets/test-pr-curve.png)
- [F1 score by confidence threshold](docs/assets/test-f1-curve.png)
- [Precision by confidence threshold](docs/assets/test-precision-curve.png)
- [Recall by confidence threshold](docs/assets/test-recall-curve.png)
- [Normalized confusion matrix](docs/assets/test-confusion-normalized.png)
- [Per-class precision and recall comparison](docs/assets/helmet-model-comparison.svg)

Metric details are in [`docs/helmet-test-metrics.json`](docs/helmet-test-metrics.json). The full evaluation notes, including limitations and training history, are in [`docs/model-evaluation.md`](docs/model-evaluation.md). To measure the current checkpoint fairly, evaluate it against a new independently labeled dataset that was not used for training or model selection.

## Run locally

### Windows

1. Install Python 3.10 or 3.11.
2. Download and extract this repository.
3. Double-click `run_windows.bat`.
4. On first run, allow the script to install Python packages and download optional models. Internet access is needed for setup.
5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### macOS or Linux

```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). Keep the terminal open while using the app; press `Ctrl+C` to stop it.

## API

The FastAPI service exposes:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web interface |
| `GET` | `/api/status` | Check vehicle model availability |
| `POST` | `/api/analyze` | Analyze an uploaded image or video |
| `GET` | `/api/report/{job_id}` | Retrieve a JSON analysis report |
| `GET` | `/api/frame/{filename}` | Retrieve an evidence image |

Each violation can include a `penalty_reference` with a possible amount, law section, and source. Amounts depend on the facts and current law; the app cannot determine legal guilt or issue a challan.

## Datasets used

The model training history combines two sources, for **10,858 unique images** in total:

| Dataset | Images | Classes / details |
| --- | ---: | --- |
| EdgeVision helmet dataset | 2,392 | `BikeWithRider`, `NoHelmet`, `Helmet`; 8,275 bounding-box annotations. The included base checkpoint had already been trained on this dataset. |
| Motorcycle Helmet and Number Plate Detection v2 (Roboflow) | 8,466 | `bike`, `helmet`, `no-helmet`, and `number-plate`; annotations are supplied in YOLOv8 format and include polygon labels. Number-plate labels were excluded from the helmet model. |
| **Combined source pool** | **10,858** | Three helmet-model classes after remapping. |

The Roboflow archive contains 5,921 training images, 1,690 validation images, and 855 test images. The final fine-tune used all three splits for one pass at 256 px. The split counts describe the archive; because validation and test images were included in that final pass, they are not held-out evaluation data for the bundled checkpoint.

The Roboflow labels were converted to bounding boxes and remapped to the model class order: `bike` → `BikeWithRider`, `no-helmet` → `NoHelmet`, and `helmet` → `Helmet`. The EdgeVision dataset reports an average image resolution of 1,154 × 1,411 pixels. Training images and annotations are not included in this repository.

## Training

Training images and labels are not included. If you have the Roboflow YOLOv8 archive and permission to use it, the preparation script remaps its annotations into the app's class order and creates a config for the full image pool:

```powershell
python scripts/prepare_helmet_dataset.py "path/to/helmet-dataset.zip"
python scripts/train_joint_helmet.py --data datasets/helmet-joint/all-data.yaml --epochs 30 --imgsz 640 --deploy
```

`all-data.yaml` uses all three Roboflow splits for training and validation. Its validation metrics are training-pool metrics and are **not** independent accuracy results. Use a separate held-out dataset for an unbiased evaluation. See [`docs/model-evaluation.md`](docs/model-evaluation.md) and [`scripts/evaluate_helmet_model.py`](scripts/evaluate_helmet_model.py).

## Possible Uttar Pradesh penalties

The evidence image and API report show a possible penalty reference for supported flags, including helmet (`₹1,000`), seat belt (`₹1,000`), handheld device (`₹1,000` first offence; `₹10,000` subsequent), and vehicle-class-dependent speeding amounts. Wrong-way movement is only a possible dangerous-driving review under section 184, not an automatic fine determination.

Sources and conditions are documented in [`docs/up-penalty-reference.md`](docs/up-penalty-reference.md), using the [UP Police Traffic Directorate schedule](https://www.uppolice.gov.in/article/en/about-us-traffic-directorate) and the [Motor Vehicles Act on India Code](https://www.indiacode.nic.in/bitstream/123456789/1798/1/eng.pdf). Verify the applicable rule, current notification, exemptions, vehicle class, and prior-offence status before relying on any amount.

## Project structure

```text
TrafficVision-AI/
├── app/
│   ├── main.py                  # FastAPI routes and analysis pipeline
│   ├── penalties.py             # Reviewer-facing fine references
│   ├── safety_checks.py         # Helmet and optional safety detectors
│   └── static/index.html        # Dark browser interface
├── docs/
│   ├── assets/                  # Evaluation graphs
│   ├── model-evaluation.md      # Metrics context and limitations
│   └── up-penalty-reference.md  # UP legal references
├── models/edgevision-full.pt    # Included trained helmet checkpoint
├── scripts/                    # Dataset prep, training, evaluation
├── requirements.txt
├── run_windows.bat
├── run_mac_linux.sh
└── README.md
```

## Data, privacy, and licensing

- Training datasets are not included. The Roboflow project identifies its dataset as [CC BY 4.0](https://universe.roboflow.com/traffic-bj3s2/helmet-and-number-plate-detection-for-motorbike-safety-iityz-lemuu/dataset/2). Verify dataset terms and attribution requirements before distributing weights or derivatives.
- Review the EdgeVision dataset and checkpoint terms before redistribution.
- Review Ultralytics licensing terms for your intended use.
- The app stores uploaded media under `uploads/` and generated evidence/reports under `results/`. Delete those folders when finished.
- The prototype binds to localhost by default. Avoid exposing it publicly without appropriate security and privacy controls.
- Automated flags may be wrong. Human review is required, and the prototype does not produce an official challan.
