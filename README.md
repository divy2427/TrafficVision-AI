# TrafficVision AI — local traffic evidence review

A local browser app for reviewing possible traffic violations in photos and videos. Helmet checks use the included EdgeVision YOLO checkpoint by default. Analysis results show evidence images for human review; an automatic flag is not proof of an offence.

## What works
- Browser photo and video upload (JPEG, PNG, WebP, BMP, MP4, MOV, AVI, MKV, WEBM; prototype cap 300 MB)
- Configurable frame sampling interval
- YOLOv8n detection for cars, motorcycles, buses, and trucks
- Annotated evidence images for flagged frames
- Helmet detections enabled by default for photos and videos
- Evidence images show a possible Uttar Pradesh penalty reference when a supported violation is flagged

The bundled `models/edgevision-full.pt` model has classes `BikeWithRider`, `NoHelmet`, and `Helmet`. The app flags `NoHelmet` boxes and enables this check by default. Its recorded validation metrics and limitations are in [docs/model-evaluation.md](docs/model-evaluation.md); these are early results, not a claim of production accuracy. Check its data sources and license before redistributing the weights.

Possible fine references are overlaid on evidence images and included in each API violation as `penalty_reference`. They use the Uttar Pradesh Traffic Directorate schedule and the Motor Vehicles Act. They are for reviewer guidance only: the software does not decide guilt, impose a fine, or issue a challan. Read [the penalty reference notes](docs/up-penalty-reference.md) before relying on a figure; jurisdiction, vehicle class, repeat history, exemptions and later notifications can change the result.

The two source datasets contain 10,858 images total. The EdgeVision base checkpoint had already been trained on its 2,392-image dataset. The final pass used all 8,466 Roboflow images, including the original validation and test splits. See the evaluation report: its test graphs apply to the earlier checkpoint and are not final-model accuracy.

Other experimental checks can flag excess motorcycle passengers, phone use, and missing seat belts. A seat-belt check needs close-up footage with one centered driver and a clear view of their chest and shoulders. Repeat flags may refer to the same rider in different frames.

The startup scripts download the pinned ONNX files used by the optional rider and seat-belt checks. Review each model's terms before redistributing it. Run `python download_safety_models.py` if you launch Uvicorn directly and need those files.
- Automatic direction inference for fixed-camera footage. At least three clear tracks must agree and account for at least 75% of the qualifying tracks. Vehicles moving against the inferred direction are flagged for review. Use the manual direction in Analysis settings when you know the allowed direction from road signs or lane markings.
- Possible speeding with timestamped evidence. Use a fixed-camera clip showing one lane, two visible road markers with a known distance along that lane, and the posted speed limit. Enter the screen positions as percentages from the left for vertical markers or from the top for horizontal markers. Timing assumes ordinary constant-frame-rate video, and the app only measures tracks observed crossing both markers at least 0.4 seconds apart.

## What is not implemented
This is an MVP, not a production enforcement system. It does **not** perform reliable number-plate localization/OCR, determine a legal violation, identify a registered owner, calculate official fines, or issue a challan. Those require jurisdiction-specific rules, validated models, secure integrations, and human/legal review. Do not treat model output as proof.

## Requirements
- Python 3.10 or 3.11 recommended
- 8 GB RAM recommended (16 GB is more comfortable)
- Internet for the first installation and initial YOLO model-weight download
- Windows, macOS, or Linux

## Run on Windows
1. Install Python 3.10/3.11 and ensure Python is on PATH.
2. Extract this ZIP.
3. Double-click `run_windows.bat`.
4. Wait for packages and the YOLO model weights to install/download.
5. Open http://127.0.0.1:8000 in your browser.

## Run on macOS / Linux
1. Install Python 3.10/3.11.
2. Extract the ZIP and open a terminal in the extracted folder.
3. Run `chmod +x run_mac_linux.sh && ./run_mac_linux.sh`.
4. Open http://127.0.0.1:8000 in your browser.

The first run can take several minutes. The EdgeVision helmet checkpoint is included in this repository. If it is missing or cannot load, check the terminal for the error; vehicle analysis may still start without helmet results.

## Evaluate the helmet model

The repository does not include training images or labels. With a Roboflow YOLOv8 zip, prepare its labels in the app's class order. To train on the full 10,858-image source pool, use the EdgeVision base checkpoint (2,392 images) plus all three Roboflow splits (8,466 images):

```powershell
python scripts/prepare_helmet_dataset.py "path/to/helmet-dataset.zip"
python scripts/train_joint_helmet.py --data datasets/helmet-joint/all-data.yaml --epochs 30 --imgsz 640 --deploy
```

CPU training can take a long time; use a CUDA-enabled PyTorch installation and GPU where available. The preparation script maps `bike`, `no-helmet`, and `helmet` to `BikeWithRider`, `NoHelmet`, and `Helmet`, drops number-plate labels, and writes `all-data.yaml` for the full pool. Its train and validation paths both include all Roboflow images, so validation metrics from this config are training-set metrics, not generalization evidence. Do not call them held-out accuracy; get a new independent labeled dataset for final evaluation.

## Privacy and safety
- This prototype binds only to `127.0.0.1` (your own computer); do not expose it publicly.
- Use only footage you have permission to process.
- Avoid uploading footage containing children or unrelated bystanders where possible.
- The app stores uploaded videos in `uploads/` and sampled frames/reports in `results/`. Delete these folders when finished.
- Review all outputs. A false positive is possible.

## Important model licensing note
The included Ultralytics package and YOLO model are subject to Ultralytics' licensing terms (commonly AGPL-3.0 for the open-source offering, with separate commercial licensing options). Review the current license before redistribution, private/closed-source deployment, or commercial use. This ZIP is intended for learning and a local prototype.

## Project layout
```
trafficvision_ai_prototype/
  app/
    main.py
    static/index.html
  uploads/       created automatically
  results/       created automatically
  requirements.txt
  run_windows.bat
  run_mac_linux.sh
  README.md
```

## Next development milestones
1. Add plate-region detection and OCR, with confidence scores and manual correction.
2. Add a reviewer workflow for classifying potential violations.
3. Store reviewed cases in a database with role-based access and audit logs.
4. Add a configurable fine reference table only after verifying current local law.
5. Add PDF evidence reports and secure retention/deletion controls.
