# TrafficVision AI — working local web prototype

A browser-based educational prototype that accepts a short traffic video, samples frames, runs YOLO vehicle detection, displays timestamped evidence frames, and exports a JSON report.

## What works
- Browser photo and video upload (JPEG, PNG, WebP, BMP, MP4, MOV, AVI, MKV, WEBM; prototype cap 300 MB)
- Configurable frame sampling interval
- YOLOv8n detection for cars, motorcycles, buses, and trucks
- Timestamped annotated evidence frames
- Downloadable JSON analysis report

The included checkpoint at `models/edgevision-full.pt` was fine-tuned on all 2,392 images in the
[EdgeVision Dataset](https://data.mendeley.com/datasets/j82bnw7gsr/1) by Gajjar et al.
(2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Photos use this model by default. For videos, enable **Use EdgeVision helmet model** in
**Analysis settings**. Review flags against the evidence, including possible false positives on pedestrians.
- Experimental helmet, excess motorcycle passenger and handheld-phone flags on sampled frames. Enable the separate seat-belt check for close-up footage with one centered driver and a clear view of their chest and shoulders. Repeat flags can refer to the same rider at different timestamps.

The startup scripts download the pinned ONNX files from the [helmet model](https://huggingface.co/2vhoc/helmet-detection-traffic), [motorcycle violation model](https://huggingface.co/jashwanthpeddisetty0712/violation-detection-yolov8), and [seat-belt classifier](https://huggingface.co/RISEF/yolov11s-seatbelt). Review each model's terms and limitations before distributing or deploying it. Run `python download_safety_models.py` if you launch Uvicorn directly and still need these files.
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

The first run can take several minutes. If YOLO cannot load, the web app still starts but will show zero detections and mark the detector unavailable. Check the terminal for the installation/model download error.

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
