# Echocardiography EF Prediction

This repository implements a pipeline for estimating Left Ventricular Ejection Fraction (EF) from echocardiogram videos using deep learning. It uses the architecture from the **Pediatric EchoNet-Dynamic** model (based on R2+1D ResNet).

## Requirements
- Python 3.7+
- PyTorch
- Torchvision
- OpenCV
- Numpy
- Click

Install dependencies:
```bash
pip install -r requirements.txt
```

## Model Setup
This pipeline expects a pretrained model weight file. 
Due to dataset access restrictions, weights are not bundled.

**Instructions:**
1. Download the pretrained weights (`best.pt` or similar) from the [EchoNet-Pediatric](https://echonet.github.io/pediatric/) or [EchoNet-Dynamic](https://echonet.github.io/dynamic/) repository/release if available, or use your own trained weights.
2. Place the `.pt` file in the `weights/` directory (e.g., `weights/best.pt`) OR provide the path via command line.

## Usage
Run inference on a video file:

```bash
python ef_inference.py --video path/to/video.avi --out output/results.json
```

**Options:**
- `--video`: Path to input video (AVI/MP4).
- `--weights`: Path to `.pt` weights file. (Optional, auto-detects in `weights/`)
- `--out`: Output JSON file path. Default: `output/results.json`.
- `--clips`: Number of temporal clips to average. Default: 10.

## Output
The script generates a JSON file with:
- `predicted_ef`: Estimated Ejection Fraction (%).
- `predicted_ef_std`: Standard deviation across clips.
- `video_path`: Source video.
- `inference_time_seconds`: Latency.

## Why this is challenging
**Clinical Complexity:**
- **View Quality:** Echocardiograms often have noise, varying gain settings, and artifacts.
- **View Dependencies:** EF calculation usually requires specific views (Apical 4-Chamber). Using a generic view or poor quality clip can lead to erroneous results.
- **Inter-observer Variability:** Even human experts can disagree on EF measurements.

**Technical Complexity:**
- **Temporal Dynamics:** The heart's cycle (systole/diastole) must be captured accurately. Single-frame analysis is insufficient.
- **Data Alignment:** Models are sensitive to input resolution and normalization. 
- **Generalization:** Models trained on adult data (EchoNet-Dynamic) may not generalize well to pediatric hearts (different physiology, heart rates) without fine-tuning.

## Model Choice
We chose the **Pediatric EchoNet-Dynamic** architecture (R2+1D ResNet-18) as it is specifically designed for pediatric populations and offers a robust video-based inference approach compared to single-frame models. It handles the temporal aspect of the cardiac cycle effectively.
