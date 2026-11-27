# Human Motion Assessment via Pose Estimation and Temporal Alignment

> A desktop tool for comparing a learner's movement against a reference video using **YOLOv8-Pose**, **FastDTW temporal alignment**, joint-angle features, and an adaptive multi-dimensional scoring pipeline.

[中文技术报告](docs/technical-report-cn.docx) · [Demo video](demo/program-demo.mp4) · [Key source code](motion_assessment.py)

## Highlights

- **Pose-aware comparison** — extracts COCO-17 body keypoints from reference and comparison videos with YOLOv8-Pose.
- **Speed-invariant alignment** — uses FastDTW to align motion sequences, so actions performed at different speeds can be compared fairly.
- **Kinematic features** — evaluates left/right arm and leg joint angles after torso-based skeleton normalization.
- **Adaptive assessment** — combines local shape fit, pose cosine similarity, motion activity weighting, and phase-level analysis.
- **Actionable output** — exports ranked mismatch frames and a standalone interactive HTML report with synchronized visual evidence.
- **Accessible workflow** — a PySimpleGUI interface lets users choose two videos and an output directory without writing code.

## Pipeline

```text
Reference video ──┐                         ┌─> Keypoint normalization
                  ├─> YOLOv8-Pose ─> poses ─┼─> Joint-angle trajectories
Comparison video ─┘                         └─> Motion activity features
                                                     │
                                                     ▼
                                              FastDTW alignment
                                                     │
                                                     ▼
                             LSF / cosine similarity / adaptive weighting
                                                     │
                                                     ▼
                    Ranked error frames + charts + interactive HTML report
```

## Showcase

### Program demonstration

The recorded application walkthrough is included in [`demo/program-demo.mp4`](demo/program-demo.mp4). The video is tracked with Git LFS because it exceeds GitHub's regular file-size limit.

### Representative output frames

| Pose comparison example 1 | Pose comparison example 2 | Pose comparison example 3 |
| --- | --- | --- |
| ![Comparison result 1](assets/results/comparison-01.jpg) | ![Comparison result 2](assets/results/comparison-02.jpg) | ![Comparison result 3](assets/results/comparison-03.jpg) |

The application also produces an interactive report that supports joint-specific charts, hover details, and frame-level visual inspection.

## Repository layout

```text
.
├── motion_assessment.py       # Main GUI, pose processing, DTW, scoring, and report generation
├── requirements.txt           # Python dependencies
├── demo/
│   └── program-demo.mp4       # Recorded product demonstration (Git LFS)
├── assets/results/            # Curated visual output samples for the README
└── docs/
    └── technical-report-cn.docx  # Original Chinese technical report
```

## Getting started

### 1. Create an environment

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the application

```bash
python motion_assessment.py
```

At first use, Ultralytics will obtain the `yolov8s-pose.pt` model if it is not already available locally. In the interface, select:

1. a **reference / correct-motion** video;
2. a **comparison** video; and
3. an **output folder**.

The tool then saves comparison visuals and an interactive HTML analysis report to the selected output location.

## Method notes

1. Detect a single person's 17 COCO keypoints on sampled frames.
2. Normalize the skeleton around the hip midpoint and scale it using torso length.
3. Compute four joint-angle trajectories: left/right arm and left/right leg.
4. Align the two motion sequences with FastDTW to compensate for execution-speed differences.
5. Score aligned movements with local-shape fit, pose similarity, and activity-based weighting.
6. Detect motion phases and surface high-deviation frames for targeted feedback.

## Dependencies

- Python 3.9+
- Ultralytics YOLOv8
- OpenCV
- NumPy / SciPy
- FastDTW
- PySimpleGUI

See [`requirements.txt`](requirements.txt) for installable package names.

## Limitations

This implementation is intended for **single-person, offline, 2D-video analysis**. Occlusion, multiple people in frame, low video quality, and depth-dependent movements can reduce reliability. Results should support coaching or self-review rather than replace expert biomechanical assessment.

## Documentation

The original research and technical report is available at [`docs/technical-report-cn.docx`](docs/technical-report-cn.docx). It describes the design rationale, the scoring approach, representative evaluation results, limitations, and planned improvements.