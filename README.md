# Human Motion Assessment via Pose Estimation and Temporal Alignment

> A desktop tool for comparing a learner's movement against a reference video using **YOLOv8-Pose**, **FastDTW temporal alignment**, joint-angle features, and an adaptive multi-dimensional scoring pipeline.

[涓枃鎶€鏈姤鍛奭(docs/technical-report-cn.docx) 路 [Demo video](demo/program-demo.mp4) 路 [Key source code](motion_assessment.py)

## Highlights

- **Pose-aware comparison** 鈥?extracts COCO-17 body keypoints from reference and comparison videos with YOLOv8-Pose.
- **Speed-invariant alignment** 鈥?uses FastDTW to align motion sequences, so actions performed at different speeds can be compared fairly.
- **Kinematic features** 鈥?evaluates left/right arm and leg joint angles after torso-based skeleton normalization.
- **Adaptive assessment** 鈥?combines local shape fit, pose cosine similarity, motion activity weighting, and phase-level analysis.
- **Actionable output** 鈥?exports ranked mismatch frames and a standalone interactive HTML report with synchronized visual evidence.
- **Accessible workflow** 鈥?a PySimpleGUI interface lets users choose two videos and an output directory without writing code.

## Pipeline

```text
Reference video 鈹€鈹€鈹?                        鈹屸攢> Keypoint normalization
                  鈹溾攢> YOLOv8-Pose 鈹€> poses 鈹€鈹尖攢> Joint-angle trajectories
Comparison video 鈹€鈹?                        鈹斺攢> Motion activity features
                                                     鈹?                                                     鈻?                                              FastDTW alignment
                                                     鈹?                                                     鈻?                             LSF / cosine similarity / adaptive weighting
                                                     鈹?                                                     鈻?                    Ranked error frames + charts + interactive HTML report
```

## Showcase

### Program demonstration

The recorded application walkthrough is included in [`demo/program-demo.mp4`](demo/program-demo.mp4). The video is tracked with Git LFS because it exceeds GitHub's regular file-size limit.

### Representative output frames

| Pose comparison example 1 | Pose comparison example 2 | Pose comparison example 3 |
| --- | --- | --- |
| ![Comparison result 1](assets/results/comparison-01.jpg) | ![Comparison result 2](assets/results/comparison-02.jpg) | ![Comparison result 3](assets/results/comparison-03.jpg) |

The application also produces an interactive report that supports joint-specific charts, hover details, and frame-level visual inspection.

## Key code highlights

The repository keeps the complete implementation in [`motion_assessment.py`](motion_assessment.py). For a quick technical overview, these are the three most important parts:

### 1. Skeleton normalization

The hip midpoint is used as the origin and torso length as the scale, reducing the effect of camera distance and body size:

```python
def normalize_skeleton(kps):
    mid_hip = (kps[KP["left_hip"]][:2] + kps[KP["right_hip"]][:2]) / 2
    mid_shoulder = (kps[KP["left_shoulder"]][:2] + kps[KP["right_shoulder"]][:2]) / 2
    scale = 100.0 / (np.linalg.norm(mid_shoulder - mid_hip) + 1e-6)
    normalized = np.zeros_like(kps)
    for i in range(len(kps)):
        normalized[i][:2] = scale * (kps[i][:2] - mid_hip)
    return normalized
```

### 2. Joint-angle features

Four interpretable features summarize arm and leg posture for every sampled frame:

```python
def calculate_joint_angles(kps):
    def pt(name):
        return kps[KP[name]][:2]
    return {
        "left_arm": calculate_angle(pt("left_shoulder"), pt("left_elbow"), pt("left_wrist")),
        "right_arm": calculate_angle(pt("right_shoulder"), pt("right_elbow"), pt("right_wrist")),
        "left_leg": calculate_angle(pt("left_hip"), pt("left_knee"), pt("left_ankle")),
        "right_leg": calculate_angle(pt("right_hip"), pt("right_knee"), pt("right_ankle")),
    }
```

### 3. FastDTW alignment and LSF score

FastDTW aligns sequences performed at different speeds; the LSF score then reports the proportion of aligned frames whose angle error exceeds the threshold:

```python
def dtw_lsf_score(seq1, seq2, theta=10.0):
    s1, s2 = [(v,) for v in seq1], [(v,) for v in seq2]
    _, path = fastdtw(s1, s2, dist=euclidean)
    errors = [abs(seq1[i] - seq2[j]) > theta for i, j in path]
    lsf_ratio = sum(errors) / len(path)
    return round((1 - lsf_ratio) * 100, 1), lsf_ratio, path
```
## Repository layout

```text
.
鈹溾攢鈹€ motion_assessment.py       # Main GUI, pose processing, DTW, scoring, and report generation
鈹溾攢鈹€ requirements.txt           # Python dependencies
鈹溾攢鈹€ demo/
鈹?  鈹斺攢鈹€ program-demo.mp4       # Recorded product demonstration (Git LFS)
鈹溾攢鈹€ assets/results/            # Curated visual output samples for the README
鈹斺攢鈹€ docs/
    鈹斺攢鈹€ technical-report-cn.docx  # Original Chinese technical report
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