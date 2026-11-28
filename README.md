# Human Motion Assessment via Pose Estimation and Temporal Alignment

An intelligent human-motion comparison system based on YOLOv8-Pose and FastDTW.

This project detects human body keypoints, normalizes skeletons, extracts joint-angle features, aligns motion sequences with Dynamic Time Warping (DTW), and produces multi-dimensional movement scores for a reference video and an input video.

## Project Showcase

- [Core implementation: motion_assessment.py](motion_assessment.py)
- [Technical report (Chinese source): docs/technical-report-cn.docx](docs/technical-report-cn.docx)
- [Looping program demonstration GIF: demo/program-demo.gif](demo/program-demo.gif)
- [Original MP4 demonstration video: demo/program-demo.mp4](demo/program-demo.mp4)

### Program Demonstration

The GIF below loops automatically on the repository page.

![Program demonstration](demo/program-demo.gif)

### Selected Output Examples

All four showcase images use the same 1200 × 800 presentation canvas. The original image content is preserved with aspect-ratio-aware padding so that the examples align consistently in the two-column layout.

<table>
  <tr>
    <td width="50%"><img src="assets/results/comparison-01.jpg" alt="Output example 1" width="100%"></td>
    <td width="50%"><img src="assets/results/comparison-02.jpg" alt="Output example 2" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><strong>Output Example 1</strong></td>
    <td align="center"><strong>Output Example 2</strong></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/results/comparison-03.png" alt="Output example 3" width="100%"></td>
    <td width="50%"><img src="assets/results/comparison-04.png" alt="Output example 4" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><strong>Output Example 3</strong></td>
    <td align="center"><strong>Output Example 4</strong></td>
  </tr>
</table>

## Main Technical Pipeline

1. Use YOLOv8-Pose to extract the 17 COCO body keypoints.
2. Normalize the skeleton using the midpoint of the hips as the origin and torso length as the scale.
3. Calculate four groups of joint-angle features for the left arm, right arm, left leg, and right leg.
4. Use FastDTW to align motion sequences performed at different speeds.
5. Combine LSF scores, pose cosine similarity, motion-activity weights, and motion-segment information.
6. Export frames with large deviations and generate an interactive HTML report.

## Highlighted Code

The complete implementation is available in motion_assessment.py. The following sections show three of the most important components.

### 1. Skeleton Normalization

This removes the effects of camera distance, body proportions, and the person's position in the frame:

~~~python
def normalize_skeleton(kps):
    left_hip = kps[KP['left_hip']][:2]
    right_hip = kps[KP['right_hip']][:2]
    mid_hip = (left_hip + right_hip) / 2
    mid_shoulder = (kps[KP['left_shoulder']][:2] +
                    kps[KP['right_shoulder']][:2]) / 2
    scale = 100.0 / (np.linalg.norm(mid_shoulder - mid_hip) + 1e-6)
    normalized = np.zeros_like(kps)
    for i in range(len(kps)):
        normalized[i][:2] = scale * (kps[i][:2] - mid_hip)
    return normalized
~~~

### 2. Joint-Angle Features

This converts each pose frame into interpretable arm and leg angle features:

~~~python
def calculate_joint_angles(kps):
    def pt(name):
        return kps[KP[name]][:2]
    return {
        'left_arm': calculate_angle(pt('left_shoulder'),
                                     pt('left_elbow'), pt('left_wrist')),
        'right_arm': calculate_angle(pt('right_shoulder'),
                                      pt('right_elbow'), pt('right_wrist')),
        'left_leg': calculate_angle(pt('left_hip'),
                                     pt('left_knee'), pt('left_ankle')),
        'right_leg': calculate_angle(pt('right_hip'),
                                      pt('right_knee'), pt('right_ankle')),
    }
~~~

### 3. FastDTW Alignment and LSF Scoring

This addresses frame-by-frame misalignment caused by different movement speeds:

~~~python
def dtw_lsf_score(seq1, seq2, theta=10.0):
    s1 = [(v,) for v in seq1]
    s2 = [(v,) for v in seq2]
    _, path = fastdtw(s1, s2, dist=euclidean)
    lsf_count = sum(
        1 for i, j in path if abs(seq1[i] - seq2[j]) > theta
    )
    lsf_ratio = lsf_count / len(path)
    score = round((1 - lsf_ratio) * 100, 1)
    return score, lsf_ratio, path
~~~

## Usage

~~~bash
python -m venv .venv
.venv/Scripts/Activate.ps1
pip install -r requirements.txt
python motion_assessment.py
~~~

After launch, select the reference action video, the comparison action video, and an output directory in sequence. On the first run, Ultralytics may automatically download the yolov8s-pose.pt model.

## Repository Structure

~~~text
.
├── motion_assessment.py
├── requirements.txt
├── README.md
├── demo/
│   ├── program-demo.gif
│   └── program-demo.mp4
├── assets/results/
│   ├── comparison-01.jpg
│   ├── comparison-02.jpg
│   ├── comparison-03.png
│   └── comparison-04.png
└── docs/
    └── technical-report-cn.docx
~~~

## Limitations

The current version is designed for offline, two-dimensional analysis of a single person. Multiple people, severe occlusion, low-resolution videos, and motions that require depth information may reduce assessment accuracy.

## English Summary

This repository provides a complete human-motion assessment pipeline using YOLOv8-Pose, FastDTW temporal alignment, joint-angle features, and adaptive scoring. It includes the source code, four aligned output examples, the technical report, a looping GIF preview, and the original MP4 demonstration video.
