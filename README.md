# Human Motion Assessment via Pose Estimation and Temporal Alignment

基于 YOLOv8-Pose 与 FastDTW 的智能运动姿态对比分析系统。

本项目通过人体关键点检测、骨架归一化、关节角度特征提取和动态时间规整，对标准动作视频与待评估动作视频进行时序对齐和多维度评分。

## 项目展示

- [核心代码：motion_assessment.py](motion_assessment.py)
- [技术报告：docs/technical-report-cn.docx](docs/technical-report-cn.docx)
- [程序演示视频 GIF：demo/program-demo.gif](demo/program-demo.gif)（页面直接循环播放）
- [原始 MP4 视频：demo/program-demo.mp4](demo/program-demo.mp4)

### 程序演示（GIF 循环播放）

![程序演示 GIF](demo/program-demo.gif)

### 输出结果示例

| 示例 1 | 示例 2 |
| --- | --- |
| ![结果示例 1](assets/results/comparison-01.jpg) | ![结果示例 2](assets/results/comparison-02.jpg) |
| 示例 3 | 示例 4 |
| --- | --- |
| ![结果示例 3](assets/results/comparison-03.png) | ![结果示例 4](assets/results/comparison-04.png) |
## 主要技术流程

1. 使用 YOLOv8-Pose 提取 COCO 17 个身体关键点。
2. 以髋部中点为原点、躯干长度为尺度进行骨架归一化。
3. 计算左臂、右臂、左腿、右腿四组关节角度。
4. 使用 FastDTW 对不同速度的动作序列进行时序对齐。
5. 综合 LSF 评分、姿态余弦相似度、运动活跃度权重和动作分段结果。
6. 导出偏差较大的对比帧，并生成交互式 HTML 报告。

## 重点代码展示

完整实现位于 [motion_assessment.py](motion_assessment.py)。下面展示三个最核心的代码部分。

### 1. 骨架归一化

消除拍摄距离、人物身材比例和画面位置对比较结果的影响：

```python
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
```

### 2. 关节角度特征

将每一帧的姿态转换为可解释的手臂和腿部角度特征：

```python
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
```

### 3. FastDTW 时序对齐与 LSF 评分

解决不同人员动作速度不同导致的逐帧错位问题：

```python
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
```

## 运行方法

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python motion_assessment.py
```

程序启动后，依次选择标准动作视频、对比动作视频和输出文件夹。首次运行时，Ultralytics 可能会自动下载 `yolov8s-pose.pt` 模型文件。

## 目录结构

```text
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
```

## 注意事项

当前版本面向单人、离线、二维视频分析。多人场景、严重遮挡、低清晰度视频和依赖深度信息的动作可能影响评估准确性。

## English summary

This project compares human motion videos using YOLOv8-Pose, FastDTW temporal alignment, joint-angle features, and adaptive scoring. The repository includes the full source code, four selected result images, the technical report, and a looping GIF preview plus the original shorter MP4 demonstration video.

