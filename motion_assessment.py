# -*- coding: utf-8 -*-
import PySimpleGUI as sg
import cv2
import numpy as np
import os
import warnings
from ultralytics import YOLO
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.signal import savgol_filter, find_peaks
import base64

warnings.filterwarnings("ignore")

KP = {
    'left_shoulder': 5,  'right_shoulder': 6,
    'left_elbow':    7,  'right_elbow':    8,
    'left_wrist':    9,  'right_wrist':   10,
    'left_hip':     11,  'right_hip':     12,
    'left_knee':    13,  'right_knee':    14,
    'left_ankle':   15,  'right_ankle':   16,
}
ANGLE_KEYS = ['left_arm', 'right_arm', 'left_leg', 'right_leg']
JOINT_GROUPS = {
    'left_arm':  ['left_shoulder', 'left_elbow',  'left_wrist'],
    'right_arm': ['right_shoulder','right_elbow', 'right_wrist'],
    'left_leg':  ['left_hip',      'left_knee',   'left_ankle'],
    'right_leg': ['right_hip',     'right_knee',  'right_ankle'],
}
SKELETON_LINKS = [
    ('left_shoulder',  'right_shoulder'),
    ('left_shoulder',  'left_elbow'),
    ('left_elbow',     'left_wrist'),
    ('right_shoulder', 'right_elbow'),
    ('right_elbow',    'right_wrist'),
    ('left_shoulder',  'left_hip'),
    ('right_shoulder', 'right_hip'),
    ('left_hip',       'right_hip'),
    ('left_hip',       'left_knee'),
    ('left_knee',      'left_ankle'),
    ('right_hip',      'right_knee'),
    ('right_knee',     'right_ankle'),
]

model = YOLO('yolov8s-pose.pt')


def get_user_inputs():
    layout = [
        [sg.Text('请选择标准动作视频文件')],
        [sg.Input(), sg.FileBrowse(key='correct_video')],
        [sg.Text('请选择对比动作视频文件')],
        [sg.Input(), sg.FileBrowse(key='error_video')],
        [sg.Text('请选择保存结果的文件夹')],
        [sg.Input(), sg.FolderBrowse(key='output_dir')],
        [sg.Button('确定'), sg.Button('取消')]
    ]
    window = sg.Window('运动动作对比分析 - 交互版', layout, finalize=True)
    while True:
        event, values = window.read()
        if event == '取消' or event == sg.WIN_CLOSED:
            window.close()
            return None, None, None
        elif event == '确定':
            c, e, o = values['correct_video'], values['error_video'], values['output_dir']
            if c and e and o:
                window.close()
                return c, e, o
            else:
                sg.popup('请确保已选择两个视频文件和一个保存目录。')


def calculate_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1, 1))))


def normalize_skeleton(kps):
    left_hip = kps[KP['left_hip']][:2]
    right_hip = kps[KP['right_hip']][:2]
    left_shoulder = kps[KP['left_shoulder']][:2]
    right_shoulder = kps[KP['right_shoulder']][:2]
    mid_hip = (left_hip + right_hip) / 2
    mid_shoulder = (left_shoulder + right_shoulder) / 2
    Lt = 100.0
    Lo = np.linalg.norm(mid_shoulder - mid_hip) + 1e-6
    Sc = Lt / Lo
    normalized = np.zeros_like(kps)
    for i in range(len(kps)):
        normalized[i][:2] = Sc * (kps[i][:2] - mid_hip)
        if kps.shape[1] > 2:
            normalized[i][2] = kps[i][2]
    return normalized


def calculate_joint_angles(kps):
    def pt(name):
        return kps[KP[name]][:2]
    return {
        'left_arm':  calculate_angle(pt('left_shoulder'),  pt('left_elbow'),  pt('left_wrist')),
        'right_arm': calculate_angle(pt('right_shoulder'), pt('right_elbow'), pt('right_wrist')),
        'left_leg':  calculate_angle(pt('left_hip'),       pt('left_knee'),   pt('left_ankle')),
        'right_leg': calculate_angle(pt('right_hip'),      pt('right_knee'),  pt('right_ankle')),
    }


def pose_cosine_similarity(kps1, kps2):
    v1 = kps1[:, :2].flatten()
    v2 = kps2[:, :2].flatten()
    norm1 = np.linalg.norm(v1) + 1e-6
    norm2 = np.linalg.norm(v2) + 1e-6
    return float(np.dot(v1, v2) / (norm1 * norm2))


def extract_pose_data(video_path, skip_frames=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return []
    data = []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % skip_frames != 0:
            frame_count += 1
            continue
        results = model(frame, verbose=False)
        if results and results[0].keypoints is not None:
            kps_all = results[0].keypoints.xy.cpu().numpy()
            if len(kps_all) > 0 and kps_all[0].shape[0] == 17:
                kps = kps_all[0]
                norm_kps = normalize_skeleton(kps)
                angles = calculate_joint_angles(norm_kps)
                data.append((frame.copy(), kps, norm_kps, angles))
        frame_count += 1
    cap.release()
    return data


def smooth_angle_sequences(data):
    if len(data) < 3:
        return data
    raw = {k: np.array([d[3][k] for d in data]) for k in ANGLE_KEYS}
    win = min(11, len(data) if len(data) % 2 == 1 else len(data) - 1)
    if win < 3:
        return data
    smoothed = {k: savgol_filter(raw[k], window_length=win, polyorder=2) for k in ANGLE_KEYS}
    new_data = []
    for i, (frame, kps, norm_kps, _) in enumerate(data):
        new_angles = {k: float(smoothed[k][i]) for k in ANGLE_KEYS}
        new_data.append((frame, kps, norm_kps, new_angles))
    return new_data


def compute_angular_velocity(data):
    sequences = {k: np.array([d[3][k] for d in data]) for k in ANGLE_KEYS}
    velocities = {k: np.gradient(sequences[k]) for k in ANGLE_KEYS}
    return velocities


def segment_motion(data):
    if len(data) < 10:
        return [(0, len(data)-1, '完整')]
    vel = compute_angular_velocity(data)
    total_vel = sum(np.abs(vel[k]) for k in ANGLE_KEYS)
    peaks, _ = find_peaks(total_vel, distance=len(data)//5)
    if len(peaks) == 0:
        peak = int(np.argmax(total_vel))
    else:
        peak = peaks[np.argmax(total_vel[peaks])]
    prep_end = max(0, peak - len(data)//4)
    exec_start = prep_end
    exec_end = min(len(data)-1, peak + len(data)//4)
    segments = []
    if prep_end > 0:
        segments.append((0, prep_end, '准备阶段'))
    segments.append((exec_start, exec_end, '执行阶段'))
    if exec_end < len(data) - 1:
        segments.append((exec_end, len(data)-1, '收尾阶段'))
    return segments


def dtw_lsf_score(seq1, seq2, theta=10.0):
    s1 = [(v,) for v in seq1]
    s2 = [(v,) for v in seq2]
    _, path = fastdtw(s1, s2, dist=euclidean)
    lsf_count = sum(1 for ci, ei in path if abs(seq1[ci] - seq2[ei]) > theta)
    lsf_ratio = lsf_count / len(path)
    score = round((1 - lsf_ratio) * 100, 1)
    return score, lsf_ratio, path


def weighted_motion_score(correct_data, error_data):
    def motion_activity(data, key):
        seq = np.array([d[3][key] for d in data])
        return float(np.sum(np.abs(np.diff(seq))) + 1e-6)
    alpha = {k: motion_activity(correct_data, k) for k in ANGLE_KEYS}
    alpha_sum = sum(alpha.values())
    weights = {k: 1 - np.exp(-alpha[k] / alpha_sum) for k in ANGLE_KEYS}
    w_sum = sum(weights.values())
    weights = {k: weights[k] / w_sum for k in ANGLE_KEYS}
    return weights


def draw_skeleton(frame, kps, color, thickness=2, alpha=1.0):
    overlay = frame.copy()
    for joint1_name, joint2_name in SKELETON_LINKS:
        pt1 = kps[KP[joint1_name]][:2]
        pt2 = kps[KP[joint2_name]][:2]
        x1, y1 = int(pt1[0]), int(pt1[1])
        x2, y2 = int(pt2[0]), int(pt2[1])
        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
            cv2.line(overlay, (x1, y1), (x2, y2), color, thickness)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    else:
        frame[:] = overlay


def draw_joint_diff_circles(frame, ref_kps, err_kps, per_joint):
    for key, joint_names in JOINT_GROUPS.items():
        diff = per_joint[key]
        if diff < 10:
            continue
        if diff > 20:
            color = (0, 0, 255)
            radius = 16
        else:
            color = (0, 200, 255)
            radius = 12
        mid_joint = joint_names[1]
        ex, ey = int(err_kps[KP[mid_joint]][0]), int(err_kps[KP[mid_joint]][1])
        rx, ry = int(ref_kps[KP[mid_joint]][0]), int(ref_kps[KP[mid_joint]][1])
        if ex > 0 and ey > 0:
            cv2.circle(frame, (ex, ey), radius, color, 3)
            cv2.putText(frame, f"{diff:.0f}deg", (ex + 18, ey),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if rx > 0 and ry > 0 and (abs(rx - ex) > 5 or abs(ry - ey) > 5):
            cv2.arrowedLine(frame, (ex, ey), (rx, ry), (0, 255, 0), 2, tipLength=0.3)


def resize_keep_ratio(frame, max_w=640, max_h=480):
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h)
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def make_overlay_comparison(ref_frame, ref_kps, err_frame, err_kps, per_joint, label):
    left = ref_frame.copy()
    cv2.putText(left, "Standard", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    right = err_frame.copy()
    draw_skeleton(right, ref_kps, color=(0, 255, 0), thickness=3, alpha=0.6)
    draw_joint_diff_circles(right, ref_kps, err_kps, per_joint)
    cv2.putText(right, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(right, "Green=Target Pose", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    left_s = resize_keep_ratio(left, max_w=640, max_h=480)
    right_s = resize_keep_ratio(right, max_w=640, max_h=480)
    h1, w1 = left_s.shape[:2]
    h2, w2 = right_s.shape[:2]
    max_h = max(h1, h2)
    if h1 < max_h:
        left_s = cv2.copyMakeBorder(left_s, 0, max_h - h1, 0, 0, cv2.BORDER_CONSTANT)
    if h2 < max_h:
        right_s = cv2.copyMakeBorder(right_s, 0, max_h - h2, 0, 0, cv2.BORDER_CONSTANT)
    return np.hstack([left_s, right_s])


def image_to_base64(img):
    """将OpenCV图像转为base64字符串"""
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')


def generate_interactive_html(output_dir, weighted_overall, avg_cos, stats, weights,
                              lsf_scores, kf_cos, segments_result,
                              correct_data, error_data, paths):
    """生成交互式HTML报告"""

    # 准备Chart.js数据
    chart_data = {}
    frame_images = {}  # 存储每帧的对比图base64

    for key in ANGLE_KEYS:
        path = paths[key]
        aligned_c = [correct_data[ci][3][key] for ci, _ in path if ci < len(correct_data)]
        aligned_e = [error_data[ei][3][key] for _, ei in path if ei < len(error_data)]

        chart_data[key] = {
            'labels': list(range(len(aligned_c))),
            'correct': aligned_c,
            'error': aligned_e
        }

        # 为每个帧生成对比图并转为base64
        frame_images[key] = []
        for idx, (ci, ei) in enumerate(path):
            if ci >= len(correct_data) or ei >= len(error_data):
                frame_images[key].append("")
                continue

            ref_frame = correct_data[ci][0].copy()
            err_frame = error_data[ei][0].copy()
            ref_kps, err_kps = correct_data[ci][1], error_data[ei][1]
            ref_angles, err_angles = correct_data[ci][3], error_data[ei][3]
            per_joint = {k: abs(ref_angles[k] - err_angles[k]) for k in ANGLE_KEYS}

            combined = make_overlay_comparison(ref_frame, ref_kps, err_frame, err_kps,
                                              per_joint, f"Frame {idx}")
            frame_images[key].append(image_to_base64(combined))

    # 生成关键帧图片base64
    kf_images = []
    kf_names = ['起始', '峰值', '结束']
    kf_c_idx = [0, len(correct_data)//2, len(correct_data)-1]
    kf_e_idx = [0, len(error_data)//2, len(error_data)-1]

    for idx, (ci, ei) in enumerate(zip(kf_c_idx, kf_e_idx)):
        ref_frame = correct_data[ci][0].copy()
        err_frame = error_data[ei][0].copy()
        ref_kps, err_kps = correct_data[ci][1], error_data[ei][1]
        ref_angles, err_angles = correct_data[ci][3], error_data[ei][3]
        per_joint = {k: abs(ref_angles[k] - err_angles[k]) for k in ANGLE_KEYS}
        combined = make_overlay_comparison(ref_frame, ref_kps, err_frame, err_kps,
                                          per_joint, f"{kf_names[idx]}")
        kf_images.append(image_to_base64(combined))

    html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>运动动作对比分析报告（交互版）</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 10px 40px rgba(0,0,0,0.2); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }}
        .header h1 {{ font-size: 32px; margin-bottom: 10px; }}
        .header p {{ font-size: 14px; opacity: 0.9; }}
        .content {{ padding: 30px; }}
        .score-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
        .card h3 {{ font-size: 14px; margin-bottom: 10px; opacity: 0.9; }}
        .card .value {{ font-size: 36px; font-weight: bold; }}
        .section {{ margin-bottom: 30px; }}
        .section h2 {{ font-size: 22px; color: #333; margin-bottom: 15px; border-left: 4px solid #667eea; padding-left: 12px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #e0e0e0; }}
        th {{ background: #f5f5f5; font-weight: 600; color: #555; }}
        tr:hover {{ background: #f9f9f9; }}
        .chart-container {{ position: relative; height: 400px; margin-bottom: 20px; background: #f9f9f9; padding: 15px; border-radius: 8px; }}
        .chart-tabs {{ display: flex; gap: 10px; margin-bottom: 15px; flex-wrap: wrap; }}
        .chart-tab {{ padding: 10px 20px; background: #e0e0e0; border: none; border-radius: 5px; cursor: pointer; font-size: 14px; transition: all 0.3s; }}
        .chart-tab.active {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }}
        .chart-tab:hover {{ background: #667eea; color: white; }}
        .frame-display {{ margin-top: 20px; text-align: center; }}
        .frame-display img {{ max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
        .frame-info {{ margin-top: 10px; font-size: 14px; color: #666; }}
        .keyframes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; }}
        .keyframe-img {{ width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
        .segment-badge {{ display: inline-block; padding: 5px 12px; border-radius: 15px; font-size: 13px; margin-right: 8px; }}
        .badge-prep {{ background: #e3f2fd; color: #1976d2; }}
        .badge-exec {{ background: #fff3e0; color: #f57c00; }}
        .badge-end {{ background: #f3e5f5; color: #7b1fa2; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏃 运动动作对比分析报告（交互版）</h1>
            <p>基于YOLOv8-Pose + DTW时序对齐 + Chart.js交互可视化</p>
        </div>
        <div class="content">
            <div class="score-cards">
                <div class="card">
                    <h3>加权综合评分</h3>
                    <div class="value">{weighted_overall}</div>
                </div>
                <div class="card">
                    <h3>姿态余弦相似度</h3>
                    <div class="value">{avg_cos}</div>
                </div>
                <div class="card">
                    <h3>关键帧相似度</h3>
                    <div class="value">{kf_avg:.1f}</div>
                </div>
            </div>

            <div class="section">
                <h2>📊 各关节详细统计</h2>
                <table>
                    <thead>
                        <tr>
                            <th>关节</th>
                            <th>LSF评分</th>
                            <th>平均误差</th>
                            <th>标准差</th>
                            <th>最大误差</th>
                            <th>权重</th>
                        </tr>
                    </thead>
                    <tbody>
                        {table_rows}
                    </tbody>
                </table>
            </div>

            <div class="section">
                <h2>🎯 动作分段评估</h2>
                {segments_html}
            </div>

            <div class="section">
                <h2>📈 交互式角度曲线（点击曲线查看对应帧）</h2>
                <div class="chart-tabs">
                    <button class="chart-tab active" onclick="switchChart('left_arm')">左臂</button>
                    <button class="chart-tab" onclick="switchChart('right_arm')">右臂</button>
                    <button class="chart-tab" onclick="switchChart('left_leg')">左腿</button>
                    <button class="chart-tab" onclick="switchChart('right_leg')">右腿</button>
                </div>
                <div class="chart-container">
                    <canvas id="angleChart"></canvas>
                </div>
                <div class="frame-display" id="frameDisplay" style="display: none;">
                    <div class="frame-info" id="frameInfo">点击曲线上的点查看对应帧</div>
                    <img id="frameImage" src="" alt="对比帧">
                </div>
            </div>

            <div class="section">
                <h2>🔍 关键帧对比</h2>
                <div class="keyframes">
                    <img src="data:image/jpeg;base64,{kf_img_0}" class="keyframe-img" alt="起始">
                    <img src="data:image/jpeg;base64,{kf_img_1}" class="keyframe-img" alt="峰值">
                    <img src="data:image/jpeg;base64,{kf_img_2}" class="keyframe-img" alt="结束">
                </div>
            </div>
        </div>
    </div>

    <script>
        const chartData = {chart_data_json};
        const frameImages = {frame_images_json};

        let currentChart = null;
        let currentJoint = 'left_arm';

        function createChart(joint) {{
            const ctx = document.getElementById('angleChart');
            if (currentChart) {{
                currentChart.destroy();
            }}

            const data = chartData[joint];
            const diffs = data.correct.map((c, i) => Math.abs(c - data.error[i]));
            const colors = diffs.map(d => d > 20 ? 'rgba(255, 99, 132, 0.2)' : 'rgba(200, 200, 200, 0.1)');

            currentChart = new Chart(ctx, {{
                type: 'line',
                data: {{
                    labels: data.labels,
                    datasets: [
                        {{
                            label: '标准动作',
                            data: data.correct,
                            borderColor: 'rgb(75, 192, 75)',
                            backgroundColor: 'rgba(75, 192, 75, 0.1)',
                            borderWidth: 2,
                            pointRadius: 3,
                            pointHoverRadius: 6,
                            tension: 0.3
                        }},
                        {{
                            label: '对比动作',
                            data: data.error,
                            borderColor: 'rgb(255, 99, 132)',
                            backgroundColor: 'rgba(255, 99, 132, 0.1)',
                            borderWidth: 2,
                            pointRadius: 3,
                            pointHoverRadius: 6,
                            tension: 0.3
                        }}
                    ]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    onClick: (event, elements) => {{
                        if (elements.length > 0) {{
                            const index = elements[0].index;
                            showFrame(joint, index);
                        }}
                    }},
                    plugins: {{
                        tooltip: {{
                            mode: 'index',
                            intersect: false,
                            callbacks: {{
                                afterLabel: function(context) {{
                                    const idx = context.dataIndex;
                                    const diff = Math.abs(data.correct[idx] - data.error[idx]);
                                    return '偏差: ' + diff.toFixed(1) + '°';
                                }}
                            }}
                        }},
                        legend: {{
                            position: 'top',
                        }}
                    }},
                    scales: {{
                        y: {{
                            beginAtZero: true,
                            max: 180,
                            title: {{
                                display: true,
                                text: '角度 (°)'
                            }}
                        }},
                        x: {{
                            title: {{
                                display: true,
                                text: '帧序号'
                            }}
                        }}
                    }}
                }}
            }});
        }}

        function switchChart(joint) {{
            currentJoint = joint;

            // 更新tab样式
            document.querySelectorAll('.chart-tab').forEach(tab => {{
                tab.classList.remove('active');
            }});
            event.target.classList.add('active');

            // 重新创建图表
            createChart(joint);

            // 隐藏帧显示
            document.getElementById('frameDisplay').style.display = 'none';
        }}

        function showFrame(joint, frameIndex) {{
            const imageData = frameImages[joint][frameIndex];
            if (!imageData) return;

            const frameDisplay = document.getElementById('frameDisplay');
            const frameImage = document.getElementById('frameImage');
            const frameInfo = document.getElementById('frameInfo');

            frameImage.src = 'data:image/jpeg;base64,' + imageData;
            frameInfo.textContent = `关节: ${{joint}} | 帧序号: ${{frameIndex}}`;
            frameDisplay.style.display = 'block';

            // 平滑滚动到图片
            frameDisplay.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
        }}

        // 初始化显示左臂图表
        createChart('left_arm');
    </script>
</body>
</html>
"""

    table_rows = ""
    for k in ANGLE_KEYS:
        s = stats[k]
        table_rows += f"""
        <tr>
            <td><strong>{k}</strong></td>
            <td>{lsf_scores[k]:.1f}</td>
            <td>{s['mean']:.1f}°</td>
            <td>{s['std']:.1f}°</td>
            <td>{s['max']:.1f}°</td>
            <td>{weights[k]:.3f}</td>
        </tr>
        """

    segments_html = ""
    for phase, score in segments_result.items():
        badge_class = {'准备阶段': 'badge-prep', '执行阶段': 'badge-exec', '收尾阶段': 'badge-end'}.get(phase, 'badge-prep')
        segments_html += f'<span class="segment-badge {badge_class}">{phase}: {score:.1f}分</span>'

    kf_avg = np.mean(kf_cos) * 100

    import json
    chart_data_json = json.dumps(chart_data, ensure_ascii=False)
    frame_images_json = json.dumps(frame_images, ensure_ascii=False)

    html_content = html_template.format(
        weighted_overall=weighted_overall,
        avg_cos=avg_cos,
        kf_avg=kf_avg,
        table_rows=table_rows,
        segments_html=segments_html,
        kf_img_0=kf_images[0],
        kf_img_1=kf_images[1],
        kf_img_2=kf_images[2],
        chart_data_json=chart_data_json,
        frame_images_json=frame_images_json
    )

    report_path = os.path.join(output_dir, 'interactive_report.html')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return report_path


def analyze_and_output(correct_data, error_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. 动作分段 ──────────────────────────────────────────────────
    segments_c = segment_motion(correct_data)
    segments_e = segment_motion(error_data)

    # ── 2. DTW + LSF评分 ────────────────────────────────────────────
    lsf_scores, lsf_ratios, paths = {}, {}, {}
    for key in ANGLE_KEYS:
        seq_c = [d[3][key] for d in correct_data]
        seq_e = [d[3][key] for d in error_data]
        score, ratio, path = dtw_lsf_score(seq_c, seq_e, theta=10.0)
        lsf_scores[key] = score
        lsf_ratios[key] = ratio
        paths[key] = path

    # ── 3. 运动活跃度加权 ──────────────────────────────────────────
    weights = weighted_motion_score(correct_data, error_data)
    weighted_overall = round(sum(weights[k] * lsf_scores[k] for k in ANGLE_KEYS), 1)

    # ── 4. 各关节角度误差统计 ──────────────────────────────────────
    stats = {}
    for key in ANGLE_KEYS:
        diffs = [abs(correct_data[ci][3][key] - error_data[ei][3][key])
                 for ci, ei in paths[key]
                 if ci < len(correct_data) and ei < len(error_data)]
        stats[key] = {
            'mean': round(float(np.mean(diffs)), 1),
            'std':  round(float(np.std(diffs)), 1),
            'max':  round(float(np.max(diffs)), 1),
        }

    # ── 5. 关键帧余弦相似度 ─────────────────────────────────────────
    kf_c_idx = [0, len(correct_data)//2, len(correct_data)-1]
    kf_e_idx = [0, len(error_data)//2, len(error_data)-1]
    kf_cos = [pose_cosine_similarity(correct_data[ci][2], error_data[ei][2])
              for ci, ei in zip(kf_c_idx, kf_e_idx)]
    avg_cos = round(float(np.mean(kf_cos)) * 100, 1)

    # ── 6. 分段评估 ─────────────────────────────────────────────────
    segments_result = {}
    for (start, end, phase) in segments_c:
        seg_diffs = []
        for ci in range(start, min(end+1, len(correct_data))):
            for key in ANGLE_KEYS:
                for _, ei in paths[key]:
                    if start <= ci <= end and ei < len(error_data):
                        seg_diffs.append(abs(correct_data[ci][3][key] - error_data[ei][3][key]))
        if seg_diffs:
            seg_score = round((1 - np.mean([d > 10 for d in seg_diffs])) * 100, 1)
        else:
            seg_score = 100.0
        segments_result[phase] = seg_score

    # ── 打印控制台报告 ──────────────────────────────────────────────
    SEP = '=' * 52
    print(f"\n{SEP}")
    print("  运动动作对比分析报告 (交互版)")
    print(SEP)
    print(f"\n  加权综合评分: {weighted_overall:6.1f} 分")
    print(f"  姿态余弦相似度: {avg_cos:6.1f} 分")
    print(f"\n  动作分段评估:")
    for phase, score in segments_result.items():
        print(f"    {phase:<8}: {score:>6.1f} 分")
    print(f"\n  {'关节':<12}{'LSF评分':>8}{'平均误差':>9}{'标准差':>8}{'最大误差':>9}")
    print(f"  {'-'*52}")
    for k in ANGLE_KEYS:
        s = stats[k]
        print(f"  {k:<12}{lsf_scores[k]:>8.1f}{s['mean']:>8.1f}°{s['std']:>7.1f}°{s['max']:>8.1f}°")
    print(f"\n{SEP}\n")

    # ── 7. 保存偏差帧对比图（按时间对照）─────────────────────────────
    print("正在分析并保存偏差帧（阈值>10°）...")
    ref_path = paths['left_arm']
    seen = set()
    frame_diffs = []
    for ci, ei in ref_path:
        if ci >= len(correct_data) or ei >= len(error_data) or (ci, ei) in seen:
            continue
        seen.add((ci, ei))
        per_joint = {k: abs(correct_data[ci][3][k] - error_data[ei][3][k]) for k in ANGLE_KEYS}
        if any(v > 10 for v in per_joint.values()):
            frame_diffs.append((sum(per_joint.values()), ci, ei, per_joint))

    frame_diffs.sort(reverse=True)
    saved = 0
    for total_diff, ci, ei, per_joint in frame_diffs:
        ref_frame = correct_data[ci][0].copy()
        err_frame = error_data[ei][0].copy()
        ref_kps, err_kps = correct_data[ci][1], error_data[ei][1]
        combined = make_overlay_comparison(ref_frame, ref_kps, err_frame, err_kps,
                                           per_joint, f"Score:{weighted_overall}")
        cv2.imwrite(os.path.join(output_dir, f"compare_{saved+1}.jpg"), combined)

        detail = ', '.join(f"{k}={v:.0f}deg" for k, v in per_joint.items() if v > 10)
        print(f"  偏差帧 {saved+1}: 总差 {total_diff:.1f}°  [{detail}]")
        saved += 1

    # ── 8. 生成交互式HTML报告 ────────────────────────────────────────
    print(f"\n✓ 已保存 {saved} 组偏差对比图")
    print("正在生成交互式HTML报告（包含可点击曲线）...")
    report_path = generate_interactive_html(output_dir, weighted_overall, avg_cos, stats,
                                           weights, lsf_scores, kf_cos, segments_result,
                                           correct_data, error_data, paths)

    print(f"✓ 交互式HTML报告已生成")
    print(f"  报告路径: {report_path}")
    print(f"  说明: 点击角度曲线上的任意点即可查看对应帧的对比图")
    cv2.destroyAllWindows()


def main():
    correct_path, error_path, output_dir = get_user_inputs()
    if not correct_path:
        return

    print("\n正在提取标准动作视频关键点...")
    correct_data = extract_pose_data(correct_path, skip_frames=5)
    correct_data = smooth_angle_sequences(correct_data)
    print(f"提取完成，共 {len(correct_data)} 帧\n")

    print("正在提取对比动作视频关键点...")
    error_data = extract_pose_data(error_path, skip_frames=5)
    error_data = smooth_angle_sequences(error_data)
    print(f"提取完成，共 {len(error_data)} 帧\n")

    if not correct_data or not error_data:
        print("视频处理失败，请检查视频文件。")
        return

    print("正在进行完整分析...")
    analyze_and_output(correct_data, error_data, output_dir)
    print("\n✓ 分析完成！打开 interactive_report.html 查看交互式报告。")


if __name__ == "__main__":
    main()

