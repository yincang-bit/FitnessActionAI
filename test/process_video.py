import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from ultralytics import YOLO

# ==========================================
# 1. 核心配置区
# ==========================================
INPUT_VIDEO = "test_video-pullup.mp4"  # 👈 在这里填入你要测试的视频路径！
OUTPUT_VIDEO = "result_output.mp4"  # 处理完后输出的视频名字
MODEL_PATH = "../models/stgcn_action_model.pth"

CLASSES = ["深蹲 (Squats)", "俯卧撑 (Pushups)", "引体向上 (Pullups)", "仰卧起坐 (Situps)"]
MAX_FRAMES = 100


# ==========================================
# 2. ST-GCN 模型架构 (带有稳压器，保持绝对一致)
# ==========================================
def get_adjacency_matrix():
    num_node = 17
    A = np.zeros((num_node, num_node))
    edges = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
             (5, 7), (7, 9), (6, 8), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
    for i, j in edges:
        A[i, j] = 1;
        A[j, i] = 1
    A = A + np.eye(num_node)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


class STGCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.tcn = nn.Conv2d(out_channels, out_channels, kernel_size=(9, 1), padding=(4, 0))
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), self.A)))
        return self.relu(self.bn2(self.dropout(self.tcn(x))))


class STGCN_ActionClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = STGCN_Block(3, 64, A)
        self.block2 = STGCN_Block(64, 128, A)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ==========================================
# 3. 视频处理主引擎
# ==========================================
def process_video():
    if not os.path.exists(INPUT_VIDEO):
        print(f"❌ 找不到输入视频: {INPUT_VIDEO}，请先准备好你要测试的视频！")
        return

    print("👁️ 正在加载 YOLOv8 视觉模型...")
    yolo_model = YOLO("../yolov8n-pose.pt")

    print("🧠 正在加载 ST-GCN 大脑权重...")
    stgcn_model = STGCN_ActionClassifier(num_classes=len(CLASSES))
    stgcn_model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    stgcn_model.eval()

    cap = cv2.VideoCapture(INPUT_VIDEO)

    # 获取原视频的参数，用于无损输出
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"🎬 开始处理视频... 总帧数: {total_frames}, 分辨率: {width}x{height}, 帧率: {fps}")

    # 配置视频输出写入器 (mp4v 编码)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    pose_queue = deque(maxlen=MAX_FRAMES)
    current_action = "Buffering (收集特征中)..."
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame_idx += 1

        # 1. YOLO 提取骨架并画在画面上
        results = yolo_model(frame, verbose=False)
        annotated_frame = results[0].plot()

        kpts_numpy = np.zeros((17, 3))
        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            kpts_numpy = results[0].keypoints.data[0].cpu().numpy()

        pose_queue.append(kpts_numpy)

        # 2. 攒满 100 帧后，呼叫 ST-GCN 进行诊断
        if len(pose_queue) == MAX_FRAMES:
            seq_data = np.transpose(np.array(pose_queue), (2, 0, 1))

            # 🚀 吃降压药 (Z-score 归一化)
            coords = seq_data[:2, :, :]
            mean = coords.mean(axis=(1, 2), keepdims=True)
            std = coords.std(axis=(1, 2), keepdims=True) + 1e-5
            seq_data[:2, :, :] = (coords - mean) / std

            input_tensor = torch.tensor(seq_data, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                outputs = stgcn_model(input_tensor)
                _, predicted = torch.max(outputs.data, 1)

                probs = F.softmax(outputs, dim=1)
                confidence = probs[0][predicted.item()].item()

                if confidence > 0.6:
                    current_action = f"{CLASSES[predicted.item()]} ({confidence * 100:.1f}%)"
                else:
                    current_action = "Action unclear..."

        # 3. 将诊断结果作为 HUD (抬显) 绘制在画面上
        # 绘制半透明黑底背景，让文字更清晰
        overlay = annotated_frame.copy()
        cv2.rectangle(overlay, (10, 10), (700, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)

        cv2.putText(annotated_frame, f"AI Action: {current_action}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(annotated_frame, f"Processing: {frame_idx}/{total_frames} frames", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # 4. 写入新视频文件并实时预览
        out.write(annotated_frame)
        cv2.imshow("Processing Video (Press 'q' to stop early)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n🎉 视频处理完成！请查看生成的视频文件: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    process_video()