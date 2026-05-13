
# 智能健身私教 APP 完整流程

## 总览：4 阶段流水线

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌──────────────┐
│  阶段 1     │    │     阶段 2       │    │     阶段 3      │    │    阶段 4    │
│ 姿态估计    │ →  │   动作识别       │ →  │   质量评估       │ →  │  反馈展示    │
│ YOLOv8-Pose │    │ Deep Res-STGCN   │    │ 4 个专用分析器   │    │ GUI + 语音   │
│ ~15ms/帧    │    │ 100帧 → 1次推理  │    │ 逐帧实时         │    │ 实时刷新     │
└─────────────┘    └──────────────────┘    └─────────────────┘    └──────────────┘
```

---

## 详细流程：逐环节衔接

### 阶段 1：姿态估计（每帧执行）

```
摄像头 (30 FPS)
  │
  ▼
cv2.VideoCapture(0)                    ← 打开摄像头
  │
  ▼
cv2.flip(frame, 1)                     ← 水平镜像（自拍模式）
  │
  ▼
YOLO("yolov8n-pose.pt")(frame)        ← 推理 → 17个关键点 (x, y, conf)
  │
  ├──→ results[0].plot()              ← 画骨架线 → 给 GUI 显示
  │
  └──→ results[0].keypoints.data[0]   ← (17, 3) numpy数组 [x, y, conf]
         │
         ▼
    frames_buffer.append(kpts)         ← 推入100帧滑动窗口
```

**输出**：每帧 17 个关键点坐标，追加到 `deque(maxlen=100)`

---

### 阶段 2：动作识别（每攒满 100 帧触发）

```
frames_buffer (100帧 × 17关节点 × 3通道)
  │
  ▼
np.transpose → (3, 100, 17)           ← 转为 (C, T, V) 格式
  │
  ▼
Z-score 归一化                          ← coords[:2] 做归一化
  (coords - mean) / std
  │
  ▼
torch.tensor → (1, 3, 100, 17)        ← 加 batch 维度
  │
  ▼
DeepResSTGCN.forward()                 ← 4层图卷积 + 残差
  │
  ▼
F.softmax(outputs)                     ← 输出 4 类概率
  │
  ▼
confidence > 0.6 ?                     ← 置信度阈值防抖
  │
  ├── YES → current_action = "深蹲 (85.3%)"
  │
  └── NO  → 保持上一次识别结果
```

**输出**：`current_action` 字符串，如 `"深蹲 (Squats) (85.3%)"`

---

### 阶段 3：质量评估（每帧执行，根据识别结果路由）

```
current_action 字符串
  │
  ├── 包含 "深蹲"   → SquatAnalyzer.update(hip, knee, ankle)
  │                        │
  │                        ├── calculate_angle(髋, 膝, 踝) → 膝关节角度
  │                        ├── 状态机: up → down → up
  │                        ├── 检测: 膝盖是否过脚尖 (x轴偏移 > 40px)
  │                        └── 判定: 最低角度 > 110° → "Too shallow!"
  │                                 最低角度 ≤ 100° → "Perfect Squat!"
  │
  ├── 包含 "俯卧撑" → PushupAnalyzer.update(shoulder, elbow, wrist)
  │                        │
  │                        ├── calculate_angle(肩, 肘, 腕) → 肘关节角度
  │                        ├── 状态机: up → down → up
  │                        └── 判定: 最低角度 > 100° → "Too shallow!"
  │                                 最低角度 ≤ 80°  → "Good Pushup!"
  │
  ├── 包含 "引体向上" → PullupAnalyzer.update(shoulder, elbow, wrist, nose_y)
  │                        │
  │                        ├── calculate_angle(肩, 肘, 腕) → 肘关节角度
  │                        ├── chin_over_bar = wrist[1] < nose_y
  │                        └── 判定: 下巴过杠 + 肘角 ≥ 155° → "Good Pullup!"
  │
  └── 包含 "仰卧起坐" → SitupAnalyzer.update(shoulder, hip, knee)
                           │
                           ├── calculate_angle(肩, 髋, 膝) → 躯干屈曲角
                           ├── 状态机: down → up → down
                           └── 判定: 最大角 < 80°   → "Full Situp!"
                                    最大角 ≥ 80°   → "Partial rep"
```

**每个分析器输出**：`(count, angle, feedback_msg)`

---

### 阶段 4：反馈展示（每帧刷新）

```
三个输出流并行：
  │
  ├── update_frame  → QImage(RGB)      → video_label.setPixmap()
  │     骨架标注帧                         左侧视频画面
  │
  ├── update_action → status_text       → action_label.setText()
  │     "AI 实时识别: 深蹲 (85.3%)"        左侧文本标签
  │     "正在捕获动作... (45/100 帧)"
  │
  └── update_angle  → knee_angle        → plot_curve.setData()
        实时角度值                          右侧动态折线图 (0-180°)

OpenCV 叠加层（直接画在帧上）：
  ├── cv2.putText("Count: 5")           ← 左上角黄色大字
  └── cv2.putText("Msg: Perfect!")      ← 绿色/红色文字
```

---

## 时序图：关键帧视角

```
时间 →  ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
帧号     │  1  │  2  │ ... │ 99  │ 100 │ 101 │ 102 │ ... │
        ├─────┼─────┼─────┼─────┼─────┼─────┼─────┼─────┤
YOLO    │  ✓  │  ✓  │  ✓  │  ✓  │  ✓  │  ✓  │  ✓  │     │ ← 每帧都跑
缓冲    │  +1  │  +1  │  +1  │  +1  │ 100  │ 100  │ 100  │     │ ← 滑动窗口
ST-GCN  │  —  │  —  │  —  │  —  │  ✓   │  ✓   │  ✓   │     │ ← 第100帧起每帧推理
分析器  │  —  │  —  │  —  │  —  │  ✓   │  ✓   │  ✓   │     │ ← 识别后才路由
反馈    │  —  │  —  │  —  │  —  │  ✓   │  ✓   │  ✓   │     │
        └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
        ←──── 冷启动 100 帧 (~3秒) ────→←── 实时运行 ──→
```

---

## 当前各分析器：输入 → 计算 → 输出

| 分析器 | 输入关键点 | 计算角度 | 状态机判断 | 纠错检测 |
|--------|-----------|---------|-----------|---------|
| **SquatAnalyzer** | 髋(12), 膝(14), 踝(16) | 膝关节角度 | ≤100°=down, ≥160°=up | 膝盖超脚尖 (x偏移>40px) |
| **PushupAnalyzer** | 肩(6), 肘(8), 腕(10) | 肘关节角度 | ≤80°=down, ≥155°=up | 最低角度>100°=浅 |
| **PullupAnalyzer** | 肩(6), 肘(8), 腕(10), 鼻(0) | 肘关节角度 + 腕鼻Y坐标 | 腕Y<鼻Y=up, ≥155°=down | 无额外检测 |
| **SitupAnalyzer** | 肩(6), 髋(12), 膝(14) | 躯干屈曲角 | ≤70°=up, ≥140°=down | 最大角≥80°=浅 |

---

## 当前瓶颈总结

1. **冷启动延迟**：前 100 帧（~3秒）无法识别动作
2. **单角度评估**：每个动作只看 1 个关节角，遗漏大量质量信息
3. **只用右侧关节**：SquatAnalyzer 用 12-14-16（右髋-右膝-右踝），不管左侧
4. **反馈太粗**：只有 "Too shallow" / "Perfect"，没有具体数值和纠错建议
5. **无运动节奏分析**：不检测动作速度、离心/向心阶段比例
6. **无历史统计**：没有 rep-by-rep 质量趋势图
6. **无历史统计**：没有 rep-by-rep 质量趋势图
7. **置信度硬阈值**：0.6 一刀切，低置信度时静默保持旧结果

---

## 改进记录（2026-05-05）

### 1. 摄像头延迟启动

**问题**：程序启动时立即打开摄像头，即使用户还未点击开始。

**修改**（`ultimate_app.py`）：
- `VideoThread.__init__`：初始模式从 `"camera"` 改为 `"idle"`（第747行）
- `set_video_source`：切换到摄像头源时，模式设为 `"idle"` 而非 `"camera"`
- `set_monitoring`：点击开始时才将模式切为 `"camera"` 并设置 `_source_changed = True` 触发摄像头打开；停止时将模式切为 `"idle"` 并释放摄像头
- `run()` 源切换逻辑：idle 模式下释放 cap 后跳过打开新源
- `run()` 新增 idle 模式处理：`_time.sleep(0.1)` 防止空转

**效果**：
```
启动 → 显示 UI，摄像头关闭
点击「开始分析」→ 打开摄像头，启动 AI 分析
点击「停止分析」→ 关闭摄像头，回到待机
选择视频文件 → 独立处理，与摄像头互不干扰
```

---

### 2. UI 文案优化

**修改**：全局替换
- `"开始监测"` → `"开始分析"`
- `"停止监测"` → `"停止分析"`

涉及按钮文本、Tooltip、状态栏消息、待机提示等共 9 处。

---

### 3. 视频末尾最后一 rep 计数丢失修复

**问题**：四个动作分析器使用防抖计数器（DEBOUNCE=3~5帧连续确认）来判定状态转换。例如深蹲需要连续 5 帧膝盖角度 > 145° 才确认从"下蹲"回到"站立"并计数+1。当视频恰好在 rep 完成瞬间结束，剩余帧数不足以让防抖计数器达到阈值，导致最后一个 rep 的计数丢失。

**根本原因**：
```
视频最后几帧：
Frame N-3: knee=143° (< 145, _state_frames 重置为 0)
Frame N-2: knee=150° (> 145, _state_frames = 1)
Frame N-1: knee=155° (> 145, _state_frames = 2)
Frame N:   knee=160° (> 145, _state_frames = 3) → END → 差 2 帧才能触发 count++
```

**修改**：

为每个分析器添加 `finalize()` 方法：
```python
# SquatAnalyzer / PushupAnalyzer（rep 在 "up" 状态完成）
def finalize(self):
    if self.state == "down" and self._state_frames > 0:
        self.state = "up"
        self._state_frames = 0
        self.count += 1
        quality = self._calc_quality()
        self.rep_history.append({"rep": self.count, "quality": quality})
        return {"rep": self.count, "quality": quality}
    return None

# PullupAnalyzer / SitupAnalyzer（rep 在 "down" 状态完成）
def finalize(self):
    if self.state == "up" and self._state_frames > 0:
        self.state = "down"
        self._state_frames = 0
        self.count += 1
        ...
```

在 `VideoThread` 中添加 `_finalize_analyzers()` 辅助方法，在视频处理阶段2循环结束后调用：
- 主阶段2循环后（第1142行）
- 回退检测（fallback）循环内每个动作尝试后（第1173行）

---

### 4. 回放时计数不一致修复

**问题**：分析完成后显示 5 次，但点击「开始分析」回放时，计数从 0 递增到 4 就停止了，且历史表只有 4 条记录。

**根本原因**：

`_stored_frames` 中的每帧 metrics 是在逐帧处理阶段（阶段2）就保存的快照。`finalize()` 在循环结束后才调用，虽然更新了分析器内部的 `count` 和 `rep_history`，但已存入 `_stored_frames` 的快照数据未被同步。

回放时发射的就是这些旧快照：
- `count` 最大值为 4（旧值）
- `rep_just_completed` 从未为 True（第5次未标记）
- `rep_history` 没有第5次的记录

**修改**（`_finalize_analyzers()` 调用后）：

仅更新**最后一帧**有 metrics 的帧，同步四个字段：
```python
for fd in reversed(self._stored_frames):
    if fd['metrics'] is not None:
        fd['metrics']['count'] = rep_info['rep']
        fd['metrics']['rep_just_completed'] = True
        old_history = list(fd['metrics'].get('rep_history', [])[-9:])
        old_history.append(rep_info)
        fd['metrics']['rep_history'] = old_history
        fd['metrics']['quality_score'] = rep_info['quality']
        break  # 仅更新最后一帧，保证计数正常递增
```

**效果**：回放时计数 0→1→2→3→4 正常递增，到最后一帧显示 5 并弹出第5次的历史记录和质量分。

---

### 改进文件清单

| 文件 | 涉及修改 |
|------|---------|
| `ultimate_app.py` | 摄像头延迟启动、文案优化、finalize 机制、存储帧同步 |
| `APP_FLOW.md` | 本改进记录 |
