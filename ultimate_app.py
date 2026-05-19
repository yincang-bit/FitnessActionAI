import sys
import os
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from ultralytics import YOLO
from PySide6.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout,
                               QHBoxLayout, QWidget, QPushButton,
                               QTableWidget, QTableWidgetItem, QHeaderView,
                               QFileDialog, QProgressBar)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QLocale
from PySide6.QtGui import QImage, QPixmap, QFont, QColor
from PySide6.QtTextToSpeech import QTextToSpeech


# ==========================================
# 1. 统一评估数据结构
# ==========================================
from dataclasses import dataclass, field

@dataclass
class ExerciseMetrics:
    """所有分析器的统一返回格式"""
    count: int = 0
    phase: str = "up"               # "up" / "down"
    primary_angle: float = 180.0    # 主角度（兼容旧信号）
    angle_dict: dict = field(default_factory=dict)      # {"R_膝角": 95.3, ...}
    symmetry_score: float = 100.0   # 0-100 左右对称
    quality_score: float = 0.0      # 0-100 整体质量
    feedback_msg: str = ""          # 纠错文字
    feedback_level: str = "good"    # "good" / "warning" / "correction"
    rep_just_completed: bool = False
    rep_history: list = field(default_factory=list)     # [{rep,quality,issues},...]
# ==========================================
# 2. 语音播报模块
# ==========================================
class VoiceAnnouncer(QObject):
    """异步语音播报器，使用系统内置 TTS（Windows SAPI5）。

    三级优先级 + 同优先级不打断：
      p=2  纠错 —— 打断 p<2 的消息；但如果正在说纠错，只更新队列不打断
      p=1  计数/动作 —— 正常排队
      p=0  空闲才说 —— 未使用
    """

    def __init__(self):
        super().__init__()
        self._tts = QTextToSpeech()
        self._queue = []              # list of (text, priority)
        self._speaking = False
        self._current_priority = 0
        self.enabled = True
        self._last_spoken = {}
        self._last_action = ""
        self._last_rep_num = 0

        for voice in self._tts.availableVoices():
            locale = voice.locale()
            if locale.language() == QLocale.Language.Chinese:
                self._tts.setVoice(voice)
                break

        self._tts.setRate(-0.1)
        self._tts.setVolume(1.0)
        self._tts.stateChanged.connect(self._on_state_changed)

    def enqueue(self, text, priority=1):
        if not self.enabled or not text:
            return
        now = time.time()
        last = self._last_spoken.get(text, 0)
        if now - last < 3.0:
            return
        self._last_spoken[text] = now

        if priority == 2:
            if self._speaking and self._current_priority >= 2:
                # 正在说纠错，不要打断，但把队列里待播的换成最新的纠错
                self._queue = [(text, priority)]
                return
            # 打断低优先级，清空队列，立即说
            self._queue.clear()
            try:
                self._tts.stop()
            except Exception:
                pass
            self._speaking = False
            self._current_priority = 0
        elif priority == 0:
            if self._queue or self._speaking:
                return

        self._queue.append((text, priority))
        self._process()

    def announce_correction(self, text):
        self.enqueue(text, priority=2)

    def announce_rep(self, rep_num, quality):
        if rep_num == self._last_rep_num:
            return
        self._last_rep_num = rep_num
        self.enqueue(f"第{rep_num}个，质量{quality}分", priority=1)

    def announce_action(self, action_name):
        if action_name and action_name != self._last_action:
            self._last_action = action_name
            self.enqueue(f"检测到{action_name}", priority=1)

    def reset_action(self):
        self._last_action = ""

    def _process(self):
        if self._speaking or not self._queue:
            return
        text, pri = self._queue.pop(0)
        self._speaking = True
        self._current_priority = pri
        try:
            self._tts.say(text)
        except Exception:
            self._speaking = False
            self._current_priority = 0
            self._process()

    def _on_state_changed(self, state):
        if state == QTextToSpeech.State.Ready:
            self._speaking = False
            self._current_priority = 0
            self._process()

    def shutdown(self):
        try:
            self._tts.stop()
        except Exception:
            pass
        self._queue.clear()
        self._speaking = False
        self._current_priority = 0


# ==========================================
# 3. 动作评估逻辑
# ==========================================
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0: return 0.0
    cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


class SquatAnalyzer:
    """深蹲质量分析 — 5指标：R/L膝角、R/L髋角、膝超脚尖"""

    def __init__(self):
        self._knee_smooth = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.state = "up"
        self.count = 0
        self.rep_history = []
        self.min_knee_R = 180; self.min_knee_L = 180
        self.min_hip_R = 180;   self.min_hip_L = 180
        self.max_toe_R = 0;     self.max_toe_L = 0
        self._state_frames = 0
        self._last_kpts = None
        self._stale = {}
        self._knee_smooth.clear()

    def update(self, kpts_xy, kpts_conf):
        """kpts_xy: (17,3), kpts_conf: (17,)"""
        DEBOUNCE = 5

        def get(idx):
            if kpts_conf[idx] < 0.5:
                if self._last_kpts is not None:
                    s = self._stale.get(idx, 0)
                    if s < 3:
                        self._stale[idx] = s + 1
                        return self._last_kpts[idx].copy()
                return None
            self._stale[idx] = 0
            return kpts_xy[idx].copy()

        r_hip, r_knee, r_ankle = get(12), get(14), get(16)
        l_hip, l_knee, l_ankle = get(11), get(13), get(15)
        r_sho, l_sho = get(6), get(5)

        if self._last_kpts is None:
            self._last_kpts = kpts_xy.copy()

        knee_R = calculate_angle(r_hip, r_knee, r_ankle) if all([r_hip is not None, r_knee is not None, r_ankle is not None]) else 180
        knee_L = calculate_angle(l_hip, l_knee, l_ankle) if all([l_hip is not None, l_knee is not None, l_ankle is not None]) else knee_R
        hip_R = calculate_angle(r_sho, r_hip, r_knee) if all([r_sho is not None, r_hip is not None, r_knee is not None]) else 90
        hip_L = calculate_angle(l_sho, l_hip, l_knee) if all([l_sho is not None, l_hip is not None, l_knee is not None]) else hip_R
        toe_R = abs(r_knee[0] - r_ankle[0]) if (r_knee is not None and r_ankle is not None) else 0
        toe_L = abs(l_knee[0] - l_ankle[0]) if (l_knee is not None and l_ankle is not None) else 0
        avg_knee = (knee_R + knee_L) / 2
        knee_sym = abs(knee_R - knee_L)

        # 滑动窗口平滑，消除YOLO关键点抖动
        self._knee_smooth.append(avg_knee)
        smooth_knee = float(np.mean(self._knee_smooth)) if self._knee_smooth else avg_knee

        self._last_kpts = kpts_xy.copy()

        # ── 状态机（用平滑角度做决策，原始角度用于显示）──
        DOWN_THRESH = 120
        UP_THRESH = 145
        PERFECT_DEPTH = 95
        feedbacks = []
        rep_done = False

        if self.state == "up" and smooth_knee < DOWN_THRESH:
            self._state_frames += 1
            if self._state_frames >= DEBOUNCE:
                self.state = "down"
                self._state_frames = 0
                self.min_knee_R = knee_R; self.min_knee_L = knee_L
                self.min_hip_R = hip_R;   self.min_hip_L = hip_L
                self.max_toe_R = toe_R;   self.max_toe_L = toe_L
        elif self.state == "up":
            self._state_frames = 0  # 直接归零，不递减（避免计数器拉扯）

        if self.state == "down":
            if knee_R < self.min_knee_R: self.min_knee_R = knee_R
            if knee_L < self.min_knee_L: self.min_knee_L = knee_L
            if hip_R < self.min_hip_R:   self.min_hip_R = hip_R
            if hip_L < self.min_hip_L:   self.min_hip_L = hip_L
            if toe_R > self.max_toe_R:   self.max_toe_R = toe_R
            if toe_L > self.max_toe_L:   self.max_toe_L = toe_L

            if knee_sym > 12:
                side = "右" if knee_R > knee_L else "左"
                feedbacks.append(f"{side}侧屈膝不足，注意对称")
            if max(toe_R, toe_L) > 50:
                feedbacks.append("膝盖超脚尖，臀部后坐")

            if smooth_knee > UP_THRESH:
                self._state_frames += 1
                if self._state_frames >= DEBOUNCE:
                    self.state = "up"
                    self._state_frames = 0
                    self.count += 1
                    rep_done = True
                    quality = self._calc_quality()
                    self.rep_history.append({"rep": self.count, "quality": quality})
                    if len(self.rep_history) > 50:
                        self.rep_history.pop(0)
            else:
                self._state_frames = 0  # 直接归零

        # ── 纠错文字 ──
        if self.state == "up" and not rep_done:
            main_fb = "准备下蹲，背部挺直"
            fb_level = "good"
        elif self.state == "down":
            # 给出具体纠错
            if avg_knee > PERFECT_DEPTH:
                main_fb = f"下蹲不足！目标≤{PERFECT_DEPTH}° (当前{int(avg_knee)}°)"
                fb_level = "correction"
            elif knee_sym > 12:
                main_fb = feedbacks[0] if feedbacks else "保持稳定"
                fb_level = "warning"
            elif max(toe_R, toe_L) > 50:
                main_fb = "膝盖超脚尖！重心后移"
                fb_level = "correction"
            else:
                main_fb = f"深度良好，保持 ({int(avg_knee)}°)"
                fb_level = "good"
        else:  # rep just completed
            q = self.rep_history[-1]["quality"] if self.rep_history else 0
            if q >= 85:
                main_fb = f"完美！质量分 {q}/100"
                fb_level = "good"
            elif q >= 60:
                main_fb = f"还行，注意改善深度 (质量分{q})"
                fb_level = "warning"
            else:
                main_fb = f"动作需改善！目标深度≤{PERFECT_DEPTH}° (质量分{q})"
                fb_level = "correction"

        return ExerciseMetrics(
            count=self.count,
            phase=self.state,
            primary_angle=avg_knee,
            angle_dict={"R_膝": knee_R, "L_膝": knee_L, "R_髋": hip_R, "L_髋": hip_L, "对称差": knee_sym},
            symmetry_score=max(0, 100 - knee_sym * 5),
            quality_score=self.rep_history[-1]["quality"] if self.rep_history else 0,
            feedback_msg=main_fb,
            feedback_level=fb_level,
            rep_just_completed=rep_done,
            rep_history=list(self.rep_history[-10:]),
        )

    def finalize(self):
        """视频结束时强制完成进行中的动作（防止最后一rep因debounce丢失）"""
        if self.state == "down" and self._state_frames > 0:
            self.state = "up"
            self._state_frames = 0
            self.count += 1
            quality = self._calc_quality()
            self.rep_history.append({"rep": self.count, "quality": quality})
            return {"rep": self.count, "quality": quality}
        return None

    def _calc_quality(self):
        # 移除了像素级「膝超脚尖」指标（不同分辨率/角度不可比）
        PERFECT, MIN_OK = 80, 140
        worst_depth = max(self.min_knee_R, self.min_knee_L)
        if worst_depth <= PERFECT: depth_s = 100
        elif worst_depth >= MIN_OK: depth_s = 0
        else: depth_s = (MIN_OK - worst_depth) / (MIN_OK - PERFECT) * 100

        knee_diff = abs(self.min_knee_R - self.min_knee_L)
        if knee_diff <= 15:   sym_s = 100
        elif knee_diff >= 35: sym_s = 0
        else:                 sym_s = (35 - knee_diff) / 20 * 100

        return int(0.6 * depth_s + 0.4 * sym_s)


# ==========================================
# 2. Deep Res-STGCN (95.69% — 4层 + 残差 + 自适应邻接 + 时序下采样)
# ==========================================
CLASSES = ["深蹲 (Squats)", "俯卧撑 (Pushups)", "引体向上 (Pullups)", "仰卧起坐 (Situps)"]


def get_adjacency_matrix():
    num_node = 17
    A = np.zeros((num_node, num_node))
    edges = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
             (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
    for i, j in edges:
        A[i, j] = 1; A[j, i] = 1
    A += np.eye(num_node)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


class DeepResSTGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1, dropout=0.4):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))
        self.gcn  = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1  = nn.BatchNorm2d(out_c)
        self.tcn  = nn.Conv2d(out_c, out_c, kernel_size=(9, 1),
                              stride=(stride, 1), padding=(4, 0))
        self.bn2     = nn.BatchNorm2d(out_c)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        if in_c != out_c or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_c))
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        res = self.residual(x)
        A_eff = self.A + self.A_adapt
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), A_eff)))
        x = self.bn2(self.dropout(self.tcn(x)))
        return self.relu(x + res)


class DeepResSTGCN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = DeepResSTGCN_Block(3,   64,  A, stride=1)   # T=100
        self.block2 = DeepResSTGCN_Block(64,  64,  A, stride=2)   # T=50
        self.block3 = DeepResSTGCN_Block(64,  128, A, stride=1)   # T=50
        self.block4 = DeepResSTGCN_Block(128, 128, A, stride=2)   # T=25
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 俯卧撑分析器 ──────────────────────────────
class PushupAnalyzer:
    """俯卧撑质量分析 — 4指标：R/L肘角、髋下沉、身体直线"""

    def __init__(self):
        self._elbow_smooth = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.state = "up"
        self.count = 0
        self.rep_history = []
        self.min_elbow_R = 180; self.min_elbow_L = 180
        self.max_hip_sag = 0
        self._state_frames = 0
        self._last_kpts = None
        self._stale = {}
        self._elbow_smooth.clear()

    def update(self, kpts_xy, kpts_conf):
        DEBOUNCE = 3
        DOWN_THRESH = 110
        UP_THRESH = 145
        PERFECT_DEPTH = 85

        def get(idx):
            if kpts_conf[idx] < 0.5:
                if self._last_kpts is not None:
                    s = self._stale.get(idx, 0)
                    if s < 3: self._stale[idx] = s + 1; return self._last_kpts[idx].copy()
                return None
            self._stale[idx] = 0
            return kpts_xy[idx].copy()

        r_sho, r_elb, r_wri = get(6), get(8), get(10)
        l_sho, l_elb, l_wri = get(5), get(7), get(9)
        r_hip, l_hip = get(12), get(11)
        r_ank, l_ank = get(16), get(15)

        if self._last_kpts is None:
            self._last_kpts = kpts_xy.copy()

        elbow_R = calculate_angle(r_sho, r_elb, r_wri) if all(x is not None for x in [r_sho, r_elb, r_wri]) else 180
        elbow_L = calculate_angle(l_sho, l_elb, l_wri) if all(x is not None for x in [l_sho, l_elb, l_wri]) else elbow_R
        avg_elbow = (elbow_R + elbow_L) / 2
        elbow_sym = abs(elbow_R - elbow_L)

        # 滑动窗口平滑
        self._elbow_smooth.append(avg_elbow)
        smooth_elbow = float(np.mean(self._elbow_smooth)) if self._elbow_smooth else avg_elbow

        # 髋下沉：髋中点偏离肩-踝连线的距离
        hip_sag = 0
        if all(x is not None for x in [r_sho, r_hip, r_ank]):
            sho = np.array(r_sho[:2]); hip = np.array(r_hip[:2]); ank = np.array(r_ank[:2])
            line = ank - sho
            line_norm = np.linalg.norm(line) + 1e-5
            hip_sag = abs(np.cross(line, hip - sho)) / line_norm

        self._last_kpts = kpts_xy.copy()

        # ── 状态机 ──
        feedbacks = []
        rep_done = False

        if self.state == "up" and smooth_elbow < DOWN_THRESH:
            self._state_frames += 1
            if self._state_frames >= DEBOUNCE:
                self.state = "down"
                self._state_frames = 0
                self.min_elbow_R = elbow_R; self.min_elbow_L = elbow_L
                self.max_hip_sag = hip_sag
        elif self.state == "up":
            self._state_frames = 0

        if self.state == "down":
            if elbow_R < self.min_elbow_R: self.min_elbow_R = elbow_R
            if elbow_L < self.min_elbow_L: self.min_elbow_L = elbow_L
            if hip_sag > self.max_hip_sag: self.max_hip_sag = hip_sag

            if elbow_sym > 12:
                side = "右" if elbow_R > elbow_L else "左"
                feedbacks.append(f"{side}臂屈曲不足，注意对称")
            if hip_sag > 35:
                feedbacks.append("臀部塌陷，收紧核心")

            if smooth_elbow > UP_THRESH:
                self._state_frames += 1
                if self._state_frames >= DEBOUNCE:
                    self.state = "up"
                    self._state_frames = 0
                    self.count += 1
                    rep_done = True
                    quality = self._calc_quality()
                    self.rep_history.append({"rep": self.count, "quality": quality})
                    if len(self.rep_history) > 50: self.rep_history.pop(0)
            else:
                self._state_frames = 0

        if self.state == "up" and not rep_done:
            main_fb = "准备，身体成直线"
            fb_level = "good"
        elif self.state == "down":
            if avg_elbow > PERFECT_DEPTH:
                main_fb = f"俯卧深度不足！目标≤{PERFECT_DEPTH}° (当前{int(avg_elbow)}°)"
                fb_level = "correction"
            elif hip_sag > 35:
                main_fb = "臀部下沉！收紧核心"
                fb_level = "correction"
            elif elbow_sym > 12:
                main_fb = feedbacks[0] if feedbacks else "保持稳定"
                fb_level = "warning"
            else:
                main_fb = f"深度良好 ({int(avg_elbow)}°)"
                fb_level = "good"
        else:
            q = self.rep_history[-1]["quality"] if self.rep_history else 0
            if q >= 85:
                main_fb = f"完美！质量分 {q}/100"
                fb_level = "good"
            elif q >= 60:
                main_fb = f"还行，注意深度 (质量分{q})"
                fb_level = "warning"
            else:
                main_fb = f"动作需改善！目标≤{PERFECT_DEPTH}° (质量分{q})"
                fb_level = "correction"

        return ExerciseMetrics(
            count=self.count, phase=self.state, primary_angle=avg_elbow,
            angle_dict={"R_肘": elbow_R, "L_肘": elbow_L, "髋沉": hip_sag, "对称差": elbow_sym},
            symmetry_score=max(0, 100 - elbow_sym * 5),
            quality_score=self.rep_history[-1]["quality"] if self.rep_history else 0,
            feedback_msg=main_fb, feedback_level=fb_level,
            rep_just_completed=rep_done,
            rep_history=list(self.rep_history[-10:]),


        )

    def finalize(self):
        """视频结束时强制完成进行中的动作"""
        if self.state == "down" and self._state_frames > 0:
            self.state = "up"
            self._state_frames = 0
            self.count += 1
            quality = self._calc_quality()
            self.rep_history.append({"rep": self.count, "quality": quality})
            return {"rep": self.count, "quality": quality}
        return None

    def _calc_quality(self):
        # 移除了像素级「髋下沉」指标
        PERFECT, MIN_OK = 85, 130
        worst_elbow = max(self.min_elbow_R, self.min_elbow_L)
        if worst_elbow <= PERFECT: depth_s = 100
        elif worst_elbow >= MIN_OK: depth_s = 0
        else: depth_s = (MIN_OK - worst_elbow) / (MIN_OK - PERFECT) * 100
        diff = abs(self.min_elbow_R - self.min_elbow_L)
        if diff <= 20:   sym_s = 100
        elif diff >= 45: sym_s = 0
        else:            sym_s = (45 - diff) / 25 * 100
        return int(0.6 * depth_s + 0.4 * sym_s)


# ── 引体向上分析器 ──────────────────────────────
class PullupAnalyzer:
    """引体向上计数 + 质量 — 肘角直臂↔屈臂，宽阈值不丢计"""

    # 固定宽松阈值：确认是引体后，只需检测手臂从直变弯再变直
    PULL_THRESH = 135   # 肘角 < 135° 进入屈臂（上拉）
    LOWER_THRESH = 145  # 肘角 > 145° 回到直臂（下放），计一次

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "down"
        self.count = 0
        self.rep_history = []
        self.min_elbow_R = 180; self.min_elbow_L = 180
        self.hip_x_vals = []
        self._state_frames = 0
        self._last_kpts = None
        self._stale = {}

    def update(self, kpts_xy, kpts_conf):
        DEBOUNCE = 2

        def get(idx):
            if kpts_conf[idx] < 0.5:
                if self._last_kpts is not None:
                    s = self._stale.get(idx, 0)
                    if s < 3: self._stale[idx] = s + 1; return self._last_kpts[idx].copy()
                return None
            self._stale[idx] = 0
            return kpts_xy[idx].copy()

        r_sho, r_elb, r_wri = get(6), get(8), get(10)
        l_sho, l_elb, l_wri = get(5), get(7), get(9)
        r_hip = get(12)

        if self._last_kpts is None:
            self._last_kpts = kpts_xy.copy()

        elbow_R = calculate_angle(r_sho, r_elb, r_wri) if all(x is not None for x in [r_sho, r_elb, r_wri]) else 180
        elbow_L = calculate_angle(l_sho, l_elb, l_wri) if all(x is not None for x in [l_sho, l_elb, l_wri]) else elbow_R
        avg_elbow = (elbow_R + elbow_L) / 2
        elbow_sym = abs(elbow_R - elbow_L)

        if r_hip is not None:
            self.hip_x_vals.append(r_hip[0])
            if len(self.hip_x_vals) > 150: self.hip_x_vals.pop(0)
        sway = np.std(self.hip_x_vals) if len(self.hip_x_vals) > 5 else 0

        self._last_kpts = kpts_xy.copy()

        # ── 状态机 ──
        rep_done = False

        if self.state == "down" and avg_elbow < self.PULL_THRESH:
            self._state_frames += 1
            if self._state_frames >= DEBOUNCE:
                self.state = "up"
                self._state_frames = 0
                self.min_elbow_R = elbow_R; self.min_elbow_L = elbow_L
        elif self.state == "down":
            self._state_frames = 0

        if self.state == "up":
            if elbow_R < self.min_elbow_R: self.min_elbow_R = elbow_R
            if elbow_L < self.min_elbow_L: self.min_elbow_L = elbow_L

            if avg_elbow > self.LOWER_THRESH:
                self._state_frames += 1
                if self._state_frames >= DEBOUNCE:
                    self.state = "down"
                    self._state_frames = 0
                    self.count += 1
                    rep_done = True
                    quality = self._calc_quality()
                    self.rep_history.append({"rep": self.count, "quality": quality})
                    if len(self.rep_history) > 50: self.rep_history.pop(0)
                    self.hip_x_vals = []
            else:
                self._state_frames = 0

        # ── 纠错 ──
        if self.state == "down" and not rep_done:
            main_fb = "准备上拉"
            fb_level = "good"
        elif self.state == "up":
            if sway > 20:
                main_fb = "身体摆动过大，控制核心"
                fb_level = "warning"
            elif elbow_sym > 15:
                main_fb = f"左右不平衡 ({int(elbow_sym)}°差)"
                fb_level = "warning"
            else:
                main_fb = f"肘角 {int(avg_elbow)}°"
                fb_level = "good"
        else:
            q = self.rep_history[-1]["quality"] if self.rep_history else 0
            if q >= 85:
                main_fb = f"完美！质量分 {q}/100"
                fb_level = "good"
            elif q >= 60:
                main_fb = f"还行 (质量分{q})"
                fb_level = "warning"
            else:
                main_fb = f"需改善！幅度不足 (质量分{q})"
                fb_level = "correction"

        return ExerciseMetrics(
            count=self.count, phase=self.state, primary_angle=avg_elbow,
            angle_dict={"R_肘": elbow_R, "L_肘": elbow_L, "摇摆": sway},
            symmetry_score=max(0, 100 - elbow_sym * 5),
            quality_score=self.rep_history[-1]["quality"] if self.rep_history else 0,
            feedback_msg=main_fb, feedback_level=fb_level,
            rep_just_completed=rep_done,
            rep_history=list(self.rep_history[-10:]),
        )

    def finalize(self):
        """视频结束时强制完成进行中的动作"""
        if self.state == "up" and self._state_frames > 0:
            self.state = "down"
            self._state_frames = 0
            self.count += 1
            quality = self._calc_quality()
            self.rep_history.append({"rep": self.count, "quality": quality})
            return {"rep": self.count, "quality": quality}
        return None

    def _calc_quality(self):
        PERFECT_ELBOW, MIN_OK_ELBOW = 70, 130
        worst_elbow = max(self.min_elbow_R, self.min_elbow_L)
        if worst_elbow <= PERFECT_ELBOW: rom_s = 100
        elif worst_elbow >= MIN_OK_ELBOW: rom_s = 0
        else: rom_s = (MIN_OK_ELBOW - worst_elbow) / (MIN_OK_ELBOW - PERFECT_ELBOW) * 100
        diff = abs(self.min_elbow_R - self.min_elbow_L)
        if diff <= 15: sym_s = 100
        elif diff >= 40: sym_s = 0
        else: sym_s = (40 - diff) / 25 * 100
        sway = np.std(self.hip_x_vals) if len(self.hip_x_vals) > 3 else 0
        sway_s = 100 if sway <= 15 else 0 if sway >= 70 else (70 - sway) / 55 * 100
        return int(0.70 * rom_s + 0.15 * sym_s + 0.15 * sway_s)


# ── 仰卧起坐分析器 ──────────────────────────────
class SitupAnalyzer:
    """仰卧起坐计数 + 质量 — 相对变化检测，不依赖绝对值"""
    MIN_DELTA = 15

    def __init__(self):
        self._torso_smooth = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.state = "down"
        self.count = 0
        self.rep_history = []
        self._peak = 0
        self._valley = 180
        self._rom = 45
        self.shoulder_diff_max = 0
        self.knee_angles = []
        self._state_frames = 0
        self._last_kpts = None
        self._stale = {}
        self._torso_smooth.clear()

    def update(self, kpts_xy, kpts_conf):
        DEBOUNCE = 2

        def get(idx):
            if kpts_conf[idx] < 0.5:
                if self._last_kpts is not None:
                    s = self._stale.get(idx, 0)
                    if s < 3: self._stale[idx] = s + 1; return self._last_kpts[idx].copy()
                return None
            self._stale[idx] = 0
            return kpts_xy[idx].copy()

        r_sho, r_hip, r_knee = get(6), get(12), get(14)
        l_sho, l_hip, l_knee = get(5), get(11), get(13)

        if self._last_kpts is None:
            self._last_kpts = kpts_xy.copy()

        torso = calculate_angle(r_sho, r_hip, r_knee) if all(x is not None for x in [r_sho, r_hip, r_knee]) else 90
        self._torso_smooth.append(torso)
        smooth_torso = float(np.mean(self._torso_smooth)) if self._torso_smooth else torso

        sh_diff = abs(l_sho[1] - r_sho[1]) if (l_sho is not None and r_sho is not None) else 0
        knee_ang = calculate_angle(r_hip, r_knee, [r_knee[0], r_knee[1] - 50]) if (r_hip is not None and r_knee is not None) else 60
        self.knee_angles.append(knee_ang)
        if len(self.knee_angles) > 200: self.knee_angles.pop(0)
        knee_var = np.var(self.knee_angles) if len(self.knee_angles) > 5 else 0

        self._last_kpts = kpts_xy.copy()

        # ── 状态机（相对变化）──
        rep_done = False
        HYST = 5  # 迟滞，防抖动导致 debounce 重置

        if self.state == "down":
            if smooth_torso > self._peak:
                self._peak = smooth_torso
            if self._peak - smooth_torso >= self.MIN_DELTA:
                self._state_frames += 1
                if self._state_frames >= DEBOUNCE:
                    self.state = "up"
                    self._state_frames = 0
                    self._valley = torso
                    self.shoulder_diff_max = sh_diff
            elif self._peak - smooth_torso < self.MIN_DELTA - HYST:
                self._state_frames = 0

        if self.state == "up":
            if torso < self._valley:
                self._valley = torso
            if sh_diff > self.shoulder_diff_max:
                self.shoulder_diff_max = sh_diff

            if smooth_torso - self._valley >= self.MIN_DELTA:
                self._state_frames += 1
                if self._state_frames >= DEBOUNCE:
                    self.state = "down"
                    self._state_frames = 0
                    self.count += 1
                    rep_done = True
                    self._rom = self._peak - self._valley
                    self._peak = smooth_torso
                    quality = self._calc_quality()
                    self.rep_history.append({"rep": self.count, "quality": quality})
                    if len(self.rep_history) > 50: self.rep_history.pop(0)
                    self.knee_angles = []
            elif smooth_torso - self._valley < self.MIN_DELTA - HYST:
                self._state_frames = 0

        # ── 纠错 ──
        delta = self._peak - self._valley if self._peak > 0 else 0
        if self.state == "down" and not rep_done:
            if delta > 0 and smooth_torso < self._peak - 5:
                main_fb = "继续躺平"
                fb_level = "warning"
            else:
                main_fb = "准备起身"
                fb_level = "good"
        elif self.state == "up":
            if delta < self.MIN_DELTA * 2:
                main_fb = f"幅度偏小 (变化{int(delta)}°)，再起一点！"
                fb_level = "warning"
            else:
                main_fb = f"幅度良好 (变化{int(delta)}°)"
                fb_level = "good"
        else:
            q = self.rep_history[-1]["quality"] if self.rep_history else 0
            if q >= 85:
                main_fb = f"完美！质量分 {q}/100"
                fb_level = "good"
            elif q >= 60:
                main_fb = f"还行，起身幅度不足 (质量分{q})"
                fb_level = "warning"
            else:
                main_fb = f"需改善！起身幅度不足 (质量分{q})"
                fb_level = "correction"

        return ExerciseMetrics(
            count=self.count, phase=self.state, primary_angle=torso,
            angle_dict={"躯干角": torso, "R_肩高": r_sho[1] if r_sho is not None else 0,
                         "L_肩高": l_sho[1] if l_sho is not None else 0, "膝稳": knee_var},
            symmetry_score=max(0, 100 - sh_diff * 3),
            quality_score=self.rep_history[-1]["quality"] if self.rep_history else 0,
            feedback_msg=main_fb, feedback_level=fb_level,
            rep_just_completed=rep_done,
            rep_history=list(self.rep_history[-10:]),
        )

    def finalize(self):
        """视频结束时强制完成进行中的动作"""
        # ROM 足够即视为一次有效动作，不依赖 debounce（防止最后一帧抖动导致漏计）
        if self.state == "up" and self._peak - self._valley >= self.MIN_DELTA:
            self.state = "down"
            self._state_frames = 0
            self.count += 1
            self._rom = self._peak - self._valley
            quality = self._calc_quality()
            self.rep_history.append({"rep": self.count, "quality": quality})
            return {"rep": self.count, "quality": quality}
        return None

    def _calc_quality(self):
        PERFECT_RANGE, MIN_OK_RANGE = 45, 8
        range_deg = self._rom
        if range_deg >= PERFECT_RANGE: rom_s = 100
        elif range_deg <= MIN_OK_RANGE: rom_s = 0
        else: rom_s = (range_deg - MIN_OK_RANGE) / (PERFECT_RANGE - MIN_OK_RANGE) * 100
        # 肩高对称：放宽到30px满分（YOLO关键点固有抖动~15px）
        if self.shoulder_diff_max <= 30: sym_s = 100
        elif self.shoulder_diff_max >= 60: sym_s = 0
        else: sym_s = (60 - self.shoulder_diff_max) / 30 * 100
        knee_var = np.var(self.knee_angles) if len(self.knee_angles) > 3 else 0
        knee_s = 100 if knee_var <= 40 else 0 if knee_var >= 250 else (250 - knee_var) / 210 * 100
        return int(0.5 * rom_s + 0.3 * sym_s + 0.2 * knee_s)


# ==========================================
# 3. 异步视频处理线程
# ==========================================
class VideoThread(QThread):
    """双模式线程: 摄像头实时分析 / 视频文件先处理后回放"""
    update_frame = Signal(QImage)
    update_action = Signal(str)
    update_metrics = Signal(dict)
    update_progress = Signal(int, int)    # (current_frame, total_frames)
    processing_done = Signal()            # 视频处理完毕，可回放
    video_ended = Signal()                # 回放结束

    def __init__(self):
        super().__init__()
        self.running = True
        self.is_monitoring = False


        self.video_source = 0
        self.source_fps = 30

        # 模式: "camera" | "processing" | "playback" | "idle"
        self._mode = "idle"
        self._source_changed = True

        # 预处理结果存储 (视频文件模式)
        self._stored_frames = []    # [{image, metrics, action}, ...]
        self._playback_idx = 0

        print("👁️ 正在加载 YOLOv8 视觉模型...")
        self.yolo_model = YOLO("yolov8s-pose.pt")

        print("正在加载 ST-GCN 大脑权重...")
        self.stgcn_model = DeepResSTGCN(num_classes=len(CLASSES))
        self.stgcn_model.load_state_dict(torch.load("models/stgcn_deep_res_improved.pth", map_location='cpu'))
        self.stgcn_model.eval()

        self.frames_buffer = deque(maxlen=100)
        self._last_valid_kpts_xy = None
        self._last_valid_kpts_conf = None
        self._smoothed_kpts_xy = None   # EMA平滑后的关键点（用于画面显示）
        self._smoothed_kpts_conf = None
        self.squat_analyzer  = SquatAnalyzer()
        self.pushup_analyzer = PushupAnalyzer()
        self.pullup_analyzer = PullupAnalyzer()
        self.situp_analyzer  = SitupAnalyzer()
        self.current_action = "等待开始..."

        # 骨架连线定义 (COCO 17关键点格式)
        self.SKELETON_EDGES = [
            (15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
            (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)
        ]

    def _reset_analyzers(self):
        self.squat_analyzer.reset()
        self.pushup_analyzer.reset()
        self.pullup_analyzer.reset()
        self.situp_analyzer.reset()
        self._smoothed_kpts_xy = None
        self._smoothed_kpts_conf = None

    def _finalize_analyzers(self):
        """强制完成各分析器中进行中的动作，返回 {analyzer_name: {rep, quality}}"""
        finalized = {}
        for name, a in [("squat", self.squat_analyzer),
                        ("pushup", self.pushup_analyzer),
                        ("pullup", self.pullup_analyzer),
                        ("situp", self.situp_analyzer)]:
            r = a.finalize()
            if r:
                finalized[name] = r
        return finalized

    def set_video_source(self, source):
        self.video_source = source
        self._source_changed = True
        self.frames_buffer.clear()
        if isinstance(source, str) and os.path.isfile(source):
            self._mode = "processing"
            self._stored_frames = []
            self._playback_idx = 0
            self.current_action = "处理中..."
            self._reset_analyzers()
        else:
            self._mode = "idle"
            self._stored_frames = []
            self.is_monitoring = False

    def set_monitoring(self, state):
        if self._mode in ("playback", "idle") and self._stored_frames:
            # 视频回放模式: 开始/停止回放
            if state:
                self._playback_idx = 0
                self._mode = "playback"
                self._reset_analyzers()
            else:
                self._mode = "idle"
        else:
            # 摄像头模式: 开始时打开摄像头，停止时关闭
            self.is_monitoring = state
            if state:
                self._mode = "camera"
                self._source_changed = True
                self.frames_buffer.clear()
                self.current_action = "等待开始..."
                self._reset_analyzers()
            else:
                self._mode = "idle"
                self._source_changed = True

    def reset_analyzer(self):
        self._reset_analyzers()

    def start_playback(self):
        """外部调用: 开始回放已处理的视频"""
        if self._stored_frames:
            self._playback_idx = 0
            self._mode = "playback"
            self._reset_analyzers()

    def _run_analyzer(self, kpts_xy=None, kpts_conf=None):
        if kpts_xy is None:
            kpts_xy = self._last_valid_kpts_xy
            kpts_conf = self._last_valid_kpts_conf
        if kpts_xy is None or kpts_conf is None:
            return None
        if "深蹲" in self.current_action:
            return self.squat_analyzer.update(kpts_xy, kpts_conf)
        elif "俯卧撑" in self.current_action:
            return self.pushup_analyzer.update(kpts_xy, kpts_conf)
        elif "引体向上" in self.current_action:
            return self.pullup_analyzer.update(kpts_xy, kpts_conf)
        elif "仰卧起坐" in self.current_action:
            return self.situp_analyzer.update(kpts_xy, kpts_conf)
        return None

    def _run_stgcn(self):
        seq_data = np.transpose(np.array(self.frames_buffer), (2, 0, 1))
        coords = seq_data[:2, :, :]
        mean = coords.mean(axis=(1, 2), keepdims=True)
        std = coords.std(axis=(1, 2), keepdims=True) + 1e-5
        seq_data[:2, :, :] = (coords - mean) / std
        input_tensor = torch.tensor(seq_data, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            outputs = self.stgcn_model(input_tensor)
            _, predicted = torch.max(outputs.data, 1)
            probs = F.softmax(outputs, dim=1)
            confidence = probs[0][predicted.item()].item()
            self.current_action = f"{CLASSES[predicted.item()]} ({confidence * 100:.1f}%)"
            if confidence < 0.6:
                print(f"[DEBUG] ST-GCN 低置信度但仍使用: {self.current_action}")

    def _get_total_reps(self):
        """获取最终总次数（取4个分析器中的最大值）"""
        counts = [
            self.squat_analyzer.count,
            self.pushup_analyzer.count,
            self.pullup_analyzer.count,
            self.situp_analyzer.count,
        ]
        return max(counts)

    def _draw_smooth_skeleton(self, frame, kpts_xy, kpts_conf):
        """EMA平滑关键点并绘制骨架 — 消除YOLO抖动"""
        ALPHA = 0.4  # 平滑系数：0.4×新值 + 0.6×旧值

        if self._smoothed_kpts_xy is None or len(kpts_xy) != len(self._smoothed_kpts_xy):
            self._smoothed_kpts_xy = kpts_xy.copy()
            self._smoothed_kpts_conf = kpts_conf.copy()
        else:
            # 只平滑高置信度关键点，低置信度用旧值
            mask = (kpts_conf > 0.4).reshape(-1, 1)
            self._smoothed_kpts_xy = np.where(mask,
                ALPHA * kpts_xy + (1 - ALPHA) * self._smoothed_kpts_xy,
                self._smoothed_kpts_xy)
            self._smoothed_kpts_conf = kpts_conf.copy()

        sk = self._smoothed_kpts_xy
        sc = self._smoothed_kpts_conf

        # 画连线
        for i, j in self.SKELETON_EDGES:
            if sc[i] > 0.3 and sc[j] > 0.3:
                pt1 = (int(sk[i, 0]), int(sk[i, 1]))
                pt2 = (int(sk[j, 0]), int(sk[j, 1]))
                cv2.line(frame, pt1, pt2, (0, 255, 100), 2, cv2.LINE_AA)

        # 画关键点
        for i in range(len(sk)):
            if sc[i] > 0.3:
                pt = (int(sk[i, 0]), int(sk[i, 1]))
                cv2.circle(frame, pt, 4, (0, 100, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

    def _check_person_size(self, frame, kpts_xy):
        """检测人物在画面中的占比，返回警告文本（空=正常）"""
        if kpts_xy is None or len(kpts_xy) < 5:
            return ""
        fh, fw = frame.shape[:2]
        visible = kpts_xy[(kpts_xy[:, 0] > 0) & (kpts_xy[:, 1] > 0)]
        if len(visible) < 5:
            return ""
        person_h = visible[:, 1].max() - visible[:, 1].min()
        if person_h / fh < 0.25:
            cv2.rectangle(frame, (0, 0), (fw, 42), (0, 0, 255), -1)
            cv2.putText(frame, "Please move closer / 人物过小，请靠近摄像头",
                        (fw // 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            return "人物过小，请靠近摄像头"
        return ""

    def run(self):
        import time as _time
        cap = None
        source_type = "camera"
        frame_interval = 1.0 / 30
        last_frame_time = _time.time()

        while self.running:
            # ── 源切换 ──
            if self._source_changed:
                self._source_changed = False
                if cap is not None:
                    cap.release()
                    cap = None

                if self._mode == "idle":
                    continue

                src = self.video_source
                if isinstance(src, str) and os.path.isfile(src):
                    cap = cv2.VideoCapture(src)
                    if cap.isOpened():
                        source_type = "file"
                        self.source_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                        if self.source_fps <= 0 or self.source_fps > 60:
                            self.source_fps = 30
                        frame_interval = 1.0 / self.source_fps
                    else:
                        self.update_action.emit("❌ 无法打开视频文件")
                        self._mode = "idle"
                        continue
                else:
                    cap = cv2.VideoCapture(0)
                    source_type = "camera"
                    self.source_fps = 30
                    frame_interval = 1.0 / 30

                if not cap.isOpened():
                    self.update_action.emit("❌ 无法打开视频源")
                    continue
                last_frame_time = _time.time()

            # ═══════════════════════════════════════
            # 摄像头模式: 实时逐帧
            # ═══════════════════════════════════════
            if self._mode == "camera":
                ret, frame = cap.read()
                if not ret:
                    _time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)

                results = self.yolo_model(frame, verbose=False)
                annotated = frame.copy()
                kpts_xy_raw, kpts_conf_raw = None, None
                if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
                    kpts_xy_raw = results[0].keypoints.xy[0].cpu().numpy()
                    kpts_conf_raw = results[0].keypoints.conf[0].cpu().numpy()
                    annotated = self._draw_smooth_skeleton(annotated, kpts_xy_raw, kpts_conf_raw)
                else:
                    self._smoothed_kpts_xy = None  # 人体丢失，重置平滑器

                # 人物尺寸检测
                size_warning = self._check_person_size(annotated, kpts_xy_raw)

                if self.is_monitoring:
                    if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
                        kpts_numpy = results[0].keypoints.data[0].cpu().numpy()
                        self.frames_buffer.append(kpts_numpy)
                        if len(self.frames_buffer) >= 100:
                            self._run_stgcn()

                        kpts_xy = results[0].keypoints.xy[0].cpu().numpy()
                        kpts_conf = results[0].keypoints.conf[0].cpu().numpy()
                        if kpts_xy.shape[0] > 16 and kpts_conf.sum() > 5:
                            self._last_valid_kpts_xy = kpts_xy.copy()
                            self._last_valid_kpts_conf = kpts_conf.copy()

                        if len(kpts_xy) > 16 and not size_warning:
                            metrics = self._run_analyzer(kpts_xy, kpts_conf)
                            if metrics:
                                self.update_metrics.emit(metrics.__dict__)

                    base_status = f"AI 实时识别: {self.current_action}" if len(self.frames_buffer) >= 100 \
                        else f"正在捕获动作... ({len(self.frames_buffer)}/100 帧)"
                    status = f"{base_status} | ⚠ {size_warning}" if size_warning else base_status
                    self.update_action.emit(status)
                else:
                    self.update_action.emit("⏸ 待机中 — 站到镜头前并点击「开始分析」")

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                self.update_frame.emit(QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888))
                continue

            # ═══════════════════════════════════════
            # 空闲模式: 摄像头未开启
            # ═══════════════════════════════════════
            if self._mode == "idle":
                _time.sleep(0.1)
                continue

            # ═══════════════════════════════════════════════
            # 视频处理模式: 两阶段
            #   阶段1 — 读取所有帧，YOLO提取关键点，积累ST-GCN缓冲
            #   阶段2 — 动作识别后，用正确分析器重新评分每一帧
            # ═══════════════════════════════════════════════
            if self._mode == "processing":
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.update_progress.emit(0, total)

                # ── 阶段1: 读取全视频，保存关键点 + YOLO标注帧 ──
                raw_data = []   # [(annotated_frame, kpts_xy, kpts_conf), ...]
                for idx in range(total):
                    if not self.running or self._source_changed:
                        break
                    ret, frame = cap.read()
                    if not ret:
                        break

                    results = self.yolo_model(frame, verbose=False)
                    annotated = frame.copy()
                    kpts_xy, kpts_conf = None, None

                    if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
                        kpts_numpy = results[0].keypoints.data[0].cpu().numpy()
                        self.frames_buffer.append(kpts_numpy)
                        kpts_xy = results[0].keypoints.xy[0].cpu().numpy()
                        kpts_conf = results[0].keypoints.conf[0].cpu().numpy()
                        annotated = self._draw_smooth_skeleton(annotated, kpts_xy, kpts_conf)
                        self._check_person_size(annotated, kpts_xy)
                    else:
                        self._smoothed_kpts_xy = None

                    raw_data.append((annotated.copy(),
                                     kpts_xy.copy() if kpts_xy is not None else None,
                                     kpts_conf.copy() if kpts_conf is not None else None))
                    self.update_progress.emit(idx + 1, total)

                # 用户切回摄像头：丢弃已分析帧，直接返回空闲
                if self._source_changed or not self.running:
                    self._mode = "idle"
                    self._stored_frames = []
                    continue

                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # ── 阶段1.5: 识别动作 ──
                if len(self.frames_buffer) < 100 and len(self.frames_buffer) >= 10:
                    # 用第一帧的有效关键点填充，而不是零（零会干扰ST-GCN）
                    pad = self.frames_buffer[0].copy()
                    while len(self.frames_buffer) < 100:
                        self.frames_buffer.append(pad.copy())
                if len(self.frames_buffer) >= 100:
                    self._run_stgcn()
                identified_action = self.current_action

                # 如果识别失败（极短视频），尝试用角度启发式判断
                if "等待" in identified_action or "处理" in identified_action:
                    print(f"[DEBUG] ST-GCN 未能识别动作，使用启发式回退")
                    identified_action = CLASSES[0]  # 默认深蹲（最常见）
                self.update_action.emit(f"🎯 识别结果: {identified_action}，正在逐帧评分...")

                # ── 阶段2: 用已识别的动作重新分析每一帧 ──
                self._reset_analyzers()
                self._last_valid_kpts_xy = None
                self._last_valid_kpts_conf = None
                self.current_action = identified_action
                self._stored_frames = []

                for idx, (annotated, kpts_xy, kpts_conf) in enumerate(raw_data):
                    metrics = None
                    if kpts_xy is not None and kpts_conf is not None \
                       and kpts_xy.shape[0] > 16:
                        # 交给分析器内部的 get() 处理低置信度关键点，不在此处过滤
                        self._last_valid_kpts_xy = kpts_xy
                        self._last_valid_kpts_conf = kpts_conf
                        metrics = self._run_analyzer(kpts_xy, kpts_conf)

                    self._stored_frames.append({
                        'image': annotated,
                        'metrics': metrics.__dict__ if metrics else None,
                        'action': self.current_action,
                    })

                    if (idx + 1) % 50 == 0 or idx == len(raw_data) - 1:
                        self.update_progress.emit(idx + 1, len(raw_data))

                finalized_rep = self._finalize_analyzers()
                # 将finalize结果同步到最后一帧，保证回放时计数/历史表/质量分正确
                if finalized_rep and self._stored_frames:
                    rep_info = list(finalized_rep.values())[0]
                    for fd in reversed(self._stored_frames):
                        if fd['metrics'] is not None:
                            fd['metrics']['count'] = rep_info['rep']
                            fd['metrics']['rep_just_completed'] = True
                            old_history = list(fd['metrics'].get('rep_history', [])[-9:])
                            old_history.append(rep_info)
                            fd['metrics']['rep_history'] = old_history
                            fd['metrics']['quality_score'] = rep_info['quality']
                            break

                # ── 回退检测：如果计数为0，ST-GCN 可能误识别，尝试所有分析器 ──
                if self._get_total_reps() == 0 and raw_data:
                    print(f"[DEBUG] 当前分析器计数=0，尝试回退...")
                    best_action, best_count, best_frames = None, 0, []
                    for fallback_action in CLASSES:
                        self._reset_analyzers()
                        self.current_action = fallback_action
                        test_frames = []
                        for idx, (annotated, kpts_xy, kpts_conf) in enumerate(raw_data):
                            metrics = None
                            if kpts_xy is not None and kpts_conf is not None and kpts_xy.shape[0] > 16:
                                metrics = self._run_analyzer(kpts_xy, kpts_conf)
                            test_frames.append({
                                'image': annotated,
                                'metrics': metrics.__dict__ if metrics else None,
                                'action': fallback_action,
                            })
                        finalized_rep = self._finalize_analyzers()
                        count = self._get_total_reps()
                        if finalized_rep and test_frames:
                            rep_info = list(finalized_rep.values())[0]
                            for fd in reversed(test_frames):
                                if fd['metrics'] is not None:
                                    fd['metrics']['count'] = rep_info['rep']
                                    fd['metrics']['rep_just_completed'] = True
                                    old_history = list(fd['metrics'].get('rep_history', [])[-9:])
                                    old_history.append(rep_info)
                                    fd['metrics']['rep_history'] = old_history
                                    fd['metrics']['quality_score'] = rep_info['quality']
                                    break
                        print(f"  {fallback_action[:6]}: count={count}")
                        if count > best_count:
                            best_count, best_action, best_frames = count, fallback_action, test_frames
                    if best_count > 0 and best_action is not None:
                        self._stored_frames = best_frames
                        self.current_action = best_action
                        print(f"[DEBUG] 回退成功: {best_action} (count={best_count})")

                del raw_data  # 释放阶段1帧缓存，只保留 _stored_frames 用于回放
                self.processing_done.emit()
                if self._stored_frames:
                    self._mode = "idle"
                    total_reps = self._get_total_reps()
                    self.update_action.emit(
                        f"✅ 分析完成 ({len(self._stored_frames)}帧, 共{total_reps}次) — 点击「开始分析」查看回放")
                else:
                    self._mode = "idle"
                    self.update_action.emit("⚠ 未提取到有效帧")
                continue

            # ═══════════════════════════════════════
            # 视频回放模式: 按帧率播放存储结果
            # ═══════════════════════════════════════
            if self._mode == "playback":
                if self._playback_idx >= len(self._stored_frames):
                    self.video_ended.emit()
                    self._mode = "idle"
                    self.update_action.emit("✅ 回放完毕 — 点击「开始分析」可重播")
                    continue

                fd = self._stored_frames[self._playback_idx]
                display_frame = fd['image'].copy()

                if fd['metrics']:
                    self.update_metrics.emit(fd['metrics'])

                self.update_action.emit(
                    f"▶ 回放中 ({self._playback_idx + 1}/{len(self._stored_frames)}) | {fd['action'][:25]}")

                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                self.update_frame.emit(QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888))

                # 按视频帧率播放
                elapsed = _time.time() - last_frame_time
                if elapsed < frame_interval:
                    _time.sleep(max(0, frame_interval - elapsed - 0.002))
                last_frame_time = _time.time()
                self._playback_idx += 1
                continue

            # ═══════════════════════════════════════
            # 空闲模式
            # ═══════════════════════════════════════
            if self._mode == "idle":
                _time.sleep(0.1)
                continue

        if cap is not None:
            cap.release()

    def stop(self):
        self.running = False
        self.wait()


# ==========================================
# 4. 界面组装 (前端 UI)
# ==========================================
class UltimateFitnessApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能健身私教 — 实时质量评估纠错 (Li Zijian)")
        self.resize(1300, 800)
        self._fps_counter = 0
        self._fps_timer = 0

        # ── 全局样式表 ──
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f6fa;
            }
            QLabel#videoLabel {
                border: 3px solid #dcdde1;
                border-radius: 8px;
                background-color: #2d3436;
                color: #dfe6e9;
                font-size: 18px;
            }
            QLabel#actionLabel {
                color: #2d3436;
                padding: 8px;
                font-size: 16px;
                font-weight: bold;
            }
            QLabel#sourceLabel {
                color: #636e72;
                padding: 4px 8px;
                font-size: 12px;
                border: 1px solid #dfe6e9;
                border-radius: 4px;
                background-color: #f8f9fa;
            }
            QPushButton {
                border-radius: 6px;
                padding: 10px 16px;
                font-size: 14px;
                font-weight: bold;
                border: 2px solid transparent;
            }
            QPushButton:hover {
                opacity: 0.9;
            }
            QPushButton:pressed {
                opacity: 0.75;
            }
            QPushButton#startBtn {
                background-color: #00b894;
                color: white;
                border-color: #00a381;
            }
            QPushButton#startBtn:hover { background-color: #00d9a7; }
            QPushButton#startBtn:checked {
                background-color: #e17055;
                border-color: #d63031;
                color: white;
            }
            QPushButton#resetBtn {
                background-color: #dfe6e9;
                color: #2d3436;
                border-color: #b2bec3;
            }
            QPushButton#resetBtn:hover { background-color: #b2bec3; }
            QPushButton#fileBtn {
                background-color: #0984e3;
                color: white;
                border-color: #0773c5;
            }
            QPushButton#fileBtn:hover { background-color: #0a95f5; }
            QPushButton#cameraBtn {
                background-color: #00b894;
                color: white;
                border-color: #00a381;
            }
            QPushButton#cameraBtn:hover { background-color: #00ceaa; }
            QProgressBar {
                border: none;
                border-radius: 6px;
                background-color: #dfe6e9;
                text-align: center;
                font-weight: bold;
                font-size: 13px;
                min-height: 22px;
            }
            QProgressBar::chunk {
                border-radius: 6px;
            }
            QTableWidget {
                border: 1px solid #dcdde1;
                border-radius: 6px;
                gridline-color: #f0f0f0;
                font-size: 13px;
            }
            QTableWidget::item {
                padding: 4px 8px;
            }
            QHeaderView::section {
                background-color: #2d3436;
                color: white;
                font-weight: bold;
                padding: 6px 4px;
                border: none;
            }
            QStatusBar {
                background-color: #2d3436;
                color: #dfe6e9;
                font-size: 12px;
                padding: 2px 8px;
            }
        """)

        main_widget = QWidget()
        main_layout = QHBoxLayout()

        # ── 左侧：视频 + 状态 ──
        left_panel = QWidget()
        left_layout = QVBoxLayout()

        self.video_label = QLabel("正在唤醒双核 AI 引擎...")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(300)

        self.action_label = QLabel("准备就绪...")
        self.action_label.setObjectName("actionLabel")
        self.action_label.setAlignment(Qt.AlignCenter)
        self.action_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))

        # 帧捕获进度条
        self.capture_progress = QProgressBar()
        self.capture_progress.setRange(0, 100)
        self.capture_progress.setValue(0)
        self.capture_progress.setVisible(False)
        self.capture_progress.setFormat("正在捕获动作序列... %v/100 帧")
        self.capture_progress.setStyleSheet(
            "QProgressBar { background-color: #dfe6e9; border-radius: 6px; font-size: 13px; font-weight: bold; color: #2d3436; }"
            "QProgressBar::chunk { background-color: #6c5ce7; border-radius: 6px; }"
        )

        # 按钮栏
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("▶ 开始分析")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setCheckable(True)
        self.start_btn.setToolTip("空格键 快捷开始/停止分析\n开始后 AI 将实时分析你的健身动作")
        self.start_btn.clicked.connect(self.toggle_monitoring)
        self.reset_btn = QPushButton("🔄 重新计数")
        self.reset_btn.setObjectName("resetBtn")
        self.reset_btn.setToolTip("Ctrl+R 重置所有计数和图表")
        self.reset_btn.clicked.connect(self.reset_system)
        self.file_btn = QPushButton("📁 选择视频")
        self.file_btn.setObjectName("fileBtn")
        self.file_btn.setToolTip("Ctrl+O 选择本地健身视频文件进行分析")
        self.file_btn.clicked.connect(self.select_video_file)
        self.camera_btn = QPushButton("📷 切回摄像头")
        self.camera_btn.setObjectName("cameraBtn")
        self.camera_btn.setToolTip("切换回摄像头实时分析模式")
        self.camera_btn.clicked.connect(self.switch_to_camera)
        self.camera_btn.setVisible(False)
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.file_btn)
        btn_layout.addWidget(self.camera_btn)

        # 源指示（双击切回摄像头）
        self.source_label = QLabel("📷 当前源: 摄像头")
        self.source_label.setObjectName("sourceLabel")
        self.source_label.setAlignment(Qt.AlignCenter)
        self.source_label.setFont(QFont("Microsoft YaHei", 10))
        self.source_label.mouseDoubleClickEvent = lambda e: self.switch_to_camera()
        self.source_label.setToolTip("双击切换回摄像头")

        left_layout.addWidget(self.video_label, stretch=4)
        left_layout.addWidget(self.action_label, stretch=1)
        left_layout.addWidget(self.capture_progress)
        left_layout.addWidget(self.source_label)
        left_layout.addLayout(btn_layout)
        left_panel.setLayout(left_layout)

        # ── 右侧：计数 + 质量 + 纠错 + 历史 ──
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setSpacing(12)

        # ── 计数卡片 ──
        count_card = QWidget()
        count_card.setStyleSheet("""
            QWidget#countCard {
                background-color: white;
                border: 2px solid #dcdde1;
                border-radius: 10px;
            }
        """)
        count_card.setObjectName("countCard")
        count_layout = QVBoxLayout(count_card)
        count_header = QLabel("完成次数")
        count_header.setAlignment(Qt.AlignCenter)
        count_header.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        count_header.setStyleSheet("color: #636e72; border: none;")
        self.count_label = QLabel("0")
        self.count_label.setAlignment(Qt.AlignCenter)
        self.count_label.setFont(QFont("Arial", 48, QFont.Bold))
        self.count_label.setStyleSheet("color: #2d3436; border: none;")
        count_layout.addWidget(count_header)
        count_layout.addWidget(self.count_label)

        # ── 质量分进度条 ──
        quality_card = QWidget()
        quality_card.setStyleSheet("QWidget#qualityCard { background-color: white; border: 2px solid #dcdde1; border-radius: 10px; }")
        quality_card.setObjectName("qualityCard")
        quality_layout = QVBoxLayout(quality_card)
        quality_title = QLabel("动作质量分")
        quality_title.setAlignment(Qt.AlignCenter)
        quality_title.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        quality_title.setStyleSheet("color: #636e72; border: none;")
        self.quality_bar = QProgressBar()
        self.quality_bar.setRange(0, 100)
        self.quality_bar.setValue(0)
        self.quality_bar.setFormat("--/100")
        self.quality_bar.setStyleSheet(
            "QProgressBar { background-color: #dfe6e9; border-radius: 8px; font-size: 20px; font-weight: bold; min-height: 36px; border: none; }"
            "QProgressBar::chunk { border-radius: 8px; background-color: #00b894; }"
        )
        quality_layout.addWidget(quality_title)
        quality_layout.addWidget(self.quality_bar)

        # ── 对称性进度条 ──
        sym_card = QWidget()
        sym_card.setStyleSheet("QWidget#symCard { background-color: white; border: 2px solid #dcdde1; border-radius: 10px; }")
        sym_card.setObjectName("symCard")
        sym_layout = QVBoxLayout(sym_card)
        sym_title = QLabel("左右对称性")
        sym_title.setAlignment(Qt.AlignCenter)
        sym_title.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        sym_title.setStyleSheet("color: #636e72; border: none;")
        self.sym_bar = QProgressBar()
        self.sym_bar.setRange(0, 100)
        self.sym_bar.setValue(0)
        self.sym_bar.setFormat("--%")
        self.sym_bar.setStyleSheet(
            "QProgressBar { background-color: #dfe6e9; border-radius: 8px; font-size: 16px; font-weight: bold; min-height: 28px; border: none; }"
            "QProgressBar::chunk { border-radius: 8px; background-color: #6c5ce7; }"
        )
        sym_layout.addWidget(sym_title)
        sym_layout.addWidget(self.sym_bar)

        # ── 纠错反馈 ──
        feedback_card = QWidget()
        feedback_card.setStyleSheet("QWidget#feedbackCard { background-color: white; border: 2px solid #dcdde1; border-radius: 10px; }")
        feedback_card.setObjectName("feedbackCard")
        feedback_layout = QVBoxLayout(feedback_card)
        feedback_header = QLabel("实时纠错")
        feedback_header.setAlignment(Qt.AlignCenter)
        feedback_header.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        feedback_header.setStyleSheet("color: #636e72; border: none;")
        self.feedback_label = QLabel("等待动作检测...")
        self.feedback_label.setAlignment(Qt.AlignCenter)
        self.feedback_label.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setStyleSheet("color: #636e72; border: none; padding: 8px;")
        self.feedback_label.setMinimumHeight(50)
        feedback_layout.addWidget(feedback_header)
        feedback_layout.addWidget(self.feedback_label)

        # ── 历史记录表 ──
        self.rep_table = QTableWidget()
        self.rep_table.setColumnCount(3)
        self.rep_table.setHorizontalHeaderLabels(["次数", "质量分", "评价"])
        self.rep_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.rep_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.rep_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.rep_table.setColumnWidth(0, 60)
        self.rep_table.setColumnWidth(1, 80)
        self.rep_table.setMaximumHeight(200)
        self.rep_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.rep_table.verticalHeader().setVisible(False)

        # 语音播报开关
        self.voice_btn = QPushButton("🔊 语音播报：开")
        self.voice_btn.setObjectName("voiceBtn")
        self.voice_btn.setCheckable(True)
        self.voice_btn.setChecked(True)
        self.voice_btn.setFont(QFont("Microsoft YaHei", 10))
        self.voice_btn.setStyleSheet("""
            QPushButton#voiceBtn {
                background-color: #00b894; color: white; border: none;
                border-radius: 8px; padding: 10px; font-weight: bold;
            }
            QPushButton#voiceBtn:hover {
                background-color: #00a381;
            }
        """)
        self.voice_btn.clicked.connect(self.toggle_voice)

        # 装配右面板
        right_layout.addWidget(count_card)
        right_layout.addWidget(quality_card)
        right_layout.addWidget(sym_card)
        right_layout.addWidget(feedback_card, stretch=1)
        right_layout.addWidget(self.rep_table, stretch=2)
        right_layout.addWidget(self.voice_btn)
        right_panel.setLayout(right_layout)

        main_layout.addWidget(left_panel, stretch=3)
        main_layout.addWidget(right_panel, stretch=2)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # ── 状态栏 ──
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪 | 模型: Deep Res-STGCN + YOLOv8n-Pose")

        # ── 启动线程 ──
        self.thread = VideoThread()
        self.thread.update_frame.connect(self.set_image)
        self.thread.update_action.connect(self.set_text)
        self.thread.update_metrics.connect(self.on_metrics_update)
        self.thread.update_progress.connect(self.on_video_progress)
        self.thread.processing_done.connect(self.on_processing_done)
        self.thread.video_ended.connect(self.on_video_ended)
        self.thread.start()

        # ── 语音播报器 ──
        self.announcer = VoiceAnnouncer()

    def toggle_voice(self):
        checked = self.voice_btn.isChecked()
        self.announcer.enabled = checked
        if checked:
            self.voice_btn.setText("🔊 语音播报：开")
            self.voice_btn.setStyleSheet("""
                QPushButton#voiceBtn {
                    background-color: #00b894; color: white; border: none;
                    border-radius: 8px; padding: 10px; font-weight: bold;
                }
                QPushButton#voiceBtn:hover {
                    background-color: #00a381;
                }
            """)
        else:
            self.announcer.reset_action()
            self.voice_btn.setText("🔇 语音播报：关")
            self.voice_btn.setStyleSheet("""
                QPushButton#voiceBtn {
                    background-color: #b2bec3; color: white; border: none;
                    border-radius: 8px; padding: 10px; font-weight: bold;
                }
                QPushButton#voiceBtn:hover {
                    background-color: #a0aeb5;
                }
            """)

    def toggle_monitoring(self):
        is_video = isinstance(self.thread.video_source, str)
        if self.start_btn.isChecked():
            if is_video:
                # 回放已处理的视频
                self.start_btn.setText("⏸ 停止播放")
                self.start_btn.setObjectName("startBtn")  # 保留样式
                self.thread.start_playback()
            else:
                self.start_btn.setText("⏸ 停止分析")
                self.thread.set_monitoring(True)
        else:
            self.start_btn.setText("▶ 开始分析")
            self.thread.set_monitoring(False)

    def reset_system(self):
        self.thread.reset_analyzer()
        self.rep_table.setRowCount(0)
        self.quality_bar.setValue(0)
        self.quality_bar.setFormat("--/100")
        self.sym_bar.setValue(0)
        self.sym_bar.setFormat("--%")
        self.count_label.setText("0")
        self.feedback_label.setText("等待动作检测...")
        self.feedback_label.setStyleSheet("color: #636e72; border: none; padding: 8px;")
        self.announcer.reset_action()

    def select_video_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择健身视频", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv);;所有文件 (*.*)")
        if file_path:
            self.thread.set_video_source(file_path)
            # 清 UI
            self.rep_table.setRowCount(0)
            self.quality_bar.setValue(0)
            self.quality_bar.setFormat("--/100")
            self.sym_bar.setValue(0)
            self.sym_bar.setFormat("--%")
            self.count_label.setText("0")
            self.feedback_label.setText("等待动作检测...")
            self.feedback_label.setStyleSheet("color: #636e72; border: none; padding: 8px;")
            self.announcer.reset_action()
            fname = file_path.split('/')[-1].split('\\')[-1]
            short_name = fname[:30] + "..." if len(fname) > 30 else fname
            self.source_label.setText(f"🎬 当前源: {short_name}")
            self.camera_btn.setVisible(True)
            # 处理中，禁用按钮
            self.start_btn.setChecked(False)
            self.start_btn.setText("⏳ 处理中...")
            self.start_btn.setEnabled(False)
            # 显示处理进度条
            self.capture_progress.setVisible(True)
            self.capture_progress.setFormat("🔍 正在分析视频... %p%")
            self.capture_progress.setValue(0)
            self.action_label.setText("🔍 AI 正在逐帧分析动作...")

    def on_video_ended(self):
        """回放完毕"""
        self.start_btn.setChecked(False)
        self.start_btn.setText("▶ 开始分析")

    def on_processing_done(self):
        """视频分析完成，允许回放"""
        self.capture_progress.setVisible(False)
        self.start_btn.setEnabled(True)
        self.start_btn.setChecked(False)
        self.start_btn.setText("▶ 开始分析")
        self.status_bar.showMessage("分析完成，点击「开始监测」查看回放")

    def on_video_progress(self, current, total):
        """视频处理进度"""
        if total > 0:
            self.capture_progress.setRange(0, total)
            self.capture_progress.setValue(current)
            self.capture_progress.setFormat(f"🔍 正在分析视频... {current}/{total} 帧 (%p%)")
            self.status_bar.showMessage(f"分析进度: {current}/{total} 帧")

    def switch_to_camera(self):
        self.start_btn.setChecked(False)
        self.start_btn.setText("▶ 开始分析")
        self.start_btn.setEnabled(True)
        self.thread.set_video_source(0)
        self.source_label.setText("📷 当前源: 摄像头")
        self.camera_btn.setVisible(False)
        self.capture_progress.setVisible(False)
        self.action_label.setText("准备就绪...")
        self.announcer.reset_action()
        self.status_bar.showMessage("就绪 | 模型: Deep Res-STGCN + YOLOv8n-Pose")

    def set_image(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def set_text(self, text):
        self.action_label.setText(text)
        # 语音：检测到动作识别时播报
        if text.startswith("AI 实时识别: "):
            action_part = text[len("AI 实时识别: "):]
            action_name = action_part.split(" (")[0] if " (" in action_part else action_part
            self.announcer.announce_action(action_name)
        elif text.startswith("🎯 识别结果: "):
            action_part = text[len("🎯 识别结果: "):]
            action_name = action_part.split("，")[0] if "，" in action_part else action_part
            self.announcer.announce_action(action_name)
        elif "待机" in text or "等待" in text or "回放完毕" in text:
            self.announcer.reset_action()
        # 摄像头模式：显示帧捕获进度 (N/100)
        if self.thread._mode == "camera":
            import re
            m = re.search(r'(\d+)/100', text)
            if m:
                val = int(m.group(1))
                self.capture_progress.setVisible(True)
                self.capture_progress.setRange(0, 100)
                self.capture_progress.setValue(val)
                self.capture_progress.setFormat(f"正在捕获动作序列... {val}/100 帧")
                if val >= 100:
                    self.capture_progress.setVisible(False)
            else:
                if not self.thread.is_monitoring:
                    self.capture_progress.setVisible(False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.toggle_monitoring()
        elif event.key() == Qt.Key_O and event.modifiers() & Qt.ControlModifier:
            self.select_video_file()
        elif event.key() == Qt.Key_R and event.modifiers() & Qt.ControlModifier:
            self.reset_system()
        else:
            super().keyPressEvent(event)

    def on_metrics_update(self, m):
        """接收 ExerciseMetrics 字典，更新右侧全部面板"""

        # ── 1. 计数 ──
        cnt = m.get("count", 0)
        self.count_label.setText(str(cnt))

        # ── 语音: 严重错误时播报纠错提示 ──
        fb_level = m.get("feedback_level", "good")
        fb = m.get("feedback_msg", "")
        if fb_level == "correction" and fb:
            self.announcer.announce_correction(fb)

        # ── 2. 纠错反馈 ──
        if fb_level == "good":
            fb_bg, fb_fg = "#d4edda", "#155724"
        elif fb_level == "warning":
            fb_bg, fb_fg = "#fff3cd", "#856404"
        else:
            fb_bg, fb_fg = "#f8d7da", "#721c24"
        self.feedback_label.setText(fb)
        self.feedback_label.setStyleSheet(
            f"background-color: {fb_bg}; color: {fb_fg}; border: none; "
            f"border-radius: 6px; padding: 10px; font-size: 14px; font-weight: bold;"
        )

        # ── 3. 质量分 ──
        q = m.get("quality_score", 0)
        if q >= 80:   bar_color = "#00b894"
        elif q >= 60: bar_color = "#fdcb6e"
        else:         bar_color = "#e17055"

        self.quality_bar.setValue(q)
        self.quality_bar.setFormat(f"{q}/100")
        self.quality_bar.setStyleSheet(
            f"QProgressBar {{ background-color: #dfe6e9; border-radius: 8px; font-size: 20px; font-weight: bold; min-height: 36px; border: none; }}"
            f"QProgressBar::chunk {{ border-radius: 8px; background-color: {bar_color}; }}"
        )

        # ── 4. 对称性 ──
        sym = m.get("symmetry_score", 100)
        if sym >= 80:   sym_color = "#6c5ce7"
        elif sym >= 60: sym_color = "#fdcb6e"
        else:           sym_color = "#e17055"
        self.sym_bar.setValue(int(sym))
        self.sym_bar.setFormat(f"{sym:.0f}%")
        self.sym_bar.setStyleSheet(
            f"QProgressBar {{ background-color: #dfe6e9; border-radius: 8px; font-size: 16px; font-weight: bold; min-height: 28px; border: none; }}"
            f"QProgressBar::chunk {{ border-radius: 8px; background-color: {sym_color}; }}"
        )

        # ── 5. 历史表 ──
        if m.get("rep_just_completed"):
            hist = m.get("rep_history", [])
            if hist:
                last = hist[-1]
                q_val = last.get("quality", 0)
                rep_num = last.get("rep", 0)
                self.announcer.announce_rep(rep_num, q_val)
                row = self.rep_table.rowCount()
                self.rep_table.insertRow(row)
                count_item = QTableWidgetItem(str(last.get("rep", row + 1)))
                count_item.setTextAlignment(Qt.AlignCenter)
                score_item = QTableWidgetItem(str(q_val))
                score_item.setTextAlignment(Qt.AlignCenter)
                if q_val >= 85:
                    color = "#d4edda"; fg = "#155724"
                    eval_text = "优秀"
                elif q_val >= 60:
                    color = "#fff3cd"; fg = "#856404"
                    eval_text = "合格"
                else:
                    color = "#f8d7da"; fg = "#721c24"
                    eval_text = "需改进"
                eval_item = QTableWidgetItem(eval_text)
                eval_item.setTextAlignment(Qt.AlignCenter)
                for item in [count_item, score_item, eval_item]:
                    item.setBackground(QColor(color))
                    item.setForeground(QColor(fg))
                self.rep_table.setItem(row, 0, count_item)
                self.rep_table.setItem(row, 1, score_item)
                self.rep_table.setItem(row, 2, eval_item)
                self.rep_table.scrollToBottom()

    def closeEvent(self, event):
        self.announcer.shutdown()
        self.thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = UltimateFitnessApp()
    window.show()
    sys.exit(app.exec())