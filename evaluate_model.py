import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── 配置 ──────────────────────────────────────────────
DATA_DIR    = "extracted_features"
MODEL_PATH  = "models/stgcn_thesis_model.pth"
OUTPUT_DIR  = "eval_results"
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]
BATCH_SIZE  = 32
COLORS      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]   # 每个类一个颜色

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── 数据集 ────────────────────────────────────────────
class SkeletonDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        data = self.X[idx].clone()
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]


# ── 模型架构（与训练脚本保持完全一致）──────────────────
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


class STGCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.A   = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.tcn = nn.Conv2d(out_channels, out_channels, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu    = nn.ReLU()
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
        self.fc     = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 数据加载 ──────────────────────────────────────────
def load_data():
    X_list, y_list = [], []
    for file in os.listdir(DATA_DIR):
        if not file.endswith('.npy'):
            continue
        data = np.load(os.path.join(DATA_DIR, file))
        if np.sum(data == 0) / data.size > 0.3:
            continue
        data = np.transpose(data, (2, 0, 1))
        label = -1
        file_lower = file.lower()
        for idx, cls in enumerate(["squats", "pushups", "pullups", "situps"]):
            if cls in file_lower:
                label = idx
                break
        if label != -1:
            X_list.append(data); y_list.append(label)
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list),  dtype=torch.long))


# ── 推理 ──────────────────────────────────────────────
def run_inference(model, loader):
    model.eval()
    y_true, y_pred, y_scores = [], [], []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            outputs = model(batch_X)
            probs   = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(batch_y.tolist())
            y_pred.extend(predicted.tolist())
            y_scores.extend(probs.cpu().tolist())
    return np.array(y_true), np.array(y_pred), np.array(y_scores)


# ── 图1：混淆矩阵（数量 + 归一化并排）────────────────
def plot_confusion_matrices(y_true, y_pred):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix", fontsize=15, fontweight="bold")

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2f"],
        ["Raw Counts", "Normalized (Recall)"]
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=CLASSES, yticklabels=CLASSES,
                    linewidths=0.5, ax=ax, cbar=True)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "1_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[saved] {path}")


# ── 图2：每类 Precision / Recall / F1 柱状图 ─────────
def plot_per_class_metrics(y_true, y_pred):
    report = classification_report(y_true, y_pred, target_names=CLASSES,
                                   output_dict=True, digits=4)
    metrics = ["precision", "recall", "f1-score"]
    values  = {m: [report[c][m] for c in CLASSES] for m in metrics}

    x      = np.arange(len(CLASSES))
    width  = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Per-Class Precision / Recall / F1-Score", fontsize=14, fontweight="bold")

    bars = []
    for i, (metric, color) in enumerate(zip(metrics, ["#4C72B0", "#DD8452", "#55A868"])):
        rects = ax.bar(x + (i - 1) * width, values[metric], width,
                       label=metric.replace("-score", "").capitalize(),
                       color=color, alpha=0.85, edgecolor="white")
        bars.append(rects)
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # Macro averages as horizontal dashed lines
    for metric, color in zip(metrics, ["#4C72B0", "#DD8452", "#55A868"]):
        macro = report["macro avg"][metric]
        ax.axhline(macro, color=color, linestyle="--", linewidth=1, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Print macro / weighted avg to console
    print("\n── Classification Report ──────────────────────────")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "2_per_class_metrics.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[saved] {path}")


# ── 图3：ROC 曲线（每类 + macro 平均）────────────────
def plot_roc_curves(y_true, y_scores):
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")

    all_fpr = np.unique(np.concatenate(
        [roc_curve(y_bin[:, i], y_scores[:, i])[0] for i in range(len(CLASSES))]
    ))
    mean_tpr = np.zeros_like(all_fpr)

    for i, (cls, color) in enumerate(zip(CLASSES, COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_scores[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls}  (AUC = {roc_auc:.4f})")
        mean_tpr += np.interp(all_fpr, fpr, tpr)

    mean_tpr /= len(CLASSES)
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color="black", lw=2.5, linestyle="--",
            label=f"Macro Average  (AUC = {macro_auc:.4f})")
    ax.plot([0,1], [0,1], color="gray", lw=1, linestyle=":")

    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "3_roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[saved] {path}")


# ── 图4：Precision-Recall 曲线（每类 + mAP）─────────
def plot_pr_curves(y_true, y_scores):
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    mAP   = average_precision_score(y_bin, y_scores, average="macro")

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle(f"Precision-Recall Curves  (mAP = {mAP*100:.2f}%)",
                 fontsize=14, fontweight="bold")

    for i, (cls, color) in enumerate(zip(CLASSES, COLORS)):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_scores[:, i])
        ap = average_precision_score(y_bin[:, i], y_scores[:, i])
        ax.plot(recall, precision, color=color, lw=2,
                label=f"{cls}  (AP = {ap:.4f})")

    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "4_pr_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[saved] {path}")


# ── 主流程 ────────────────────────────────────────────
def main():
    print("加载数据...")
    X, y = load_data()
    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    val_loader = DataLoader(SkeletonDataset(X_val, y_val),
                            batch_size=BATCH_SIZE, shuffle=False)
    print(f"验证集大小: {len(y_val)} 条样本")

    print("加载模型...")
    model = STGCN_ActionClassifier(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

    print("推理中...")
    y_true, y_pred, y_scores = run_inference(model, val_loader)

    acc = (y_true == y_pred).mean() * 100
    print(f"验证集 Accuracy: {acc:.2f}%\n")

    print("生成评估图表...")
    plot_confusion_matrices(y_true, y_pred)
    plot_per_class_metrics(y_true, y_pred)
    plot_roc_curves(y_true, y_scores)
    plot_pr_curves(y_true, y_scores)

    print(f"\n全部图表已保存至 ./{OUTPUT_DIR}/ 目录")


if __name__ == "__main__":
    main()
