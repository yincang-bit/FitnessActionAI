"""
Enhanced ST-GCN training script.

主要改进 vs train_stgcn.py:
  1) AdamW + CosineAnnealingLR (替代 Adam + StepLR)
  2) Label Smoothing (0.1) 缓解过拟合
  3) Data Augmentation：水平翻转 / 关节高斯噪声 / 时序随机裁剪
  4) 200 epochs + Early Stopping (patience=40)
  5) 训练/验证集使用不同的数据集类（验证集不增强）
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

# ── 配置 ──────────────────────────────────────────────
DATA_DIR    = "../extracted_features"
EPOCHS      = 200
BATCH_SIZE  = 32
LR          = 0.001
WEIGHT_DECAY = 5e-4
LABEL_SMOOTH = 0.1
PATIENCE    = 40
SEED        = 42
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# COCO 17 keypoints 镜像对（左右翻转时交换的关节索引）
MIRROR_PAIRS = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ── 数据集（带数据增强）────────────────────────────────
class SkeletonDataset(Dataset):
    """data: (C=3, T, V=17). augment 仅在训练时启用。"""
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = X, y, augment

    def __len__(self): return len(self.y)

    def _augment(self, data):
        # data: (3, T, V)
        # 1) 水平翻转 (50%)：x 坐标取反 + 交换左右关节
        if np.random.rand() < 0.5:
            data = data.clone()
            data[0] = -data[0]                 # x → -x
            for l, r in MIRROR_PAIRS:
                tmp = data[:, :, l].clone()
                data[:, :, l] = data[:, :, r]
                data[:, :, r] = tmp
        # 2) 关节坐标高斯噪声 (50%, σ=0.02)
        if np.random.rand() < 0.5:
            noise = torch.randn_like(data[:2]) * 0.02
            data = data.clone()
            data[:2] += noise
        # 3) 时序随机裁剪 (50%)：从 T 帧中随机取连续 0.85*T 帧后线性插回
        if np.random.rand() < 0.5:
            C, T, V = data.shape
            crop_T = int(T * 0.85)
            start = np.random.randint(0, T - crop_T + 1)
            cropped = data[:, start:start + crop_T, :]               # (C, crop_T, V)
            flat = cropped.permute(0, 2, 1).reshape(C * V, crop_T)   # (C*V, crop_T)
            flat = flat.unsqueeze(0)                                 # (1, C*V, crop_T)
            flat = F.interpolate(flat, size=T, mode='linear', align_corners=False)
            data = flat.squeeze(0).reshape(C, V, T).permute(0, 2, 1).contiguous()
        return data

    def __getitem__(self, idx):
        data = self.X[idx].clone()
        if self.augment:
            data = self._augment(data)
        # Z-score 归一化（与原训练保持一致）
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]


# ── 邻接矩阵 ──────────────────────────────────────────
def get_adjacency_matrix():
    A = np.zeros((17, 17))
    edges = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
             (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
    for i, j in edges:
        A[i, j] = 1; A[j, i] = 1
    A += np.eye(17)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


# ── 模型（与原脚本一致，方便公平对比）─────────────────
class STGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A):
        super().__init__()
        self.A   = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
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
        self.fc     = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 数据加载 ──────────────────────────────────────────
def load_data():
    X_list, y_list = [], []
    for f in os.listdir(DATA_DIR):
        if not f.endswith('.npy'):
            continue
        data = np.load(os.path.join(DATA_DIR, f))
        if np.sum(data == 0) / data.size > 0.3:
            continue
        data = np.transpose(data, (2, 0, 1))
        label = -1
        for idx, cls in enumerate(["squats", "pushups", "pullups", "situps"]):
            if cls in f.lower():
                label = idx; break
        if label != -1:
            X_list.append(data); y_list.append(label)
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list),  dtype=torch.long))


# ── 绘图 ──────────────────────────────────────────────
def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'],   label='Val')
    axes[0].set_title('Loss');     axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'],   label='Val')
    axes[1].set_title('Accuracy (%)'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_confusion(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix')
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


# ── 训练 ──────────────────────────────────────────────
def main():
    print(f"设备: {DEVICE}")
    X, y = load_data()
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"训练集: {len(y_tr)} | 验证集: {len(y_val)}")

    train_loader = DataLoader(SkeletonDataset(X_tr,  y_tr,  augment=True),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(SkeletonDataset(X_val, y_val, augment=False),
                              batch_size=BATCH_SIZE, shuffle=False)

    model = STGCN_ActionClassifier(num_classes=len(CLASSES)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    best_y_true, best_y_pred, best_y_scores = [], [], []
    epochs_no_improve = 0

    print(f"\n开始训练 (max {EPOCHS} epochs, early stop patience={PATIENCE})...")
    for epoch in range(EPOCHS):
        # train
        model.train()
        tl, tc, n = 0.0, 0, 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            tl += loss.item() * X_b.size(0)
            tc += (out.argmax(1) == y_b).sum().item()
            n  += X_b.size(0)
        scheduler.step()

        # eval
        model.eval()
        vl, vc, nv = 0.0, 0, 0
        cur_t, cur_p, cur_s = [], [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                out = model(X_b)
                vl += criterion(out, y_b).item() * X_b.size(0)
                pred = out.argmax(1)
                vc += (pred == y_b).sum().item()
                nv += X_b.size(0)
                cur_t.extend(y_b.cpu().tolist())
                cur_p.extend(pred.cpu().tolist())
                cur_s.extend(F.softmax(out, dim=1).cpu().tolist())

        ep_tl, ep_vl = tl / n, vl / nv
        ep_ta, ep_va = 100 * tc / n, 100 * vc / nv
        history['train_loss'].append(ep_tl); history['val_loss'].append(ep_vl)
        history['train_acc'].append(ep_ta);  history['val_acc'].append(ep_va)

        if ep_va > best_val_acc:
            best_val_acc = ep_va
            best_y_true, best_y_pred, best_y_scores = cur_t, cur_p, cur_s
            torch.save(model.state_dict(), "../models/stgcn_improved_model.pth")
            epochs_no_improve = 0
            tag = " [best]"
        else:
            epochs_no_improve += 1
            tag = ""

        if (epoch + 1) % 5 == 0 or tag:
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] "
                  f"lr={optimizer.param_groups[0]['lr']:.5f} "
                  f"TrainL: {ep_tl:.4f} | ValL: {ep_vl:.4f} | ValAcc: {ep_va:5.2f}%{tag}")

        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {PATIENCE} epochs)")
            break

    print(f"\n训练完成。最佳验证准确率: {best_val_acc:.2f}%")

    # 评估报告
    print("\n" + "═" * 60)
    print("最终评估 (improved STGCN)")
    print("═" * 60)
    y_bin = label_binarize(best_y_true, classes=[0,1,2,3])
    mAP = average_precision_score(y_bin, np.array(best_y_scores), average="macro")
    print(f"mAP: {mAP*100:.2f}%\n")
    print(classification_report(best_y_true, best_y_pred, target_names=CLASSES, digits=4))

    plot_curves(history,           "stgcn_improved_learning_curves.png")
    plot_confusion(best_y_true, best_y_pred, "stgcn_improved_confusion_matrix.png")
    print("\n[saved] stgcn_improved_model.pth")
    print("[saved] stgcn_improved_learning_curves.png")
    print("[saved] stgcn_improved_confusion_matrix.png")


if __name__ == "__main__":
    main()
