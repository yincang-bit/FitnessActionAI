"""
Res-STGCN: 带残差连接 + 自适应邻接矩阵的改进 ST-GCN

改进点（仅改架构，训练配置与原版完全一致以保证公平对比）:
  1) 残差连接：每个 STGCN_Block 加入跳跃连接，缓解梯度消失
  2) 自适应邻接矩阵：在固定骨架拓扑基础上叠加可学习的偏置项，
     使模型自动学习健身动作专属的关节相关性
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

# ── 配置（与 train_stgcn.py 完全一致，保证公平对比）──────
DATA_DIR    = "../extracted_features"
EPOCHS      = 100
BATCH_SIZE  = 32
LEARNING_RATE = 0.001
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]

# ── 数据集 ────────────────────────────────────────────
class SkeletonDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        data = self.X[idx].clone()
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdims=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]


# ── 邻接矩阵 ──────────────────────────────────────────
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


# ── 改进模型：Res-STGCN ───────────────────────────────
class ResSTGCN_Block(nn.Module):
    """
    在原 STGCN_Block 基础上增加：
      - 自适应邻接矩阵：A_eff = A_fixed + A_adapt (初始化为0，不改变起点)
      - 残差连接：output = F(x) + residual(x)
    """
    def __init__(self, in_c, out_c, A):
        super().__init__()
        # 固定骨架拓扑（不参与梯度）
        self.A = nn.Parameter(A, requires_grad=False)
        # 自适应偏置（初始为0，从原始拓扑出发学习）
        self.A_adapt = nn.Parameter(torch.zeros_like(A))

        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9, 1), padding=(4, 0))
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        # 残差分支：如果通道数不同则用 1x1 卷积对齐，否则直接跳过
        self.residual = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c else nn.Identity()

    def forward(self, x):
        res = self.residual(x)                           # 残差分支

        A_eff = self.A + self.A_adapt                    # 自适应邻接矩阵
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), A_eff)))
        x = self.bn2(self.dropout(self.tcn(x)))

        return self.relu(x + res)                        # 残差相加后激活


class ResSTGCN_ActionClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResSTGCN_Block(3,   64,  A)
        self.block2 = ResSTGCN_Block(64,  128, A)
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
        for idx, cls in enumerate(["squats", "pushups", "pullups", "situps"]):
            if cls in file.lower():
                label = idx; break
        if label != -1:
            X_list.append(data); y_list.append(label)
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list),  dtype=torch.long))


# ── 绘图 ──────────────────────────────────────────────
def plot_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'],   label='Val Loss')
    axes[0].set_title('Loss Curve'); axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss'); axes[0].legend()
    axes[1].plot(history['train_acc'], label='Train Accuracy')
    axes[1].plot(history['val_acc'],   label='Val Accuracy')
    axes[1].set_title('Accuracy Curve'); axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy (%)'); axes[1].legend()
    plt.tight_layout()
    plt.savefig('res_stgcn_learning_curves.png', dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Res-STGCN Confusion Matrix')
    plt.ylabel('True Action'); plt.xlabel('Predicted Action')
    plt.tight_layout()
    plt.savefig('res_stgcn_confusion_matrix.png', dpi=300)
    plt.close()


# ── 主训练循环 ────────────────────────────────────────
def main():
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42)

    train_loader = DataLoader(SkeletonDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(SkeletonDataset(X_val, y_val),
                              batch_size=BATCH_SIZE, shuffle=False)

    model = ResSTGCN_ActionClassifier(num_classes=len(CLASSES))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Res-STGCN 参数量: {n_params:,}  (原版: 194,372)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)

    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_y_true, best_y_pred, best_y_scores = [], [], []

    print(f"开始训练 Res-STGCN ({EPOCHS} epochs)...")
    for epoch in range(EPOCHS):
        model.train()
        tl, tc = 0.0, 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            out  = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            tl += loss.item() * X_b.size(0)
            tc += (out.argmax(1) == y_b).sum().item()
        scheduler.step()

        model.eval()
        vl, vc = 0.0, 0
        cur_t, cur_p, cur_s = [], [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                out  = model(X_b)
                loss = criterion(out, y_b)
                vl  += loss.item() * X_b.size(0)
                pred = out.argmax(1)
                vc  += (pred == y_b).sum().item()
                cur_t.extend(y_b.tolist())
                cur_p.extend(pred.tolist())
                cur_s.extend(F.softmax(out, dim=1).tolist())

        ep_tl = tl / len(y_train); ep_vl = vl / len(y_val)
        ep_ta = 100 * tc / len(y_train); ep_va = 100 * vc / len(y_val)
        history['train_loss'].append(ep_tl); history['val_loss'].append(ep_vl)
        history['train_acc'].append(ep_ta);  history['val_acc'].append(ep_va)

        if ep_va > best_val_acc:
            best_val_acc = ep_va
            best_y_true, best_y_pred, best_y_scores = cur_t, cur_p, cur_s
            torch.save(model.state_dict(), "../models/stgcn_res_model.pth")
            tag = " [best]"
        else:
            tag = ""

        if (epoch + 1) % 5 == 0 or tag:
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] "
                  f"TrainL: {ep_tl:.4f} | ValL: {ep_vl:.4f} | ValAcc: {ep_va:.2f}%{tag}")

    print(f"\n训练完成。最佳验证准确率: {best_val_acc:.2f}%")

    # 评估报告
    print("\n" + "=" * 55)
    print("Res-STGCN 评估报告")
    print("=" * 55)
    y_bin = label_binarize(best_y_true, classes=[0,1,2,3])
    mAP = average_precision_score(y_bin, np.array(best_y_scores), average="macro")
    print(f"mAP: {mAP * 100:.2f}%\n")
    print(classification_report(best_y_true, best_y_pred,
                                target_names=CLASSES, digits=4))

    plot_curves(history)
    plot_confusion_matrix(best_y_true, best_y_pred)
    print("[saved] stgcn_res_model.pth")
    print("[saved] res_stgcn_learning_curves.png")
    print("[saved] res_stgcn_confusion_matrix.png")


if __name__ == "__main__":
    main()
