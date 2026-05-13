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

# ── 配置 ────────────────────────────────────────────────
DATA_DIR      = "../extracted_features"
EPOCHS        = 100
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
PATIENCE      = 15   # Early Stopping 耐心值
CLASSES       = ["Squats", "Pushups", "Pullups", "Situps"]

# COCO 17 关节镜像对：水平翻转时必须交换，否则生成反关节非法姿态
MIRROR_PAIRS = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]


# ── 数据集（含数据增强）──────────────────────────────────
class SkeletonDataset(Dataset):
    def __init__(self, X, y, is_train=False):
        self.X        = X
        self.y        = y
        self.is_train = is_train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        data   = self.X[idx].clone()

        # ── 训练期间数据增强（先增强、后归一化）──────────
        if self.is_train:
            # 1) 随机水平翻转 + 镜像关节交换
            if torch.rand(1).item() > 0.5:
                data[0] = -data[0]                 # x → -x
                for l, r in MIRROR_PAIRS:
                    tmp = data[:, :, l].clone()
                    data[:, :, l] = data[:, :, r]
                    data[:, :, r] = tmp

            # 2) 随机高斯噪声 (sigma=0.02)
            data[:2] += torch.randn_like(data[:2]) * 0.02

            # 3) 随机整体缩放 (0.9~1.1)
            scale = torch.FloatTensor(1).uniform_(0.9, 1.1).item()
            data[:2] = data[:2] * scale

        # Z-score 归一化（在增强之后）
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std

        return data, self.y[idx]


# ── 邻接矩阵 ────────────────────────────────────────────
def get_adjacency_matrix():
    num_node = 17
    A = np.zeros((num_node, num_node))
    edges = [
        (15,13),(13,11),(16,14),(14,12),(11,12),
        (5,11),(6,12),(5,6),(5,7),(7,9),(6,8),(8,10),
        (1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)
    ]
    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1
    A += np.eye(num_node)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


# ── Deep Res-STGCN Block ────────────────────────────────
class DeepResSTGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1):
        super().__init__()
        self.A       = nn.Parameter(A, requires_grad=False)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))

        self.gcn  = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1  = nn.BatchNorm2d(out_c)
        self.tcn  = nn.Conv2d(out_c, out_c, kernel_size=(9, 1),
                              stride=(stride, 1), padding=(4, 0))
        self.bn2     = nn.BatchNorm2d(out_c)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.4)   # 改进3: 0.3 → 0.4

        if in_c != out_c or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_c)
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        res   = self.residual(x)
        A_eff = self.A + self.A_adapt
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), A_eff)))
        x = self.bn2(self.dropout(self.tcn(x)))
        return self.relu(x + res)


# ── Deep Res-STGCN ──────────────────────────────────────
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
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 数据加载 ────────────────────────────────────────────
def load_data():
    X_list, y_list = [], []
    for file in os.listdir(DATA_DIR):
        if not file.endswith('.npy'):
            continue
        data = np.load(os.path.join(DATA_DIR, file))
        if np.sum(data == 0) / data.size > 0.3:
            continue
        data  = np.transpose(data, (2, 0, 1))
        label = -1
        for idx, cls in enumerate(["squats", "pushups", "pullups", "situps"]):
            if cls in file.lower():
                label = idx
                break
        if label != -1:
            X_list.append(data)
            y_list.append(label)
    return (
        torch.tensor(np.array(X_list), dtype=torch.float32),
        torch.tensor(np.array(y_list),  dtype=torch.long)
    )


# ── 绘图 ────────────────────────────────────────────────
def plot_curves(history, stopped_epoch):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'],   label='Val Loss')
    if stopped_epoch < EPOCHS - 1:
        axes[0].axvline(x=stopped_epoch, color='r', linestyle='--', label='Early Stop')
    axes[0].set_title('Loss Curve')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].plot(history['train_acc'], label='Train Accuracy')
    axes[1].plot(history['val_acc'],   label='Val Accuracy')
    if stopped_epoch < EPOCHS - 1:
        axes[1].axvline(x=stopped_epoch, color='r', linestyle='--', label='Early Stop')
    axes[1].set_title('Accuracy Curve')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('deep_res_stgcn_improved_curves.png', dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Deep Res-STGCN (Improved) Confusion Matrix')
    plt.ylabel('True Action')
    plt.xlabel('Predicted Action')
    plt.tight_layout()
    plt.savefig('deep_res_stgcn_improved_confusion_matrix.png', dpi=300)
    plt.close()


# ── 主训练循环 ──────────────────────────────────────────
def main():
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # 改进1: 训练集开启数据增强，验证集不增强
    train_loader = DataLoader(
        SkeletonDataset(X_train, y_train, is_train=True),
        batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        SkeletonDataset(X_val, y_val, is_train=False),
        batch_size=BATCH_SIZE, shuffle=False)

    model    = DeepResSTGCN(num_classes=len(CLASSES))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Deep Res-STGCN (改进版) 参数量: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)

    best_val_acc = 0.0
    no_improve   = 0          # 改进2: Early Stopping 计数
    stopped_epoch = EPOCHS - 1
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_y_true, best_y_pred, best_y_scores = [], [], []

    print(f"开始训练 ({EPOCHS} epochs, Early Stopping patience={PATIENCE})...")
    for epoch in range(EPOCHS):
        # ── 训练 ──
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

        # ── 验证 ──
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

        ep_tl = tl / len(y_train);  ep_vl = vl / len(y_val)
        ep_ta = 100 * tc / len(y_train); ep_va = 100 * vc / len(y_val)
        history['train_loss'].append(ep_tl); history['val_loss'].append(ep_vl)
        history['train_acc'].append(ep_ta);  history['val_acc'].append(ep_va)

        # ── 保存最佳模型 & Early Stopping ──
        if ep_va > best_val_acc:
            best_val_acc = ep_va
            best_y_true, best_y_pred, best_y_scores = cur_t, cur_p, cur_s
            torch.save(model.state_dict(), "../stgcn_deep_res_improved_model.pth")
            no_improve = 0
            tag = " [best]"
        else:
            no_improve += 1
            tag = f" (no improve {no_improve}/{PATIENCE})"

        if (epoch + 1) % 5 == 0 or "[best]" in tag:
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] "
                  f"TrainL: {ep_tl:.4f} | ValL: {ep_vl:.4f} | "
                  f"TrainAcc: {ep_ta:.2f}% | ValAcc: {ep_va:.2f}%{tag}")

        # 改进2: Early Stopping
        if no_improve >= PATIENCE:
            print(f"\n>>> Early Stopping 触发！已连续 {PATIENCE} 轮验证集无提升，停止训练。")
            stopped_epoch = epoch
            break

    print(f"\n训练完成。最佳验证准确率: {best_val_acc:.2f}%")

    # ── 评估报告 ──
    print("\n" + "=" * 55)
    print("Deep Res-STGCN 改进版 评估报告")
    print("=" * 55)
    y_bin = label_binarize(best_y_true, classes=[0, 1, 2, 3])
    mAP   = average_precision_score(y_bin, np.array(best_y_scores), average="macro")
    print(f"mAP: {mAP * 100:.2f}%\n")
    print(classification_report(best_y_true, best_y_pred,
                                target_names=CLASSES, digits=4))

    plot_curves(history, stopped_epoch)
    plot_confusion_matrix(best_y_true, best_y_pred)
    print("[saved] stgcn_deep_res_improved_model.pth")
    print("[saved] deep_res_stgcn_improved_curves.png")
    print("[saved] deep_res_stgcn_improved_confusion_matrix.png")


if __name__ == "__main__":
    main()