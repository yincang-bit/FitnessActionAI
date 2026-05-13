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
# --- 1. 配置区 ---
DATA_DIR = "../extracted_features"
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
CLASSES = ["Squats", "Pushups", "Pullups", "Situps"]


# --- 2. 升级版数据集 ---
class SkeletonDataset(Dataset):
    def __init__(self, X, y):
        self.X = X;
        self.y = y

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        data = self.X[idx].clone()
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]


# --- 3. 定义人体骨架连通图 ---
def get_adjacency_matrix():
    num_node = 17
    A = np.zeros((num_node, num_node))
    edges = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
             (5, 7), (7, 9), (6, 8), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
    for i, j in edges: A[i, j] = 1; A[j, i] = 1
    A = A + np.eye(num_node)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


# --- 4. ST-GCN 模型 ---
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


# --- 5. 数据加载 ---
def load_and_clean_data():
    X_list, y_list = [], []
    for file in os.listdir(DATA_DIR):
        if not file.endswith('.npy'): continue
        data = np.load(os.path.join(DATA_DIR, file))
        if np.sum(data == 0) / data.size > 0.3: continue

        data = np.transpose(data, (2, 0, 1))
        label = -1
        file_lower = file.lower()
        for idx, class_name in enumerate(["squats", "pushups", "pullups", "situps"]):
            if class_name in file_lower:
                label = idx
                break
        if label != -1: X_list.append(data); y_list.append(label)
    return torch.tensor(np.array(X_list), dtype=torch.float32), torch.tensor(np.array(y_list), dtype=torch.long)


# --- 6. 绘图工具 ---
def plot_curves(history):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('thesis_learning_curves.png', dpi=300)


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Action')
    plt.xlabel('Predicted Action')
    plt.tight_layout()
    plt.savefig('thesis_confusion_matrix.png', dpi=300)


# --- 7. 主力训练循环 ---
def main():
    X, y = load_and_clean_data()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    train_loader = DataLoader(SkeletonDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SkeletonDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    model = STGCN_ActionClassifier(num_classes=len(CLASSES))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)

    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    # 用于记录最好那一轮的详细数据
    best_y_true, best_y_pred, best_y_scores = [], [], []

    print("[train] 启动训练 (含 mAP 计算)...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct = 0, 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_correct += (predicted == batch_y).sum().item()

        scheduler.step()
        epoch_train_loss = train_loss / len(y_train)
        epoch_train_acc = 100 * train_correct / len(y_train)

        model.eval()
        val_loss, val_correct = 0, 0
        current_y_true, current_y_pred, current_y_scores = [], [], []

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)

                # 收集预测标签
                _, predicted = torch.max(outputs.data, 1)
                val_correct += (predicted == batch_y).sum().item()

                # 🚀 极其关键：收集每个类别的置信度分数 (用于计算 mAP)
                probs = F.softmax(outputs, dim=1)

                current_y_true.extend(batch_y.tolist())
                current_y_pred.extend(predicted.tolist())
                current_y_scores.extend(probs.cpu().tolist())

        epoch_val_loss = val_loss / len(y_val)
        epoch_val_acc = 100 * val_correct / len(y_val)

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "../models/stgcn_thesis_model.pth")
            best_y_true = current_y_true
            best_y_pred = current_y_pred
            best_y_scores = current_y_scores  # 保存打分用于算 mAP
            is_best = " [best]"
        else:
            is_best = ""

        if (epoch + 1) % 5 == 0 or is_best:
            print(
                f"Epoch [{epoch + 1:3d}/{EPOCHS}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.1f}% {is_best}")

    print(f"\n训练结束！准确率锁定为: {best_val_acc:.2f}%")

    # --- 8. 生成终极评估报告与图表 ---
    print("\n" + "=" * 50)
    print("毕业论文核心评估报告")
    print("=" * 50)

    # 1. 计算 mAP (Mean Average Precision)
    # 将真实的标签转为独热编码 (One-Hot)，这是算多分类 mAP 必须的
    y_true_bin = label_binarize(best_y_true, classes=[0, 1, 2, 3])
    y_scores_np = np.array(best_y_scores)
    # 计算宏平均 (macro) mAP
    mAP = average_precision_score(y_true_bin, y_scores_np, average="macro")

    print(f"核心指标 mAP (Mean Average Precision): {mAP * 100:.2f}%\n")

    # 2. 打印 P, R, F1 详细报告
    report = classification_report(best_y_true, best_y_pred, target_names=CLASSES, digits=4)
    print(report)
    plot_curves(history)
    plot_confusion_matrix(best_y_true, best_y_pred)



if __name__ == "__main__":
    main()