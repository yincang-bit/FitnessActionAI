import os
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, average_precision_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import pandas as pd

# ── 配置 ──────────────────────────────────────────────
DATA_DIR    = "extracted_features"
OUTPUT_DIR  = "outputs/comparison_results_v5_noMLP"
STGCN_DEEP_IMP_CKPT  = "models/stgcn_deep_res_improved.pth"
EPOCHS      = 80
BATCH_SIZE  = 32
LR          = 0.001
SEED        = 42
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]
NUM_FRAMES  = 100
NUM_JOINTS  = 17
NUM_CHAN    = 3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"使用设备: {DEVICE}")
print(f"输出目录: {OUTPUT_DIR}/\n")


# ── 数据集（与训练脚本一致）────────────────────────────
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


def extract_source_id(filename):
    """从文件名中提取视频来源 ID，确保同一视频/同一个人的样本不分到 train 和 val 两边。"""
    name = filename.replace('.npy', '')

    # Pattern 1: {action}_{number}.npy — 每个动作有一个主视频的滑动窗口
    #   如 squats_1659.npy → source: squats_continuous
    if re.match(r'^[a-z]+_\d+$', name):
        action = name.rsplit('_', 1)[0]
        return f'{action}_continuous'

    # Pattern 2: {action}_v_{Name}_g{group}_c{camera}.npy
    #   同一 gXX = 同一个人，同一来源
    m = re.search(r'_g(\d+)_c\d+$', name)
    if m:
        idx = name.rfind('_c')
        return name[:idx]

    # Pattern 3: {action}_{videoName}_{label}_{tags}_{index}.npy
    #   去掉末尾 _{digit} 即为视频来源
    m = re.match(r'^(.+)_(\d+)$', name)
    if m:
        return m.group(1)

    return name


def load_data():
    """加载数据，同时返回文件名和来源 ID。"""
    X_list, y_list, files_list, sources_list = [], [], [], []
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
            X_list.append(data)
            y_list.append(label)
            files_list.append(file)
            sources_list.append(extract_source_id(file))
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list), dtype=torch.long),
            files_list, np.array(sources_list))


def split_by_source(sources, y, test_size=0.2, seed=42):
    """按来源分组做 train/val 划分。

    规则：
    1. 每个动作的 _continuous 大块强制放入训练集（它只代表一个人，不应参与验证泛化能力）。
    2. 其余来源按比例分配到 train/val，保证每类 train/val 比例大致相同。
    """
    unique_sources = np.unique(sources)
    n_sources = len(unique_sources)
    np.random.seed(seed)

    # 分离 continuous 和 non-continuous
    cont_mask = np.array(['_continuous' in s for s in unique_sources])
    cont_sources = unique_sources[cont_mask]
    small_sources = unique_sources[~cont_mask]

    # 按类别分组 small sources，保证各类均衡
    def source_to_label(src):
        for si in np.where(sources == src)[0][:1]:
            return y[si]
        return -1

    small_by_label = {}
    for src in small_sources:
        lbl = int(source_to_label(src))
        small_by_label.setdefault(lbl, []).append(src)

    val_sources = []
    for lbl, srcs in small_by_label.items():
        np.random.shuffle(srcs)
        n_val = max(1, int(len(srcs) * test_size))
        val_sources.extend(srcs[:n_val])

    val_set = set(val_sources)
    # continuous sources always in train
    train_sources = [s for s in unique_sources if s not in val_set]

    train_idx = np.where(np.isin(sources, train_sources))[0]
    val_idx = np.where(np.isin(sources, val_sources))[0]

    return train_idx, val_idx


# ── 模型 1：ST-GCN ────────────────────────────────────
def get_adjacency_matrix():
    A = np.zeros((NUM_JOINTS, NUM_JOINTS))
    edges = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
             (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
    for i, j in edges:
        A[i, j] = 1; A[j, i] = 1
    A += np.eye(NUM_JOINTS)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)


class STGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A):
        super().__init__()
        self.A   = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), self.A)))
        return self.relu(self.bn2(self.dropout(self.tcn(x))))


class STGCN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = STGCN_Block(NUM_CHAN, 64, A)
        self.block2 = STGCN_Block(64, 128, A)
        self.fc     = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── ST-GCN 改进系列架构 ────────────────────────────────
class ResSTGCN_Block(nn.Module):
    """带残差连接 + 自适应邻接矩阵的 ST-GCN Block"""
    def __init__(self, in_c, out_c, A, stride=1, dropout=0.5):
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


class ResSTGCN(nn.Module):
    """Res-STGCN: 2 blocks + 残差 + 自适应邻接 (93.33%)"""
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResSTGCN_Block(3,   64,  A, stride=1, dropout=0.5)
        self.block2 = ResSTGCN_Block(64,  128, A, stride=1, dropout=0.5)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


class DeepResSTGCN(nn.Module):
    """Deep Res-STGCN: 4 blocks + 时序下采样 + 残差 + 自适应邻接 (95.69%)"""
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResSTGCN_Block(3,   64,  A, stride=1, dropout=0.4)   # T=100
        self.block2 = ResSTGCN_Block(64,  64,  A, stride=2, dropout=0.4)   # T=50
        self.block3 = ResSTGCN_Block(64,  128, A, stride=1, dropout=0.4)   # T=50
        self.block4 = ResSTGCN_Block(128, 128, A, stride=2, dropout=0.4)   # T=25
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 模型 2：MLP（无任何结构信息）──────────────────────
class MLP(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        in_dim = NUM_CHAN * NUM_FRAMES * NUM_JOINTS  # 3*100*17 = 5100
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128),    nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ── 模型 3：LSTM（仅时序，无图结构）────────────────────
class LSTM_Net(nn.Module):
    def __init__(self, num_classes=4, hidden_size=128, num_layers=2):
        super().__init__()
        input_size = NUM_CHAN * NUM_JOINTS  # 51
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.5)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (B, C, T, V) → (B, T, C*V)
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ── 模型 4：CNN（2D 卷积，关节当作网格）───────────────
class CNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv2d(NUM_CHAN, 64, kernel_size=(9, 3), padding=(4, 1))
        self.bn1   = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(9, 3), padding=(4, 1))
        self.bn2   = nn.BatchNorm2d(128)
        self.dropout = nn.Dropout(0.5)
        self.fc      = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(F.relu(self.bn2(self.conv2(x))))
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ── 通用训练函数 ──────────────────────────────────────
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_fps(model, sample_batch, n=100):
    """测量单样本推理 FPS（warm-up 10 次后跑 n 次取平均）"""
    model.eval()
    sample = sample_batch[:1].to(DEVICE)
    with torch.no_grad():
        for _ in range(10):  # warm-up
            _ = model(sample)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            _ = model(sample)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
    return n / elapsed


def evaluate_only(model, model_name, val_loader):
    """只跑推理，用于已经训好的模型（如 ST-GCN）"""
    print(f"\n{'═' * 60}")
    print(f"加载 [{model_name}] | 参数量: {count_params(model):,}")
    print(f"{'═' * 60}")

    model = model.to(DEVICE)
    model.eval()
    cur_true, cur_pred, cur_scores = [], [], []
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            out = model(X)
            cur_true.extend(y.cpu().tolist())
            cur_pred.extend(out.argmax(1).cpu().tolist())
            cur_scores.extend(F.softmax(out, dim=1).cpu().tolist())

    acc = 100 * np.mean(np.array(cur_true) == np.array(cur_pred))
    sample_X, _ = next(iter(val_loader))
    fps = measure_fps(model, sample_X)
    print(f"[{model_name}] Val Acc: {acc:.2f}% | 推理 FPS: {fps:.1f}")

    return {
        'name'    : model_name,
        'params'  : count_params(model),
        'history' : None,                 # 无训练历史
        'best_acc': acc,
        'y_true'  : np.array(cur_true),
        'y_pred'  : np.array(cur_pred),
        'y_scores': np.array(cur_scores),
        'train_time': None,               # 已训好，不计时
        'fps'     : fps,
    }


def train_model(model, model_name, train_loader, val_loader):
    """训练一个模型，返回 history 和 best 评估数据"""
    print(f"\n{'═' * 60}")
    print(f"训练 [{model_name}] | 参数量: {count_params(model):,}")
    print(f"{'═' * 60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc, best_y_true, best_y_pred, best_y_scores = 0.0, [], [], []
    train_start = time.time()

    for epoch in range(EPOCHS):
        # ── train ──
        model.train()
        tl, tc, n_train = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * X.size(0)
            tc += (out.argmax(1) == y).sum().item()
            n_train += X.size(0)
        scheduler.step()

        # ── eval ──
        model.eval()
        vl, vc, n_val = 0.0, 0, 0
        cur_true, cur_pred, cur_scores = [], [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                vl += criterion(out, y).item() * X.size(0)
                pred = out.argmax(1)
                vc += (pred == y).sum().item()
                n_val += X.size(0)
                cur_true.extend(y.cpu().tolist())
                cur_pred.extend(pred.cpu().tolist())
                cur_scores.extend(F.softmax(out, dim=1).cpu().tolist())

        ep_tl, ep_vl = tl / n_train, vl / n_val
        ep_ta, ep_va = 100 * tc / n_train, 100 * vc / n_val
        history['train_loss'].append(ep_tl); history['val_loss'].append(ep_vl)
        history['train_acc'].append(ep_ta);  history['val_acc'].append(ep_va)

        if ep_va > best_val_acc:
            best_val_acc = ep_va
            best_y_true, best_y_pred, best_y_scores = cur_true, cur_pred, cur_scores
            tag = " [best]"
        else:
            tag = ""

        if (epoch + 1) % 10 == 0 or tag:
            print(f"Epoch [{epoch + 1:3d}/{EPOCHS}] "
                  f"TrainL: {ep_tl:.4f}  ValL: {ep_vl:.4f}  ValAcc: {ep_va:5.2f}%{tag}")

    train_time = time.time() - train_start

    # 测推理 FPS
    sample_X, _ = next(iter(val_loader))
    fps = measure_fps(model, sample_X)

    print(f"[{model_name}] 训练耗时: {train_time:.1f}s | 推理 FPS: {fps:.1f}")

    return {
        'name'    : model_name,
        'params'  : count_params(model),
        'history' : history,
        'best_acc': best_val_acc,
        'y_true'  : np.array(best_y_true),
        'y_pred'  : np.array(best_y_pred),
        'y_scores': np.array(best_y_scores),
        'train_time': train_time,
        'fps'     : fps,
    }


# ── 评估指标 ──────────────────────────────────────────
def compute_metrics(res):
    y_true, y_pred, y_scores = res['y_true'], res['y_pred'], res['y_scores']
    rep   = classification_report(y_true, y_pred, target_names=CLASSES,
                                  output_dict=True, digits=4, zero_division=0)
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    mAP   = average_precision_score(y_bin, y_scores, average="macro")
    return {
        'accuracy'  : rep['accuracy'] * 100,
        'macro_p'   : rep['macro avg']['precision'] * 100,
        'macro_r'   : rep['macro avg']['recall'] * 100,
        'macro_f1'  : rep['macro avg']['f1-score'] * 100,
        'mAP'       : mAP * 100,
        'per_class_f1': [rep[c]['f1-score'] * 100 for c in CLASSES],
    }


# ── 绘图 ──────────────────────────────────────────────
COLORS = {
    'Deep Res-STGCN':   '#8B0000',
    'ST-GCN':           '#E69F00',
    'MLP':              '#4C72B0',
    'LSTM':             '#DD8452',
    'CNN':              '#55A868',
}


def plot_training_curves(results):
    """只画有训练历史的模型（ST-GCN 是加载的，跳过）"""
    trainable = [r for r in results if r['history'] is not None]
    if not trainable:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves Comparison (Baselines)", fontsize=14, fontweight="bold")
    for r in trainable:
        c = COLORS.get(r['name'], 'gray')
        axes[0].plot(r['history']['val_loss'], color=c, lw=2, label=r['name'])
        axes[1].plot(r['history']['val_acc'],  color=c, lw=2, label=r['name'])
    # 把 Deep Res-STGCN 的 best_acc 画一条横线作为参照
    deep_stgcn = next((r for r in results if r['name'] == 'Deep Res-STGCN'), None)
    if deep_stgcn is not None:
        axes[1].axhline(deep_stgcn['best_acc'], color=COLORS['Deep Res-STGCN'], linestyle='--',
                        lw=2, label=f"Deep Res-STGCN: {deep_stgcn['best_acc']:.2f}%")
    axes[0].set_title("Validation Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[1].set_title("Validation Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    for ax in axes: ax.grid(linestyle="--", alpha=0.4); ax.legend()
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "1_training_curves.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[saved] {p}")


def plot_metric_bars(results, metrics):
    metric_names = ['accuracy', 'macro_p', 'macro_r', 'macro_f1', 'mAP']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'mAP']
    model_names   = [r['name'] for r in results]
    x = np.arange(len(metric_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.suptitle("Overall Metrics Comparison", fontsize=14, fontweight="bold")

    for i, name in enumerate(model_names):
        vals = [metrics[name][m] for m in metric_names]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      color=COLORS.get(name, 'gray'), label=name,
                      alpha=0.9, edgecolor='white')
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                    f"{b.get_height():.1f}", ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10); ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "2_metrics_comparison.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[saved] {p}")


def plot_per_class_f1(results, metrics):
    model_names = [r['name'] for r in results]
    x = np.arange(len(CLASSES))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.suptitle("Per-Class F1-Score Comparison", fontsize=14, fontweight="bold")

    for i, name in enumerate(model_names):
        vals = metrics[name]['per_class_f1']
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      color=COLORS.get(name, 'gray'), label=name,
                      alpha=0.9, edgecolor='white')
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                    f"{b.get_height():.1f}", ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=11)
    ax.set_ylabel("F1-Score (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10); ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "3_per_class_f1.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[saved] {p}")


def save_table(results, metrics):
    rows = []
    for r in results:
        m = metrics[r['name']]
        rows.append({
            'Model'      : r['name'],
            'Params'     : f"{r['params']:,}",
            'Train Time(s)': f"{r['train_time']:.1f}" if r['train_time'] is not None else "—",
            'FPS'        : f"{r['fps']:.1f}",
            'Accuracy(%)': f"{m['accuracy']:.2f}",
            'Precision(%)': f"{m['macro_p']:.2f}",
            'Recall(%)'  : f"{m['macro_r']:.2f}",
            'F1(%)'      : f"{m['macro_f1']:.2f}",
            'mAP(%)'     : f"{m['mAP']:.2f}",
        })
    df = pd.DataFrame(rows)
    csv_p = os.path.join(OUTPUT_DIR, "4_comparison_table.csv")
    md_p  = os.path.join(OUTPUT_DIR, "4_comparison_table.md")
    df.to_csv(csv_p, index=False)
    # 手写 markdown 表格，避免依赖 tabulate
    cols = list(df.columns)
    with open(md_p, 'w', encoding='utf-8') as f:
        f.write("# 模型对比结果\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for _, row in df.iterrows():
            f.write("| " + " | ".join(str(row[c]) for c in cols) + " |\n")
    print(f"[saved] {csv_p}")
    print(f"[saved] {md_p}")
    print("\n" + df.to_string(index=False))


# ── 主流程 ────────────────────────────────────────────
def main():
    print("加载数据...")
    X, y, files, sources = load_data()

    # Cross-source split: 确保同一视频/同一个人的样本不分到 train/val 两边
    train_idx, val_idx = split_by_source(sources, y, test_size=0.2, seed=SEED)
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    train_loader = DataLoader(SkeletonDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(SkeletonDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    # 统计每个类的 train/val 分布
    print(f"训练集: {len(y_tr)} | 验证集: {len(y_val)}")
    for i, cls in enumerate(CLASSES):
        tr_c = (y_tr == i).sum().item()
        vl_c = (y_val == i).sum().item()
        print(f"  {cls}: train={tr_c}, val={vl_c}")

    # 统计来源数
    train_sources = set(sources[train_idx])
    val_sources = set(sources[val_idx])
    print(f"训练集来源数: {len(train_sources)} | 验证集来源数: {len(val_sources)}")
    overlap = train_sources & val_sources
    if overlap:
        print(f"WARNING: {len(overlap)} sources appear in both train and val!")
    else:
        print("OK: no source overlap between train and val.")

    # 四个模型全部从头训练（cross-source 划分，公平对比）
    results = []
    model_specs = [
        ('Deep Res-STGCN', DeepResSTGCN),
        ('ST-GCN', STGCN),
        ('LSTM',   LSTM_Net),
        ('CNN',    CNN),
    ]
    for name, cls in model_specs:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = cls(num_classes=len(CLASSES))
        results.append(train_model(model, name, train_loader, val_loader))

    print("\n\n" + "═" * 60)
    print("汇总评估")
    print("═" * 60)
    metrics = {r['name']: compute_metrics(r) for r in results}

    plot_training_curves(results)
    plot_metric_bars(results, metrics)
    plot_per_class_f1(results, metrics)
    save_table(results, metrics)

    print(f"\n全部结果已保存至 ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
