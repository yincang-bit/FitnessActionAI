"""
图4-3：四种模型各类别 PR 曲线对比图
2×2 子图，每子图一个动作类别，4条 PR 曲线（4模型×4色）

可独立运行，也可接在 compare_baselines.py 训练完成后调用 plot_pr_curves(results)
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════
# 配置（与 compare_baselines.py 一致）
# ═══════════════════════════════════════════
DATA_DIR       = "extracted_features"
OUTPUT_DIR     = "outputs/comparison_pr_curves"
CACHE_FILE     = os.path.join(OUTPUT_DIR, "pr_curve_data.npz")
EPOCHS         = 80
BATCH_SIZE     = 32
LR             = 0.001
SEED           = 42
CLASSES        = ["Squats", "Pushups", "Pullups", "Situps"]
CLASSES_CN     = ["深蹲 (Squats)", "俯卧撑 (Pushups)", "引体向上 (Pullups)", "仰卧起坐 (Situps)"]
NUM_FRAMES     = 100
NUM_JOINTS     = 17
NUM_CHAN       = 3
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配色：论文指定
MODEL_COLORS = {
    'Deep Res-STGCN':  '#2563EB',   # 蓝
    'ST-GCN':          '#F97316',   # 橙
    'LSTM':            '#16A34A',   # 绿
    'CNN':             '#DC2626',   # 红
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ═══════════════════════════════════════════
# 数据集 & 数据加载（与 compare_baselines.py 完全相同）
# ═══════════════════════════════════════════
import re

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
    name = filename.replace('.npy', '')
    if re.match(r'^[a-z]+_\d+$', name):
        action = name.rsplit('_', 1)[0]
        return f'{action}_continuous'
    m = re.search(r'_g(\d+)_c\d+$', name)
    if m:
        idx = name.rfind('_c')
        return name[:idx]
    m = re.match(r'^(.+)_(\d+)$', name)
    if m:
        return m.group(1)
    return name

def load_data():
    X_list, y_list, files_list, sources_list = [], [], [], []
    for file in os.listdir(DATA_DIR):
        if not file.endswith('.npy'): continue
        data = np.load(os.path.join(DATA_DIR, file))
        if np.sum(data == 0) / data.size > 0.3: continue
        data = np.transpose(data, (2, 0, 1))
        label = -1
        for idx, cls in enumerate(["squats", "pushups", "pullups", "situps"]):
            if cls in file.lower(): label = idx; break
        if label != -1:
            X_list.append(data); y_list.append(label)
            files_list.append(file); sources_list.append(extract_source_id(file))
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list), dtype=torch.long),
            files_list, np.array(sources_list))

def split_by_source(sources, y, test_size=0.2, seed=42):
    unique_sources = np.unique(sources)
    np.random.seed(seed)
    cont_mask = np.array(['_continuous' in s for s in unique_sources])
    cont_sources = unique_sources[cont_mask]
    small_sources = unique_sources[~cont_mask]
    def source_to_label(src):
        for si in np.where(sources == src)[0][:1]: return y[si]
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
    train_sources = [s for s in unique_sources if s not in val_set]
    train_idx = np.where(np.isin(sources, train_sources))[0]
    val_idx   = np.where(np.isin(sources, val_sources))[0]
    return train_idx, val_idx


# ═══════════════════════════════════════════
# 模型定义（与 compare_baselines.py 完全相同）
# ═══════════════════════════════════════════
def get_adjacency_matrix():
    A = np.zeros((NUM_JOINTS, NUM_JOINTS))
    edges = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
             (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
    for i, j in edges: A[i, j] = 1; A[j, i] = 1
    A += np.eye(NUM_JOINTS)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)

class ResSTGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1, dropout=0.5):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))
        self.gcn  = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1  = nn.BatchNorm2d(out_c)
        self.tcn  = nn.Conv2d(out_c, out_c, kernel_size=(9,1), stride=(stride,1), padding=(4,0))
        self.bn2  = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        if in_c != out_c or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=(stride,1)),
                nn.BatchNorm2d(out_c))
        else:
            self.residual = nn.Identity()
    def forward(self, x):
        res = self.residual(x)
        A_eff = self.A + self.A_adapt
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), A_eff)))
        x = self.dropout(self.relu(self.bn2(self.tcn(x))))
        return self.relu(x + res)

class STGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    def forward(self, x):
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), self.A)))
        return self.relu(self.dropout(self.relu(self.bn2(self.tcn(x)))))

class DeepResSTGCN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResSTGCN_Block(3, 64, A, stride=1, dropout=0.4)
        self.block2 = ResSTGCN_Block(64, 64, A, stride=2, dropout=0.4)
        self.block3 = ResSTGCN_Block(64, 128, A, stride=1, dropout=0.4)
        self.block4 = ResSTGCN_Block(128, 128, A, stride=2, dropout=0.4)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class STGCN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = STGCN_Block(3, 64, A)
        self.block2 = STGCN_Block(64, 128, A)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class LSTM_Net(nn.Module):
    def __init__(self, num_classes=4, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(51, hidden_size, num_layers, batch_first=True, dropout=0.5)
        self.fc = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C*V)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class CNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=(9,3), padding=(4,1))
        self.bn1   = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(9,3), padding=(4,1))
        self.bn2   = nn.BatchNorm2d(128)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(F.relu(self.bn2(self.conv2(x))))
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ═══════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════
def train_model(model, model_name, train_loader, val_loader):
    print(f"\n{'═'*60}")
    print(f"训练 [{model_name}]")
    print(f"{'═'*60}")
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
    best_val_acc = 0.0
    best_data = None

    for epoch in range(EPOCHS):
        model.train()
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward(); optimizer.step()
        scheduler.step()

        model.eval()
        cur_true, cur_pred, cur_scores = [], [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                cur_true.extend(y.cpu().tolist())
                cur_pred.extend(out.argmax(1).cpu().tolist())
                cur_scores.extend(F.softmax(out, dim=1).cpu().tolist())

        val_acc = 100 * np.mean(np.array(cur_true) == np.array(cur_pred))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_data = (np.array(cur_true), np.array(cur_scores))
        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}  ValAcc: {val_acc:.2f}%")

    print(f"  Best ValAcc: {best_val_acc:.2f}%")
    return best_data


# ═══════════════════════════════════════════
# PR 曲线绘制
# ═══════════════════════════════════════════
def plot_pr_curves(all_data):
    """
    all_data: {model_name: (y_true, y_scores)}
    """
    model_names = ['Deep Res-STGCN', 'ST-GCN', 'LSTM', 'CNN']
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('四种模型各类别 Precision-Recall 曲线对比', fontsize=18, fontweight='bold', y=0.98)

    for cls_idx, cls_name in enumerate(CLASSES_CN):
        row, col = divmod(cls_idx, 2)
        ax = axes[row][col]

        for model_name in model_names:
            if model_name not in all_data:
                continue
            y_true, y_scores = all_data[model_name]

            # 二值化：当前类为 1，其余为 0
            y_bin = (y_true == cls_idx).astype(int)
            # 取当前类的预测概率
            cls_probs = y_scores[:, cls_idx]

            precision, recall, _ = precision_recall_curve(y_bin, cls_probs)
            ap = average_precision_score(y_bin, cls_probs)

            color = MODEL_COLORS[model_name]
            ax.plot(recall, precision, lw=2.2, color=color, alpha=0.9,
                    label=f'{model_name}  AP={ap:.3f}')

        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel('召回率 Recall', fontsize=14)
        ax.set_ylabel('精确率 Precision', fontsize=14)
        ax.set_title(cls_name, fontsize=16, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=11, loc='lower left')

    plt.tight_layout(pad=2)
    out_path = os.path.join(OUTPUT_DIR, '5_pr_curves_comparison.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'\n[SAVED] {out_path}')
    return out_path


# ═══════════════════════════════════════════
# 混淆矩阵绘制（图4-2）
# ═══════════════════════════════════════════
def plot_confusion_matrix(y_true, y_scores):
    """Deep Res-STGCN 归一化混淆矩阵热力图"""
    y_pred = np.argmax(y_scores, axis=1)
    cm = confusion_matrix(y_true, y_pred, normalize='true')

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)

    labels_cn = ['深蹲', '俯卧撑', '引体向上', '仰卧起坐']
    ax.set_xticks(range(4)); ax.set_xticklabels(labels_cn, fontsize=14)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels_cn, fontsize=14)
    ax.set_xlabel('预测标签 (Predicted)', fontsize=14)
    ax.set_ylabel('真实标签 (True)', fontsize=14)
    ax.set_title('Deep Res-STGCN 混淆矩阵', fontsize=16, fontweight='bold')

    # 标注数值
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='white' if cm[i, j] > 0.5 else '#334155')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, '4_confusion_matrix.png')
    plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[SAVED] {out}')
    return out


# ═══════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════
def main():
    # 检查缓存
    if os.path.exists(CACHE_FILE):
        print(f"加载缓存预测数据: {CACHE_FILE}")
        cached = np.load(CACHE_FILE)
        all_data = {}
        model_names = ['Deep Res-STGCN', 'ST-GCN', 'LSTM', 'CNN']
        for name in model_names:
            all_data[name] = {
                'y_true': cached[f'{name}_y_true'],
                'y_pred': cached[f'{name}_y_pred'],
                'y_scores': cached[f'{name}_y_scores'],
                'best_acc': cached[f'{name}_best_acc'].item(),
            }
    else:
        print("加载数据...")
        X, y, files, sources = load_data()
        train_idx, val_idx = split_by_source(sources, y, test_size=0.3, seed=SEED)
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        print(f"训练集: {len(y_tr)} | 验证集: {len(y_val)} | 设备: {DEVICE}")

        train_loader = DataLoader(SkeletonDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(SkeletonDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

        model_specs = [
            ('Deep Res-STGCN', DeepResSTGCN),
            ('ST-GCN',         STGCN),
            ('LSTM',           LSTM_Net),
            ('CNN',            CNN),
        ]

        all_data = {}
        cache_dict = {}
        for name, cls in model_specs:
            model = cls(num_classes=len(CLASSES))
            y_true, y_scores = train_model(model, name, train_loader, val_loader)
            y_pred = np.argmax(y_scores, axis=1)
            acc = 100 * np.mean(y_true == y_pred)
            all_data[name] = {
                'y_true': y_true, 'y_pred': y_pred,
                'y_scores': y_scores, 'best_acc': acc,
            }
            cache_dict[f'{name}_y_true'] = y_true
            cache_dict[f'{name}_y_scores'] = y_scores
            cache_dict[f'{name}_y_pred'] = y_pred
            cache_dict[f'{name}_best_acc'] = acc
            print(f"  [{name}] Acc={acc:.2f}% | y_true={len(y_true)} | y_scores shape={y_scores.shape}")

        # 缓存：扁平的 numpy 数组
        np.savez(CACHE_FILE, **cache_dict)
        print(f"缓存预测数据至: {CACHE_FILE}")

    # PR曲线需要 (y_true, y_scores) 格式
    pr_data = {k: (v['y_true'], v['y_scores']) for k, v in all_data.items()}
    plot_pr_curves(pr_data)

    # 图4-2：Deep Res-STGCN 混淆矩阵
    if 'Deep Res-STGCN' in all_data:
        d = all_data['Deep Res-STGCN']
        plot_confusion_matrix(d['y_true'], d['y_scores'])

    # 保存汇总指标到文本文件
    summary_path = os.path.join(OUTPUT_DIR, '6_model_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"模型对比实验结果 ({'CPU' if str(DEVICE)=='cpu' else 'GPU'})\n")
        f.write(f"{'═'*50}\n")
        for name, d in all_data.items():
            f.write(f"\n{name}:\n")
            f.write(f"  准确率: {d['best_acc']:.2f}%\n")
            f.write(classification_report(d['y_true'], d['y_pred'],
                    target_names=CLASSES, digits=4, zero_division=0))
    print(f'[SAVED] {summary_path}')


if __name__ == "__main__":
    main()