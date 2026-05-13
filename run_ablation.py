"""
消融实验：逐项验证 Deep Res-STGCN 各项改进的独立贡献
5 个配置，在相同跨视频源划分条件下训练，生成图4-4 柱状图
配置:
  1) 基础 ST-GCN (2层)
  2) + 残差连接
  3) + 自适应邻接矩阵
  4) + 深层架构 (4层 + 时序降采样)
  5) + 数据增强 = Deep Res-STGCN (最终版)
"""
import os, sys, re, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════ 配置 ═══════
DATA_DIR    = "extracted_features"
OUTPUT_DIR  = "outputs/ablation_study"
EPOCHS      = 80
BATCH_SIZE  = 32
LR          = 0.001
SEED        = 42
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]
NUM_FRAMES  = 100
NUM_JOINTS  = 17
NUM_CHAN    = 3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_FILE  = os.path.join(OUTPUT_DIR, "ablation_results.npz")

os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ═══════ 数据加载（与 compare_baselines.py 完全一致）═══════
class SkeletonDataset(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        data = self.X[idx].clone()
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]

class AugmentedSkeletonDataset(Dataset):
    """带数据增强的数据集（仅用于配置5的训练）"""
    def __init__(self, X, y, augment=True):
        self.X, self.y, self.augment = X, y, augment
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        data = self.X[idx].clone()
        if self.augment:
            data = self._augment(data)
        coords = data[:2, :, :]
        mean = coords.mean(dim=(1, 2), keepdim=True)
        std  = coords.std(dim=(1, 2), keepdim=True) + 1e-5
        data[:2, :, :] = (coords - mean) / std
        return data, self.y[idx]

    def _augment(self, data):
        if np.random.rand() < 0.5:
            data[0, :, :] = -data[0, :, :]
            left  = [5,7,9,11,13,15]; right = [6,8,10,12,14,16]
            data[:, :, left], data[:, :, right] = data[:, :, right].clone(), data[:, :, left].clone()
        if np.random.rand() < 0.5:
            noise = torch.randn_like(data[:2]) * 0.02
            data[:2] += noise
        if np.random.rand() < 0.5:
            scale = 0.9 + np.random.rand() * 0.2
            data[:2] *= scale
        return data

def extract_source_id(filename):
    name = filename.replace('.npy', '')
    if re.match(r'^[a-z]+_\d+$', name):
        return f'{name.rsplit("_", 1)[0]}_continuous'
    m = re.search(r'_g(\d+)_c\d+$', name)
    if m:
        idx = name.rfind('_c'); return name[:idx]
    m = re.match(r'^(.+)_(\d+)$', name)
    if m: return m.group(1)
    return name

def load_data():
    X_list, y_list, files_list, sources_list = [], [], [], []
    for file in os.listdir(DATA_DIR):
        if not file.endswith('.npy'): continue
        data = np.load(os.path.join(DATA_DIR, file))
        if np.sum(data == 0) / data.size > 0.3: continue
        data = np.transpose(data, (2, 0, 1))
        label = -1
        for idx, cls in enumerate(["squats","pushups","pullups","situps"]):
            if cls in file.lower(): label = idx; break
        if label != -1:
            X_list.append(data); y_list.append(label)
            files_list.append(file); sources_list.append(extract_source_id(file))
    return (torch.tensor(np.array(X_list), dtype=torch.float32),
            torch.tensor(np.array(y_list), dtype=torch.long),
            np.array(sources_list))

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


# ═══════ 模型定义 ═══════
def get_adjacency_matrix():
    A = np.zeros((NUM_JOINTS, NUM_JOINTS))
    edges = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),
             (5,7),(7,9),(6,8),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
    for i, j in edges: A[i, j] = 1; A[j, i] = 1
    A += np.eye(NUM_JOINTS)
    D = np.diag(np.sum(A, axis=1) ** -0.5)
    return torch.tensor(np.dot(D, np.dot(A, D)), dtype=torch.float32)

# 基础 ST-GCN Block (无残差, 无自适应)
class STGCN_Block(nn.Module):
    def __init__(self, in_c, out_c, A, dropout=0.5):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), self.A)))
        return self.relu(self.bn2(self.dropout(self.tcn(x))))

# 残差 Block (有残差, 无自适应)
class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1, dropout=0.5):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), stride=(stride,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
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
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), self.A)))
        x = self.bn2(self.dropout(self.tcn(x)))
        return self.relu(x + res)

# 残差+自适应 Block
class ResAdaptBlock(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1, dropout=0.5):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), stride=(stride,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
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
        x = self.bn2(self.dropout(self.tcn(x)))
        return self.relu(x + res)

# ── 5 个模型配置 ──
class Model1_BaseSTGCN(nn.Module):
    """配置1：基础 ST-GCN (2层, 无残差, 无自适应)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = STGCN_Block(3, 64, A)
        self.block2 = STGCN_Block(64, 128, A)
        self.fc = nn.Linear(128, 4)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class Model2_Residual(nn.Module):
    """配置2：+残差连接 (2层, 残差, 无自适应)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResidualBlock(3, 64, A)
        self.block2 = ResidualBlock(64, 128, A)
        self.fc = nn.Linear(128, 4)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class Model3_Adaptive(nn.Module):
    """配置3：+自适应邻接 (2层, 残差, 自适应)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResAdaptBlock(3, 64, A)
        self.block2 = ResAdaptBlock(64, 128, A)
        self.fc = nn.Linear(128, 4)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class Model4_Deep(nn.Module):
    """配置4：+深层架构 (4层+时序降采样, 残差, 自适应, 无增强)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResAdaptBlock(3,   64,  A, stride=1, dropout=0.4)
        self.block2 = ResAdaptBlock(64,  64,  A, stride=2, dropout=0.4)
        self.block3 = ResAdaptBlock(64,  128, A, stride=1, dropout=0.4)
        self.block4 = ResAdaptBlock(128, 128, A, stride=2, dropout=0.4)
        self.fc = nn.Linear(128, 4)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)

class Model5_Full(nn.Module):
    """配置5：Deep Res-STGCN (4层+残差+自适应+增强)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResAdaptBlock(3,   64,  A, stride=1, dropout=0.4)
        self.block2 = ResAdaptBlock(64,  64,  A, stride=2, dropout=0.4)
        self.block3 = ResAdaptBlock(64,  128, A, stride=1, dropout=0.4)
        self.block4 = ResAdaptBlock(128, 128, A, stride=2, dropout=0.4)
        self.fc = nn.Linear(128, 4)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        return self.fc(x)


# ═══════ 训练 ═══════
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_model(model, model_name, train_loader, val_loader):
    print(f"\n{'═'*50}")
    print(f"训练 [{model_name}] | 参数量: {count_params(model):,}")
    print(f"{'═'*50}")
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
    best_val_acc, best_data = 0.0, None
    history = {'val_acc': []}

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
        history['val_acc'].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_data = {
                'y_true': np.array(cur_true),
                'y_pred': np.array(cur_pred),
                'y_scores': np.array(cur_scores),
            }
        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}  ValAcc: {val_acc:.2f}%")
    print(f"  Best ValAcc: {best_val_acc:.2f}%")
    return best_val_acc, best_data, history


# ═══════ 绘图 ═══════
def plot_ablation(results_dict):
    """柱状图：5配置准确率逐步提升，红箭头标注增量"""
    configs = ['基础ST-GCN\n(2层)', '+残差连接', '+自适应\n邻接', '+深层架构\n(4层)', 'Deep\nRes-STGCN\n(+增强)']
    names   = ['基础ST-GCN', '+残差连接', '+自适应邻接', '+深层架构', 'Deep Res-STGCN']
    values  = [results_dict[n] for n in names]

    # 蓝色渐变（由浅到深）
    blues = ['#93C5FD', '#60A5FA', '#3B82F6', '#2563EB', '#1D4ED8']

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle('消融实验：各项改进对验证准确率的贡献', fontsize=15, fontweight='bold', y=0.97)

    bars = ax.bar(configs, values, color=blues, edgecolor='white', width=0.55, alpha=0.92)

    # 柱顶标数值
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 红箭头标注增量
    for i in range(1, len(values)):
        delta = values[i] - values[i-1]
        mid_x = (bars[i-1].get_x() + bars[i-1].get_width()/2 + bars[i].get_x() + bars[i].get_width()/2) / 2
        y_top = max(values[i-1], values[i]) + 1.5
        ax.annotate('', xy=(bars[i].get_x() + bars[i].get_width()/2, values[i] + 0.3),
                    xytext=(bars[i-1].get_x() + bars[i-1].get_width()/2, values[i-1] + 0.3),
                    arrowprops=dict(arrowstyle='->', color='#DC2626', lw=2.5, connectionstyle='arc3,rad=0.3'))
        ax.text(mid_x, y_top, f'+{delta:.2f}%', ha='center', fontsize=11,
                color='#DC2626', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#FEF2F2', edgecolor='#FCA5A5', alpha=0.9))

    ax.set_ylabel('验证准确率 (%)', fontsize=12)
    ax.set_ylim(min(values) - 3, max(values) + 5)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.tick_params(axis='x', labelsize=9)

    plt.tight_layout(pad=1.5)
    out = os.path.join(OUTPUT_DIR, 'ablation_bar_chart.png')
    plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'\n[SAVED] {out}')


# ═══════ 主流程 ═══════
def main():
    if os.path.exists(CACHE_FILE):
        print(f"加载缓存: {CACHE_FILE}")
        cached = np.load(CACHE_FILE, allow_pickle=True)
        results = cached['results'].item()
        all_data = cached['all_data'].item() if 'all_data' in cached else None
        plot_ablation(results)
        if all_data:
            print(f"已加载 {len(all_data)} 组完整预测数据")
        return

    print("加载数据...")
    X, y, sources = load_data()
    train_idx, val_idx = split_by_source(sources, y, test_size=0.2, seed=SEED)
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    print(f"训练集: {len(y_tr)} | 验证集: {len(y_val)} | 设备: {DEVICE}")

    val_loader_noaug = DataLoader(SkeletonDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    results = {}
    all_data = {}
    specs = [
        ('基础ST-GCN',    Model1_BaseSTGCN, False),
        ('+残差连接',     Model2_Residual,   False),
        ('+自适应邻接',   Model3_Adaptive,   False),
        ('+深层架构',     Model4_Deep,       False),
        ('Deep Res-STGCN', Model5_Full,      True),
    ]

    for name, model_cls, use_aug in specs:
        ds_cls = AugmentedSkeletonDataset if use_aug else SkeletonDataset
        train_loader = DataLoader(ds_cls(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
        model = model_cls()
        acc, data, history = train_model(model, name, train_loader, val_loader_noaug)
        results[name] = acc
        all_data[name] = {
            'y_true': data['y_true'],
            'y_pred': data['y_pred'],
            'y_scores': data['y_scores'],
            'best_acc': acc,
            'history': history,
            'params': count_params(model),
        }
        print(f"  -> 缓存数据: y_true={len(data['y_true'])}, y_pred={len(data['y_pred'])}, scores={data['y_scores'].shape}")

    # 完整缓存
    np.savez(CACHE_FILE, results=results, all_data=all_data)
    print(f"\n缓存至: {CACHE_FILE}")
    print(f"  - results: {len(results)} 配置的准确率")
    print(f"  - all_data: 包含 y_true / y_pred / y_scores / history / params")

    plot_ablation(results)

    # 汇总文件
    summary = os.path.join(OUTPUT_DIR, 'ablation_summary.txt')
    with open(summary, 'w', encoding='utf-8') as f:
        f.write("消融实验结果\n")
        f.write(f"{'═'*50}\n")
        f.write(f"设备: {DEVICE}  |  Epochs: {EPOCHS}  |  Seed: {SEED}\n\n")
        prev_name = None
        for name in ['基础ST-GCN', '+残差连接', '+自适应邻接', '+深层架构', 'Deep Res-STGCN']:
            acc = results[name]
            if prev_name:
                delta = acc - results[prev_name]
                f.write(f"{name}: {acc:.2f}%  (Δ={delta:+.2f}%)\n")
            else:
                f.write(f"{name}: {acc:.2f}%\n")
            prev_name = name
        f.write(f"\n累计提升: {results['Deep Res-STGCN'] - results['基础ST-GCN']:+.2f}%\n")
    print(f'[SAVED] {summary}')
    print("\n消融实验结果汇总:")
    prev = None
    for name in ['基础ST-GCN', '+残差连接', '+自适应邻接', '+深层架构', 'Deep Res-STGCN']:
        delta = f"  (Δ={results[name] - prev:+.2f}%)" if prev else ""
        print(f"  {name}: {results[name]:.2f}%{delta}")
        prev = results[name]


if __name__ == "__main__":
    main()
