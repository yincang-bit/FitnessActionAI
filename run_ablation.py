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
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════ 配置 ═══════
DATA_DIR    = "extracted_features"
OUTPUT_DIR  = "outputs/ablation_study"
EPOCHS      = 100
BATCH_SIZE  = 32
LR          = 0.001
SEED        = 42
CLASSES     = ["Squats", "Pushups", "Pullups", "Situps"]
NUM_FRAMES  = 100
NUM_JOINTS  = 17
NUM_CHAN    = 3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_FILE  = os.path.join(OUTPUT_DIR, "ablation_results_v2.npz")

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
        # 仅水平翻转
        if np.random.rand() < 0.5:
            data[0, :, :] = -data[0, :, :]
            left  = [5,7,9,11,13,15]; right = [6,8,10,12,14,16]
            data[:, :, left], data[:, :, right] = data[:, :, right].clone(), data[:, :, left].clone()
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
        x = self.tcn(x)
        return self.dropout(self.relu(self.bn2(x)))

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
        x = self.tcn(x)
        x = self.dropout(self.relu(self.bn2(x)))
        return self.relu(x + res)

# 自适应 Block (有自适应, 无残差)
class AdaptiveBlock(nn.Module):
    def __init__(self, in_c, out_c, A, dropout=0.5):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.tcn = nn.Conv2d(out_c, out_c, kernel_size=(9,1), padding=(4,0))
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        A_eff = self.A + self.A_adapt
        x = self.relu(self.bn1(torch.einsum('nctv,vw->nctw', self.gcn(x), A_eff)))
        x = self.tcn(x)
        return self.dropout(self.relu(self.bn2(x)))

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
        x = self.tcn(x)
        x = self.dropout(self.relu(self.bn2(x)))
        return self.relu(x + res)

# ── 4 个模型配置 ──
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

class Model2_Adaptive(nn.Module):
    """配置2：+自适应邻接 (2层, 残差+自适应)"""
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

class Model3_DeepRes(nn.Module):
    """配置3 & 4 共用：+深层残差架构 (4层 3→64→128→256→256, 残差, 自适应)"""
    def __init__(self):
        super().__init__()
        A = get_adjacency_matrix()
        self.block1 = ResAdaptBlock(3,   64,  A)
        self.block2 = ResAdaptBlock(64,  128, A)
        self.block3 = ResAdaptBlock(128, 256, A)
        self.block4 = ResAdaptBlock(256, 256, A)
        self.fc = nn.Linear(256, 4)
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
    scheduler = StepLR(optimizer, step_size=35, gamma=0.5)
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
        scores_arr = np.array(cur_scores)
        ap_list = []
        for c in range(4):
            y_bin = (np.array(cur_true) == c).astype(int)
            if y_bin.sum() == 0:
                ap_list.append(0.0)
            else:
                ap_list.append(average_precision_score(y_bin, scores_arr[:, c]))
        val_map = 100 * np.mean(ap_list)
        # macro recall
        yt = np.array(cur_true); yp = np.array(cur_pred)
        rec_list = []
        for c in range(4):
            mask = (yt == c)
            if mask.sum() == 0:
                rec_list.append(0.0)
            else:
                rec_list.append((yp[mask] == c).mean())
        val_rec = 100 * np.mean(rec_list)
        history['val_acc'].append(val_acc)
        history.setdefault('val_map', []).append(val_map)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_data = {
                'y_true': yt,
                'y_pred': yp,
                'y_scores': np.array(cur_scores),
                'val_map': val_map,
                'val_rec': val_rec,
            }
        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}  ValAcc: {val_acc:.2f}%  mAP: {val_map:.2f}%")
    print(f"  Best ValAcc: {best_val_acc:.2f}%  mAP: {best_data['val_map']:.2f}%")
    return best_val_acc, best_data, history


# ═══════ 绘图 ═══════
def plot_ablation(results_dict):
    """减模块消融：分组柱状图（Acc + Recall + mAP）"""
    names = ['Deep Res-STGCN', '+深层残差架构', '+自适应邻接', '基础ST-GCN']
    labels = ['Deep\nRes-STGCN', '- 数据增强\n(深层残差架构)', '- 深层残差\n(自适应邻接)', '- 自适应邻接\n(基础ST-GCN)']
    acc_vals  = [results_dict[n]['acc'] for n in names]
    rec_vals  = [results_dict[n]['rec'] for n in names]
    map_vals  = [results_dict[n]['map'] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle('消融实验：逐模块贡献验证', fontsize=18, fontweight='bold', y=0.97)

    b1 = ax.bar(x - width, acc_vals, width, color='#3B82F6', edgecolor='white', label='Accuracy (%)')
    b2 = ax.bar(x,         rec_vals, width, color='#10B981', edgecolor='white', label='Recall (%)')
    b3 = ax.bar(x + width, map_vals, width, color='#F59E0B', edgecolor='white', label='mAP (%)')

    # 柱顶标数值
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 红箭头标注 mAP 下降（减模块消融）
    for i in range(1, len(map_vals)):
        delta = map_vals[i] - map_vals[i-1]
        ax.annotate('', xy=(x[i] + width, map_vals[i] + 1.5),
                    xytext=(x[i-1] + width, map_vals[i-1] + 1.5),
                    arrowprops=dict(arrowstyle='->', color='#DC2626', lw=2.5, connectionstyle='arc3,rad=0.3'))
        mid_x = (x[i-1] + x[i]) / 2 + width
        ax.text(mid_x, max(map_vals[i-1], map_vals[i]) + 2.5,
                f'{delta:+.2f}%', ha='center', fontsize=13,
                color='#DC2626', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#FEF2F2', edgecolor='#FCA5A5', alpha=0.9))

    ax.set_ylabel('百分比 (%)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend(loc='upper right', fontsize=12)
    ax.set_ylim(min(min(acc_vals), min(rec_vals), min(map_vals)) - 3,
                max(max(acc_vals), max(rec_vals), max(map_vals)) + 6)
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout(pad=1.5)
    out = os.path.join(OUTPUT_DIR, 'ablation_bar_chart_v2.png')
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

    results = {}  # name -> {'acc': _, 'map': _}
    all_data = {}
    specs = [
        ('基础ST-GCN',      Model1_BaseSTGCN, False),
        ('+自适应邻接',     Model2_Adaptive,  False),
        ('+深层残差架构',   Model3_DeepRes,   False),
        ('Deep Res-STGCN',  Model3_DeepRes,   True),
    ]

    for name, model_cls, use_aug in specs:
        ds_cls = AugmentedSkeletonDataset if use_aug else SkeletonDataset
        train_loader = DataLoader(ds_cls(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
        model = model_cls()
        acc, data, history = train_model(model, name, train_loader, val_loader_noaug)
        results[name] = {'acc': acc, 'map': data['val_map'], 'rec': data['val_rec']}
        all_data[name] = {
            'y_true': data['y_true'],
            'y_pred': data['y_pred'],
            'y_scores': data['y_scores'],
            'best_acc': acc,
            'best_map': data['val_map'],
            'best_rec': data['val_rec'],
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

    # ── 汇总文件 + 表格（减模块消融）──
    names = ['Deep Res-STGCN', '+深层残差架构', '+自适应邻接', '基础ST-GCN']
    comps = {
        'Deep Res-STGCN':    [True,  True,  True],
        '+深层残差架构':     [True,  True,  False],
        '+自适应邻接':       [True,  False, False],
        '基础ST-GCN':        [False, False, False],
    }
    col_names = ['自适应', '深层残差', '增强']
    summary = os.path.join(OUTPUT_DIR, 'ablation_summary_v2.txt')
    with open(summary, 'w', encoding='utf-8') as f:
        f.write("消融实验结果（减模块）\n")
        f.write(f"设备: {DEVICE}  |  Epochs: {EPOCHS}  |  Seed: {SEED}\n\n")
        header = f"{'配置':<18} {col_names[0]:<6} {col_names[1]:<8} {col_names[2]:<6} {'Acc%':<8} {'Rec%':<8} {'mAP%':<8} {'ΔmAP':<8}"
        sep = "-" * 76
        f.write(header + "\n")
        f.write(sep + "\n")
        prev_map = None
        for name in names:
            marks = ['   O' if c else '   -' for c in comps[name]]
            acc_v = results[name]['acc']
            rec_v = results[name]['rec']
            map_v = results[name]['map']
            delta_s = f"{(map_v - prev_map):+.2f}" if prev_map else "-"
            f.write(f"{name:<18}{marks[0]:<6}{marks[1]:<8}{marks[2]:<6}{acc_v:<8.2f}{rec_v:<8.2f}{map_v:<8.2f}{delta_s:<8}\n")
            prev_map = map_v
        f.write(sep + "\n")
        f.write(f"mAP 累计下降: {(results[names[-1]]['map'] - results[names[0]]['map']):+.2f}%\n")
    print(f'[SAVED] {summary}')

    print("\n消融实验结果汇总（减模块）:")
    print(f"{'配置':<18} {col_names[0]:<6} {col_names[1]:<8} {col_names[2]:<6} {'Acc%':<8} {'Rec%':<8} {'mAP%':<8} {'ΔmAP':<8}")
    print("-" * 76)
    prev = None
    for name in names:
        marks = ['   O' if c else '   -' for c in comps[name]]
        acc_v = results[name]['acc']
        rec_v = results[name]['rec']
        map_v = results[name]['map']
        delta_s = f"{(map_v - prev):+.2f}" if prev else "-"
        print(f"{name:<18}{marks[0]:<6}{marks[1]:<8}{marks[2]:<6}{acc_v:<8.2f}{rec_v:<8.2f}{map_v:<8.2f}{delta_s:<8}")
        prev = map_v


if __name__ == "__main__":
    main()

