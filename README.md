# 基于视频的人体姿态估计与健身动作质量评估系统

这是一个面向毕业设计场景的智能健身动作分析项目。系统使用 YOLOv8-Pose 提取人体 17 个关键点，再通过 ST-GCN / Deep Res-STGCN 对动作类别进行识别，并结合关节角度、左右对称性和动作阶段状态机，对健身动作进行计数、质量评分和实时纠错反馈。

当前支持 4 类动作：

- 深蹲 Squats
- 俯卧撑 Pushups
- 引体向上 Pullups
- 仰卧起坐 Situps

## 功能概览

- 实时摄像头分析：打开摄像头后逐帧检测人体骨架，满 100 帧后进行动作识别。
- 视频文件分析：选择本地视频后先完成整段处理，再进行结果回放。
- 动作识别：使用 Deep Res-STGCN 对骨架序列分类。
- 动作计数：基于动作阶段状态机统计完成次数。
- 质量评估：输出 0-100 质量分、对称性分数和纠错提示。
- 可视化界面：PySide6 桌面端显示视频、当前动作、计数、质量条、对称性条和历史记录。
- 模型训练与对比：包含 ST-GCN、Res-STGCN、改进 ST-GCN、Deep Res-STGCN 训练脚本和基线对比脚本。

## 项目结构

```text
BYSJ/
├── ultimate_app.py                 # 主程序：PySide6 桌面应用
├── evaluate_model.py               # 模型评估脚本，输出混淆矩阵、ROC、PR 等图表
├── compare_baselines.py            # 多模型基线对比实验
├── APP_FLOW.md                     # 系统流程与改进记录
├── yolov8n-pose.pt                 # YOLOv8n-Pose 权重
├── yolov8s-pose.pt                 # YOLOv8s-Pose 权重，主程序默认使用
├── models/                         # ST-GCN 系列模型权重
├── train_scripts/                  # 训练脚本
├── extracted_features/             # 已提取的骨架序列特征 .npy
├── test/                           # 测试视频与离线视频处理脚本
├── outputs/                        # 实验输出结果
├── logs/                           # 训练/对比日志
├── 数据处理/                       # 数据处理相关文件
├── 数据集压缩包/                   # 原始数据集压缩包或解压文件
└── 毕业设计相关文件/               # 论文、开题、中期等文档
```

## 环境要求

建议使用 Python 3.9。核心依赖包括：

- torch
- torchvision
- ultralytics
- opencv-python
- numpy
- PySide6
- scikit-learn
- matplotlib
- seaborn
- pandas

当前项目中没有 `requirements.txt`。如果需要重新配置环境，可先创建虚拟环境：

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install torch torchvision ultralytics opencv-python numpy PySide6 scikit-learn matplotlib seaborn pandas
```

注意：当前目录中的 `venv` 可能已经失效，因为 `venv/pyvenv.cfg` 指向了旧的 Python 安装路径。如果运行 `.\venv\Scripts\python.exe` 报错，建议删除旧虚拟环境后重新创建。

## 快速运行

在项目根目录执行：

```powershell
python ultimate_app.py
```

主程序会加载：

- 姿态估计模型：`yolov8s-pose.pt`
- 动作识别模型：`models/stgcn_deep_res_improved.pth`

启动后可以：

- 点击“开始分析”使用摄像头实时分析。
- 选择本地视频文件进行离线处理与回放。
- 使用空格键开始/停止分析。
- 使用 `Ctrl + O` 选择视频文件。
- 使用 `Ctrl + R` 重置分析状态。

## 训练模型

训练脚本位于 `train_scripts/` 目录。脚本默认从 `../extracted_features` 读取骨架特征，因此建议先进入训练脚本目录再运行。

```powershell
cd train_scripts
python train_stgcn.py
python train_stgcn_res.py
python train_stgcn_improved.py
python train_stgcn_deep.py
```

各脚本作用：

- `train_stgcn.py`：基础 ST-GCN 模型。
- `train_stgcn_res.py`：残差 ST-GCN 模型。
- `train_stgcn_improved.py`：加入数据增强等改进的 ST-GCN。
- `train_stgcn_deep.py`：Deep Res-STGCN 改进版。

已有模型权重位于 `models/`：

```text
models/stgcn_thesis_model.pth
models/stgcn_res_model.pth
models/stgcn_improved_model.pth
models/stgcn_deep_res_improved.pth
```

## 模型评估

在项目根目录运行：

```powershell
python evaluate_model.py
```

默认配置：

- 数据目录：`extracted_features`
- 模型权重：`models/stgcn_thesis_model.pth`
- 输出目录：`eval_results`

脚本会生成：

- 混淆矩阵
- 每类 Precision / Recall / F1 柱状图
- ROC 曲线
- PR 曲线

## 基线模型对比

在项目根目录运行：

```powershell
python compare_baselines.py
```

默认输出目录：

```text
outputs/comparison_results_v5_noMLP
```

该脚本会对不同模型进行训练或评估，并输出训练曲线、指标对比图、每类 F1 对比图和结果表格。

## 离线视频处理脚本

`test/process_video.py` 是较早版本的离线视频处理脚本，可以对单个视频叠加动作识别结果并输出新视频。

需要注意：该脚本默认模型路径为：

```python
MODEL_PATH = "../models/stgcn_action_model.pth"
```

但当前 `models/` 目录中没有 `stgcn_action_model.pth`。如果要使用该脚本，需要将路径改为已有权重，或重新训练并导出对应模型。

## 数据说明

`extracted_features/` 中的 `.npy` 文件是动作骨架序列特征。训练和评估脚本默认读取该目录，并根据文件名中的动作关键词自动生成标签。

数据格式约定：

- 原始单个样本通常包含 100 帧。
- 每帧包含 17 个 COCO 关键点。
- 每个关键点包含 `(x, y, confidence)` 三个通道。
- 模型输入会转换为 `(C, T, V)`，即 `(3, 100, 17)`。

标签关键词：

- `squats`
- `pushups`
- `pullups`
- `situps`

## 系统流程

整体流程如下：

```text
视频帧 / 摄像头
    ↓
YOLOv8-Pose 提取人体关键点
    ↓
100 帧滑动窗口缓存
    ↓
Deep Res-STGCN 动作分类
    ↓
对应动作分析器计算角度、阶段、次数和质量
    ↓
PySide6 界面展示视频、计数、评分和纠错反馈
```

主程序中的 4 个动作分析器：

- `SquatAnalyzer`：深蹲分析，关注膝角、髋角、左右对称和动作深度。
- `PushupAnalyzer`：俯卧撑分析，关注肘角、身体稳定和完成幅度。
- `PullupAnalyzer`：引体向上分析，关注肘角、下巴过杆和完整伸展。
- `SitupAnalyzer`：仰卧起坐分析，关注躯干屈曲角度和动作幅度。

## 常见问题

### 1. 运行虚拟环境 Python 时报错

如果出现类似 “Unable to create process” 的错误，说明当前 `venv` 指向的基础 Python 已不存在。重新创建虚拟环境即可。

### 2. 摄像头无法打开

请确认摄像头没有被其他软件占用，并检查 OpenCV 是否能访问默认设备 `0`。也可以在代码中修改 `video_source` 或通过界面选择视频文件分析。

### 3. 模型文件找不到

主程序要求以下文件存在：

```text
yolov8s-pose.pt
models/stgcn_deep_res_improved.pth
```

如果移动了项目目录，请确保从项目根目录运行程序，或者将代码中的相对路径改为正确路径。

### 4. 中文显示乱码

源码和文档建议使用 UTF-8 打开。PowerShell 某些默认编码环境可能会把中文显示成乱码，但文件内容本身仍可能是 UTF-8。

## 开发建议

- 建议初始化 Git 仓库，避免后续改动无法追踪。
- 建议补充 `requirements.txt`，方便复现实验环境。
- 建议统一模型文件命名，尤其是 `test/process_video.py` 中的旧模型路径。
- 建议把大数据集、视频、权重文件加入 `.gitignore`，只管理源码、配置和文档。
- 建议将 `ultimate_app.py` 后续拆分为模型、分析器、视频线程和 UI 模块，便于维护。

## 入口文件

项目正式入口是：

```text
ultimate_app.py
```

`main.py` 仍是 PyCharm 默认示例脚本，不参与系统运行。
