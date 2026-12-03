# 实验六：基于Inception的Fashion-MNIST图像分类
### 202410315012-张连艺

## 一、实验目的
1. 了解 Inception-v3 的主要网络结构，认识卷积层、批量归一化层和 Inception 多分支模块在图像特征提取中的作用。
2. 使用 Fashion-MNIST 数据集完成图像分类，熟悉数据预处理、数据加载、模型训练、测试和结果可视化流程。


## 二、实验内容
### 1.实验环境导入必要库
- `torch`、`torch.nn`、`torch.optim`：张量计算、网络层与优化器。
- `torch.nn.functional`：交叉熵等函数式接口。
- `torch.utils.data`：数据子集和批次加载。
- `torchvision.datasets`、`torchvision.transforms`、`torchvision.models`：Fashion-MNIST 数据集、图像变换和官方模型。
- `torchsummary`：打印模型结构和参数量。
- `numpy`：随机抽样数据索引。
- `matplotlib.pyplot`：绘制训练结果。

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset
from torchvision import datasets, transforms, models
from torchsummary import summary
import numpy as np
import matplotlib.pyplot as plt
```

### 2.设置参数和设备
批量大小设为 16，训练 10 个 epoch。程序优先使用可用的 CUDA GPU；没有 GPU 时使用 CPU。预训练模型的优化器使用 Adam，学习率为 `1e-4`。

```python
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 3.预处理并加载数据
Fashion-MNIST 图像原始尺寸为 `28×28`、单通道，包含 10 个类别。Inception-v3 的输入为 `3×299×299`，因此代码将图像缩放到 299 像素，并转换为 3 通道。为降低实验计算量，训练集和测试集各随机抽取二十分之一：训练子集约 6,000 张图像，测试子集约 1,000 张图像。随机数生成器使用固定种子 `42`，因此抽样索引可以复现。

```python
# ----1.数据:Fashion-MNIST 3x299x299,仅取20%----
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 20 
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)
```

### 4.加载预训练模型并调整分类层
Inception-v3 原分类层面向 ImageNet 的 1,000 个类别。本实验将 `fc` 替换为 10 类线性层，并把模型移动到当前计算设备。`summary` 用于查看输入尺寸、各层输出形状以及参数数量。
```python
# ----2.导入官方Inception-v3和权重,换fc----
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 打印模型结构
summary(model, input_size=(3, 299, 299))
```

运行结果：


模型摘要显示网络包含多个 `Conv2d`、`BatchNorm2d` 和 `InceptionA/B/C/D/E` 模块，分类层输出维度为 10。原报告中的摘要记录参数总量为 `25,132,754`，其中可训练参数为 `25,132,754`。`Conv2d` 负责局部特征提取，`BatchNorm2d` 对中间特征进行归一化，Inception 模块通过并行分支提取并组合不同尺度的特征。

### 5.训练模型并在测试子集上评估
每轮训练前调用 `model.train()`，然后依次执行前向传播、计算损失、反向传播和参数更新。评估阶段调用 `model.eval()` 并使用 `torch.no_grad()`，避免保存梯度以减少内存和计算开销。下面将原报告中分开的训练与测试代码合并为一个完整代码块，保留其原有流程。

```python
# ----3.训练/测试----
accs, losses = [], []
epochs = 10

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
```

原报告记录的预训练模型结果如下。

### 6.可视化训练结果
代码将每轮测试损失和准确率绘制在两张子图中，并保存到 `res1.png`。

```python
plt.figure(figsize=(10,4))
# Loss 曲线
plt.subplot(1,2,1)
plt.plot(losses, marker='o')
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
# Accuracy 曲线
plt.subplot(1,2,2)
plt.plot(accs, marker='o')
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig("res1.png")
plt.show()
```

## 三、实验结果与分析

1. **模型结构。** 模型摘要展示了 Inception-v3 中基础卷积模块与 Inception 多分支模块的组合。最后的全连接层由原来的 ImageNet 分类输出改为 10 类，符合 Fashion-MNIST 标签数量。
2. **预训练模型训练表现。** 单独记录的预训练实验中，测试准确率从第 0 轮的 `86.40%` 上升到第 9 轮的 `92.10%`，第 8 轮达到 `92.40%`。损失和准确率有波动，但总体表现较好。测试子集只有约 1,000 张图像，模型参数更新也会改变每轮的预测结果，因此曲线不必严格单调。

## 四、实验总结
本实验完成了从 Fashion-MNIST 数据预处理、Inception-v3 预训练模型加载、分类层替换，到训练、评估和绘图的完整流程。通过查看网络摘要，可以把卷积特征提取、批量归一化和 Inception 并行分支与模型整体结构联系起来；通过与随机初始化模型的日志对比，可以观察到在本次有限数据和训练轮数下，预训练模型起步更快、最终测试准确率更高。

实验也表明，结果解释需要结合预处理、数据划分和超参数设置。后续若进一步提高实验严谨性，应使用与预训练权重匹配的输入归一化方式，分离验证集与测试集，并通过多次重复实验评估结果稳定性。

