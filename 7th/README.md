# 实验7：ResNet残差网络
### 202410315012-张连艺

## 一、实验目的

本次实验基于 ResNet-18 的标准网络架构与预训练权重，在 Fashion-MNIST 数据集上完成图像分类任务。实验通过加载预训练 ResNet-18 模型开展训练，深入理解残差网络的结构特点，掌握迁移学习的基本原理与实现流程。

## 二、实验内容

### 1.导入必要库

- `torch`：PyTorch 的核心库，负责张量运算以及 GPU 加速计算。
- `torch.nn`：神经网络模块，提供各类网络层、损失函数和模型定义方式。
- `torch.optim`：优化器模块，包含 Adam、SGD 等参数更新算法。
- `torch.nn.functional`：提供函数形式的网络运算接口，如激活函数、损失计算。
- `torch.utils.data`：可以从完整数据集中选取部分样本构造子集，减少训练的数据量，降低训练开销。
- `torchvision`：面向计算机视觉的工具包。其中 datasets 用来加载标准数据集，transforms 负责图像预处理，models 可以直接调用官方模型与对应的预训练权重。
- `matplotlib.pyplot`：绘图工具，用来绘制训练曲线和展示图像。
- `torchsummary`：输出网络结构信息，统计每一层的参数规模。
- `sklearn.metrics`：模型评估工具，用于生成混淆矩阵。
- `seaborn`：可视化库，以热力图展示混淆矩阵。
- `numpy`：基础数值计算库。


```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
```

### 2.设置参数和设备

设置批次大小为 16，代表每一轮训练一次性送入 16 张图像；总共设置 10 个训练轮次。程序自动判断环境，优先使用显卡加速，当没有可用显卡时自动切换到 CPU 运行。

```python
batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 3.加载数据

ResNet-18 预训练模型适配的输入是三通道、分辨率 224×224 的图像。Fashion-MNIST 原图是 28×28 的单通道灰度图，因此需要对图像做变换，调整尺寸并扩展成三通道格式，保证和网络输入要求一致，充分发挥预训练权重的效果。

为缩短训练时间，实验从全部训练集和测试集中随机抽取一部分样本，构造实验子集。

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST(
    root='data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST(
    root='data', train=False, download=True, transform=transform)

n = 5  # 使用 1/n 数据
rng = np.random.default_rng(42)

train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False)
```

### 4.导入官方模型
加载带有默认预训练权重的 ResNet-18，修改最后的全连接层输出维度为 10，匹配数据集十个类别的分类任务。把模型迁移到选定的运算设备上，使用 Adam 优化器，同时打印模型结构和参数信息。

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)
# 打印模型结构
summary(model, input_size=(3, 224, 224))
```

```
输出：
    Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01
----------------------------------------------------------------

```
打印出的网络信息可以看出，ResNet-18 保留了标准的特征提取主干。网络输入为三通道 224×224 的图像，最开始经过基础特征提取模块，之后串联 8 个 BasicBlock 残差模块。每个残差模块内部包含卷积、归一化和激活操作。随着特征向前传递，通道数量不断增加，图像的空间尺寸不断缩小，逐步提取更高层次的语义特征。网络末端经过池化后接入自定义全连接层，输出分类结果。

### 5.训练及测试

模型加载完成后，编写循环完成训练与测试。训练阶段切换到训练模式，把数据送到对应设备，每次迭代先清空梯度，再完成前向传播，计算交叉熵损失，接着反向传播求解梯度，由优化器更新参数。

测试阶段切换为评估模式，关闭梯度计算，只执行前向推理。程序累计每一轮的测试损失，统计预测正确的样本数量，一轮测试结束后计算平均损失和准确率，保存指标并打印结果。
  
```python
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
```

```
    model.eval()
    correct = 0
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = correct / len(test_dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{epochs}]  "f" Loss: {avg_loss:.4f}  Acc: {acc:.4f}")
```

```
输出结果：
Epoch [1/10]   Loss: 0.2836  Acc: 0.9215
Epoch [2/10]   Loss: 0.2850  Acc: 0.9175
Epoch [3/10]   Loss: 0.2905  Acc: 0.9195
Epoch [4/10]   Loss: 0.3014  Acc: 0.9220
Epoch [5/10]   Loss: 0.3193  Acc: 0.9180
Epoch [6/10]   Loss: 0.3218  Acc: 0.9200
Epoch [7/10]   Loss: 0.3025  Acc: 0.9250
Epoch [8/10]   Loss: 0.3141  Acc: 0.9205
Epoch [9/10]   Loss: 0.3251  Acc: 0.9240
Epoch [10/10]   Loss: 0.3305  Acc: 0.9245
```

### 6.可视化训练结果

利用保存好的准确率与损失数据绘制曲线，直观观察模型收敛趋势，图像保存后用于后续结果分析。

```python
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(losses, marker='o')
plt.title("Test Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.subplot(1, 2, 2)
plt.plot(accs, marker='o')
plt.title("Test Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("resnet18_loss_acc.png")
plt.show()
```

<img width="1000" height="400" alt="resnet18_loss_acc" src="https://github.com/user-attachments/assets/740681f1-274a-4dfe-8a46-85c0e24e4f3c" />


### 7.混淆矩阵
收集测试集全部真实标签与预测标签，生成混淆矩阵，借助热力图展示各类别的分类情况，方便观察模型容易混淆的类别。

```python
class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("resnet18_confusion_matrix.png")
plt.show()
```

<img width="800" height="600" alt="resnet18_confusion_matrix" src="https://github.com/user-attachments/assets/baeb87f5-b7a8-4f5c-b9a8-64f38c78765e" />


### 8.迁移学习对比

实验设置两组对照，一组加载预训练权重，另一组从零随机初始化权重训练模型。预训练模型采用较小学习率，随机初始化模型使用更大的学习率，分别记录训练日志并绘制对比曲线，验证迁移学习带来的效果差异。

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os

batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs("res", exist_ok=True)

transform = transforms.Compose([ transforms.Resize(224),transforms.Grayscale(num_output_channels=3),transforms.ToTensor()])
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
n = 10  # 选取 1/n 的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)
train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)

def train_model(use_pretrained=True):
    """训练 ResNet-18 模型并返回测试结果"""
    if use_pretrained:
        print("\n=== 使用预训练权重 ===")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        lr = 1e-4
    else:
        print("\n=== 不使用预训练权重 ===")
        model = models.resnet18(weights=None)
        lr = 1e-3
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    print("\n模型结构摘要:")
    summary(model, input_size=(3, 224, 224))

    accs, losses = [], []
    for epoch in range(epochs):
        # --- 训练 ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()
        # --- 测试 ---
        model.eval()
        correct, total_loss, all_preds, all_labels = 0, 0.0, [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                total_loss += F.cross_entropy(out, y).item()
                preds = out.argmax(1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        acc = correct / len(test_loader.dataset)
        avg_loss = total_loss / len(test_loader)
        accs.append(acc)
        losses.append(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.4f}  Acc: {acc:.4f}")
    return accs, losses, model, all_labels, all_preds
accs_no_pretrain, losses_no_pretrain, model_no_pretrain, labels_no_pretrain, preds_no_pretrain = train_model(use_pretrained=False)
accs_pretrain, losses_pretrain, model_pretrain, labels_pretrain, preds_pretrain = train_model(use_pretrained=True)

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(losses_pretrain, 'o-', label='With Pretrained Weights', color='red')
plt.plot(losses_no_pretrain, 's-', label='Without Pretrained Weights', color='green')
plt.title("Test Loss Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(accs_pretrain, 'o-', label='With Pretrained Weights', color='red')
plt.plot(accs_no_pretrain, 's-', label='Without Pretrained Weights', color='green')
plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("res/resnet18_loss_acc_comparison.png")
plt.show()
```
```
              无预训练权重                                   有预训练权重
Epoch [1/10]  Loss: 0.5782  Acc: 0.7970    |  Epoch [1/10]  Loss: 0.5062  Acc: 0.8410
Epoch [2/10]  Loss: 0.5282  Acc: 0.8120    |  Epoch [2/10]  Loss: 0.3746  Acc: 0.8780
Epoch [3/10]  Loss: 0.4549  Acc: 0.8430    |  Epoch [3/10]  Loss: 0.3229  Acc: 0.8930
Epoch [4/10]  Loss: 0.4038  Acc: 0.8530    |  Epoch [4/10]  Loss: 0.3200  Acc: 0.9030
Epoch [5/10]  Loss: 0.4153  Acc: 0.8560    |  Epoch [5/10]  Loss: 0.2858  Acc: 0.9040
Epoch [6/10]  Loss: 0.4488  Acc: 0.8560    |  Epoch [6/10]  Loss: 0.2880  Acc: 0.9070
Epoch [7/10]  Loss: 0.4476  Acc: 0.8630    |  Epoch [7/10]  Loss: 0.2875  Acc: 0.8990
Epoch [8/10]  Loss: 0.4234  Acc: 0.8760    |  Epoch [8/10]  Loss: 0.2926  Acc: 0.9000
Epoch [9/10]  Loss: 0.5127  Acc: 0.8530    |  Epoch [9/10]  Loss: 0.2872  Acc: 0.9040
Epoch [10/10]  Loss: 0.5847  Acc: 0.8610   |  Epoch [10/10]  Loss: 0.3030  Acc: 0.9090
```

```
输出结果：
=== 不使用预训练权重 ===

模型结构摘要:
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01
----------------------------------------------------------------
Epoch [1/10]  Loss: 2.2871  Acc: 0.4980
Epoch [2/10]  Loss: 0.5343  Acc: 0.8180
Epoch [3/10]  Loss: 0.8466  Acc: 0.7320
Epoch [4/10]  Loss: 0.4920  Acc: 0.8260
Epoch [5/10]  Loss: 0.4555  Acc: 0.8410
Epoch [6/10]  Loss: 0.3628  Acc: 0.8600
Epoch [7/10]  Loss: 0.3931  Acc: 0.8640
Epoch [8/10]  Loss: 0.4092  Acc: 0.8440
Epoch [9/10]  Loss: 0.3722  Acc: 0.8770
Epoch [10/10]  Loss: 0.4032  Acc: 0.8740

=== 使用预训练权重 ===

模型结构摘要:
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01
----------------------------------------------------------------
Epoch [1/10]  Loss: 0.2860  Acc: 0.8950
Epoch [2/10]  Loss: 0.2662  Acc: 0.8990
Epoch [3/10]  Loss: 0.2797  Acc: 0.9070
Epoch [4/10]  Loss: 0.2915  Acc: 0.9000
Epoch [5/10]  Loss: 0.2985  Acc: 0.9040
Epoch [6/10]  Loss: 0.2760  Acc: 0.9150
Epoch [7/10]  Loss: 0.3692  Acc: 0.8880
Epoch [8/10]  Loss: 0.2790  Acc: 0.9240
Epoch [9/10]  Loss: 0.3400  Acc: 0.9170
Epoch [10/10]  Loss: 0.4453  Acc: 0.8980
```

<img width="1400" height="500" alt="resnet18_loss_acc_comparison" src="https://github.com/user-attachments/assets/e4b2f793-26e9-45f4-ae4b-d6dd9f8d9d4e" />



## 三、实验结果与分析

### 1.模型训练结果分析：
本次实验采用预训练 ResNet-18 模型对 Fashion-MNIST 数据集进行分类，设置批次大小为 16，训练轮数为 10，并从训练集和测试集中分别随机抽取五分之一的数据进行实验。经过图像尺寸调整和灰度图转三通道处理后，将数据输入 ResNet-18 网络进行训练。

从训练输出结果可以看出，模型在第一轮测试时的损失为 0.2836，准确率为 92.15%。随着训练轮数增加，模型准确率整体保持在较高水平，虽然中间存在一定波动，但始终维持在 91% 以上。第七轮准确率达到最高值 92.50%，第十轮准确率为 92.45%，测试损失为 0.3305。

从损失曲线和准确率曲线可以看出，模型在训练初期已经具有较好的分类能力，后续训练主要是在已有特征基础上进行调整。准确率整体变化较为平稳，说明预训练 ResNet-18 能够较好地适应 Fashion-MNIST 数据集的分类任务。不过，随着训练轮数增加，测试损失并没有持续下降，反而出现了一定程度的上升，说明模型的预测置信度可能存在波动，继续训练并不一定能够带来更好的测试效果。
  
### 2.混淆矩阵分析：
为了进一步分析模型在不同类别上的分类效果，本次实验利用 sklearn 中的 confusion_matrix 函数计算混淆矩阵，并使用 Seaborn 绘制热力图。

混淆矩阵以真实类别作为纵坐标，以预测类别作为横坐标，对角线上的数值表示分类正确的样本数量，非对角线上的数值则表示被错误分类的样本数量。通过观察混淆矩阵，可以直观地了解模型在十个类别上的分类情况，并分析不同服饰类别之间可能存在的识别困难。

Fashion-MNIST 数据集中的服饰图像具有一定的相似性，例如部分上衣、外套和衬衫在外观轮廓上比较接近，因此模型在提取特征时可能出现类别混淆。混淆矩阵能够帮助我们发现这些问题，也说明仅通过整体准确率还不足以全面评价模型的分类能力，还需要结合各类别的具体预测情况进行分析。

### 3.迁移学习对比实验分析：
为了验证迁移学习在图像分类任务中的作用，本次实验进一步设计了两组对照实验，分别使用预训练权重和随机初始化权重训练 ResNet-18 模型。两组实验均训练 10 轮，其中预训练模型采用 1e-4 的学习率，未使用预训练权重的模型采用 1e-3 的学习率。

从实验输出结果来看，未使用预训练权重的模型在第一轮测试时准确率为 49.80%，损失为 2.2871。随着训练进行，模型逐渐学习到有效的图像特征，到第十轮时准确率提高至 87.40%，损失下降至 0.4032。

使用预训练权重的模型在第一轮测试时准确率就达到了 89.50%，损失仅为 0.2860。在后续训练过程中，准确率整体保持在较高水平，第八轮达到 92.40%，第十轮准确率为 89.80%，损失为 0.4453。

对比两组实验可以发现，使用预训练权重的模型在训练初期具有明显优势，能够利用原有网络已经学习到的特征表示，减少从零开始学习所需要的时间。虽然两组模型在训练过程中都存在一定波动，但预训练模型整体上表现出更快的收敛速度和较好的分类能力。

两组实验使用了不同的学习率，而且迁移学习对比实验使用了十分之一的数据，因此实验结果主要用于观察预训练权重带来的效果差异，不能将所有性能差异完全归因于预训练权重本身。


## 四、实验心得与总结

通过本次 ResNet 残差网络实验，我对深度学习中的卷积神经网络、残差连接以及迁移学习有了更加深入的理解，同时也熟悉了使用 PyTorch 搭建、训练和评估图像分类模型的基本流程。

首先，通过本次实验，我进一步理解了 ResNet 残差网络的结构特点。传统卷积神经网络随着层数不断增加，可能出现梯度消失和网络退化等问题，而 ResNet 通过引入残差连接，使输入特征能够通过快捷路径直接传递到后续网络层，从而改善深层网络的训练效果。通过查看 ResNet-18 的网络结构摘要，我对卷积层、批归一化层、激活函数、残差模块以及全连接层之间的关系有了更加直观的认识。

其次，本次实验让我掌握了迁移学习的基本实现方法。通过调用 torchvision 提供的 ResNet-18 预训练模型，并修改最后的全连接层，使其输出维度与 Fashion-MNIST 的十个类别相匹配，就能够将原本用于其他图像分类任务的模型应用到新的数据集上。通过预训练权重和随机初始化权重的对照实验，我发现预训练模型能够在训练初期取得更好的分类效果，也让我认识到合理利用已有模型资源可以有效提高深度学习任务的训练效率。

另外，在数据预处理方面，我也学到了不同模型对输入数据具有不同要求。Fashion-MNIST 原始图像是 28×28 的单通道灰度图，而 ResNet-18 预训练模型需要输入三通道的 224×224 图像。因此，需要通过 Resize 和 Grayscale 等数据变换操作调整图像尺寸和通道数量。经过这次实验，我更加熟悉了 torchvision.transforms 的使用方法，也认识到数据预处理是保证模型正常运行的重要环节。

在模型训练和评估过程中，我还进一步掌握了训练模式与评估模式的区别，理解了损失函数
