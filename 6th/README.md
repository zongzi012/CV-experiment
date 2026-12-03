# 实验六：Inception网络
### 202410315012-张连艺

## 一、实验目的
1. 了解 Inception-v3 的主要网络结构，认识卷积层、批量归一化层和 Inception 多分支模块在图像特征提取中的作用。
2. 使用 Fashion-MNIST 数据集完成图像分类，熟悉数据预处理、数据加载、模型训练、测试和结果可视化流程。
3. 将 ImageNet 预训练权重迁移到新的十分类任务中，并与随机初始化模型的训练结果进行对比，理解迁移学习在小规模数据和有限训练轮次下的作用。

## 二、实验内容
### 1.实验环境导入必要库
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
