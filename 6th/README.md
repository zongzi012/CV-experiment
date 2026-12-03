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

```
运行结果：
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 32, 149, 149]             864
       BatchNorm2d-2         [-1, 32, 149, 149]              64
       BasicConv2d-3         [-1, 32, 149, 149]               0
            Conv2d-4         [-1, 32, 147, 147]           9,216
       BatchNorm2d-5         [-1, 32, 147, 147]              64
       BasicConv2d-6         [-1, 32, 147, 147]               0
            Conv2d-7         [-1, 64, 147, 147]          18,432
       BatchNorm2d-8         [-1, 64, 147, 147]             128
       BasicConv2d-9         [-1, 64, 147, 147]               0
        MaxPool2d-10           [-1, 64, 73, 73]               0
           Conv2d-11           [-1, 80, 73, 73]           5,120
      BatchNorm2d-12           [-1, 80, 73, 73]             160
      BasicConv2d-13           [-1, 80, 73, 73]               0
           Conv2d-14          [-1, 192, 71, 71]         138,240
      BatchNorm2d-15          [-1, 192, 71, 71]             384
      BasicConv2d-16          [-1, 192, 71, 71]               0
        MaxPool2d-17          [-1, 192, 35, 35]               0
           Conv2d-18           [-1, 64, 35, 35]          12,288
      BatchNorm2d-19           [-1, 64, 35, 35]             128
      BasicConv2d-20           [-1, 64, 35, 35]               0
           Conv2d-21           [-1, 48, 35, 35]           9,216
      BatchNorm2d-22           [-1, 48, 35, 35]              96
      BasicConv2d-23           [-1, 48, 35, 35]               0
           Conv2d-24           [-1, 64, 35, 35]          76,800
      BatchNorm2d-25           [-1, 64, 35, 35]             128
      BasicConv2d-26           [-1, 64, 35, 35]               0
           Conv2d-27           [-1, 64, 35, 35]          12,288
      BatchNorm2d-28           [-1, 64, 35, 35]             128
      BasicConv2d-29           [-1, 64, 35, 35]               0
           Conv2d-30           [-1, 96, 35, 35]          55,296
      BatchNorm2d-31           [-1, 96, 35, 35]             192
      BasicConv2d-32           [-1, 96, 35, 35]               0
           Conv2d-33           [-1, 96, 35, 35]          82,944
      BatchNorm2d-34           [-1, 96, 35, 35]             192
      BasicConv2d-35           [-1, 96, 35, 35]               0
           Conv2d-36           [-1, 32, 35, 35]           6,144
      BatchNorm2d-37           [-1, 32, 35, 35]              64
      BasicConv2d-38           [-1, 32, 35, 35]               0
       InceptionA-39          [-1, 256, 35, 35]               0
           Conv2d-40           [-1, 64, 35, 35]          16,384
      BatchNorm2d-41           [-1, 64, 35, 35]             128
      BasicConv2d-42           [-1, 64, 35, 35]               0
           Conv2d-43           [-1, 48, 35, 35]          12,288
      BatchNorm2d-44           [-1, 48, 35, 35]              96
      BasicConv2d-45           [-1, 48, 35, 35]               0
           Conv2d-46           [-1, 64, 35, 35]          76,800
      BatchNorm2d-47           [-1, 64, 35, 35]             128
      BasicConv2d-48           [-1, 64, 35, 35]               0
           Conv2d-49           [-1, 64, 35, 35]          16,384
      BatchNorm2d-50           [-1, 64, 35, 35]             128
      BasicConv2d-51           [-1, 64, 35, 35]               0
           Conv2d-52           [-1, 96, 35, 35]          55,296
      BatchNorm2d-53           [-1, 96, 35, 35]             192
      BasicConv2d-54           [-1, 96, 35, 35]               0
           Conv2d-55           [-1, 96, 35, 35]          82,944
      BatchNorm2d-56           [-1, 96, 35, 35]             192
      BasicConv2d-57           [-1, 96, 35, 35]               0
           Conv2d-58           [-1, 64, 35, 35]          16,384
      BatchNorm2d-59           [-1, 64, 35, 35]             128
      BasicConv2d-60           [-1, 64, 35, 35]               0
       InceptionA-61          [-1, 288, 35, 35]               0
           Conv2d-62           [-1, 64, 35, 35]          18,432
      BatchNorm2d-63           [-1, 64, 35, 35]             128
      BasicConv2d-64           [-1, 64, 35, 35]               0
           Conv2d-65           [-1, 48, 35, 35]          13,824
      BatchNorm2d-66           [-1, 48, 35, 35]              96
      BasicConv2d-67           [-1, 48, 35, 35]               0
           Conv2d-68           [-1, 64, 35, 35]          76,800
      BatchNorm2d-69           [-1, 64, 35, 35]             128
      BasicConv2d-70           [-1, 64, 35, 35]               0
           Conv2d-71           [-1, 64, 35, 35]          18,432
      BatchNorm2d-72           [-1, 64, 35, 35]             128
      BasicConv2d-73           [-1, 64, 35, 35]               0
           Conv2d-74           [-1, 96, 35, 35]          55,296
      BatchNorm2d-75           [-1, 96, 35, 35]             192
      BasicConv2d-76           [-1, 96, 35, 35]               0
           Conv2d-77           [-1, 96, 35, 35]          82,944
      BatchNorm2d-78           [-1, 96, 35, 35]             192
      BasicConv2d-79           [-1, 96, 35, 35]               0
           Conv2d-80           [-1, 64, 35, 35]          18,432
      BatchNorm2d-81           [-1, 64, 35, 35]             128
      BasicConv2d-82           [-1, 64, 35, 35]               0
       InceptionA-83          [-1, 288, 35, 35]               0
           Conv2d-84          [-1, 384, 17, 17]         995,328
      BatchNorm2d-85          [-1, 384, 17, 17]             768
      BasicConv2d-86          [-1, 384, 17, 17]               0
           Conv2d-87           [-1, 64, 35, 35]          18,432
      BatchNorm2d-88           [-1, 64, 35, 35]             128
      BasicConv2d-89           [-1, 64, 35, 35]               0
           Conv2d-90           [-1, 96, 35, 35]          55,296
      BatchNorm2d-91           [-1, 96, 35, 35]             192
      BasicConv2d-92           [-1, 96, 35, 35]               0
           Conv2d-93           [-1, 96, 17, 17]          82,944
      BatchNorm2d-94           [-1, 96, 17, 17]             192
      BasicConv2d-95           [-1, 96, 17, 17]               0
       InceptionB-96          [-1, 768, 17, 17]               0
           Conv2d-97          [-1, 192, 17, 17]         147,456
      BatchNorm2d-98          [-1, 192, 17, 17]             384
      BasicConv2d-99          [-1, 192, 17, 17]               0
          Conv2d-100          [-1, 128, 17, 17]          98,304
     BatchNorm2d-101          [-1, 128, 17, 17]             256
     BasicConv2d-102          [-1, 128, 17, 17]               0
          Conv2d-103          [-1, 128, 17, 17]         114,688
     BatchNorm2d-104          [-1, 128, 17, 17]             256
     BasicConv2d-105          [-1, 128, 17, 17]               0
          Conv2d-106          [-1, 192, 17, 17]         172,032
     BatchNorm2d-107          [-1, 192, 17, 17]             384
     BasicConv2d-108          [-1, 192, 17, 17]               0
          Conv2d-109          [-1, 128, 17, 17]          98,304
     BatchNorm2d-110          [-1, 128, 17, 17]             256
     BasicConv2d-111          [-1, 128, 17, 17]               0
          Conv2d-112          [-1, 128, 17, 17]         114,688
     BatchNorm2d-113          [-1, 128, 17, 17]             256
     BasicConv2d-114          [-1, 128, 17, 17]               0
          Conv2d-115          [-1, 128, 17, 17]         114,688
     BatchNorm2d-116          [-1, 128, 17, 17]             256
     BasicConv2d-117          [-1, 128, 17, 17]               0
          Conv2d-118          [-1, 128, 17, 17]         114,688
     BatchNorm2d-119          [-1, 128, 17, 17]             256
     BasicConv2d-120          [-1, 128, 17, 17]               0
          Conv2d-121          [-1, 192, 17, 17]         172,032
     BatchNorm2d-122          [-1, 192, 17, 17]             384
     BasicConv2d-123          [-1, 192, 17, 17]               0
          Conv2d-124          [-1, 192, 17, 17]         147,456
     BatchNorm2d-125          [-1, 192, 17, 17]             384
     BasicConv2d-126          [-1, 192, 17, 17]               0
      InceptionC-127          [-1, 768, 17, 17]               0
          Conv2d-128          [-1, 192, 17, 17]         147,456
     BatchNorm2d-129          [-1, 192, 17, 17]             384
     BasicConv2d-130          [-1, 192, 17, 17]               0
          Conv2d-131          [-1, 160, 17, 17]         122,880
     BatchNorm2d-132          [-1, 160, 17, 17]             320
     BasicConv2d-133          [-1, 160, 17, 17]               0
          Conv2d-134          [-1, 160, 17, 17]         179,200
     BatchNorm2d-135          [-1, 160, 17, 17]             320
     BasicConv2d-136          [-1, 160, 17, 17]               0
          Conv2d-137          [-1, 192, 17, 17]         215,040
     BatchNorm2d-138          [-1, 192, 17, 17]             384
     BasicConv2d-139          [-1, 192, 17, 17]               0
          Conv2d-140          [-1, 160, 17, 17]         122,880
     BatchNorm2d-141          [-1, 160, 17, 17]             320
     BasicConv2d-142          [-1, 160, 17, 17]               0
          Conv2d-143          [-1, 160, 17, 17]         179,200
     BatchNorm2d-144          [-1, 160, 17, 17]             320
     BasicConv2d-145          [-1, 160, 17, 17]               0
          Conv2d-146          [-1, 160, 17, 17]         179,200
     BatchNorm2d-147          [-1, 160, 17, 17]             320
     BasicConv2d-148          [-1, 160, 17, 17]               0
          Conv2d-149          [-1, 160, 17, 17]         179,200
     BatchNorm2d-150          [-1, 160, 17, 17]             320
     BasicConv2d-151          [-1, 160, 17, 17]               0
          Conv2d-152          [-1, 192, 17, 17]         215,040
     BatchNorm2d-153          [-1, 192, 17, 17]             384
     BasicConv2d-154          [-1, 192, 17, 17]               0
          Conv2d-155          [-1, 192, 17, 17]         147,456
     BatchNorm2d-156          [-1, 192, 17, 17]             384
     BasicConv2d-157          [-1, 192, 17, 17]               0
      InceptionC-158          [-1, 768, 17, 17]               0
          Conv2d-159          [-1, 192, 17, 17]         147,456
     BatchNorm2d-160          [-1, 192, 17, 17]             384
     BasicConv2d-161          [-1, 192, 17, 17]               0
          Conv2d-162          [-1, 160, 17, 17]         122,880
     BatchNorm2d-163          [-1, 160, 17, 17]             320
     BasicConv2d-164          [-1, 160, 17, 17]               0
          Conv2d-165          [-1, 160, 17, 17]         179,200
     BatchNorm2d-166          [-1, 160, 17, 17]             320
     BasicConv2d-167          [-1, 160, 17, 17]               0
          Conv2d-168          [-1, 192, 17, 17]         215,040
     BatchNorm2d-169          [-1, 192, 17, 17]             384
     BasicConv2d-170          [-1, 192, 17, 17]               0
          Conv2d-171          [-1, 160, 17, 17]         122,880
     BatchNorm2d-172          [-1, 160, 17, 17]             320
     BasicConv2d-173          [-1, 160, 17, 17]               0
          Conv2d-174          [-1, 160, 17, 17]         179,200
     BatchNorm2d-175          [-1, 160, 17, 17]             320
     BasicConv2d-176          [-1, 160, 17, 17]               0
          Conv2d-177          [-1, 160, 17, 17]         179,200
     BatchNorm2d-178          [-1, 160, 17, 17]             320
     BasicConv2d-179          [-1, 160, 17, 17]               0
          Conv2d-180          [-1, 160, 17, 17]         179,200
     BatchNorm2d-181          [-1, 160, 17, 17]             320
     BasicConv2d-182          [-1, 160, 17, 17]               0
          Conv2d-183          [-1, 192, 17, 17]         215,040
     BatchNorm2d-184          [-1, 192, 17, 17]             384
     BasicConv2d-185          [-1, 192, 17, 17]               0
          Conv2d-186          [-1, 192, 17, 17]         147,456
     BatchNorm2d-187          [-1, 192, 17, 17]             384
     BasicConv2d-188          [-1, 192, 17, 17]               0
      InceptionC-189          [-1, 768, 17, 17]               0
          Conv2d-190          [-1, 192, 17, 17]         147,456
     BatchNorm2d-191          [-1, 192, 17, 17]             384
     BasicConv2d-192          [-1, 192, 17, 17]               0
          Conv2d-193          [-1, 192, 17, 17]         147,456
     BatchNorm2d-194          [-1, 192, 17, 17]             384
     BasicConv2d-195          [-1, 192, 17, 17]               0
          Conv2d-196          [-1, 192, 17, 17]         258,048
     BatchNorm2d-197          [-1, 192, 17, 17]             384
     BasicConv2d-198          [-1, 192, 17, 17]               0
          Conv2d-199          [-1, 192, 17, 17]         258,048
     BatchNorm2d-200          [-1, 192, 17, 17]             384
     BasicConv2d-201          [-1, 192, 17, 17]               0
          Conv2d-202          [-1, 192, 17, 17]         147,456
     BatchNorm2d-203          [-1, 192, 17, 17]             384
     BasicConv2d-204          [-1, 192, 17, 17]               0
          Conv2d-205          [-1, 192, 17, 17]         258,048
     BatchNorm2d-206          [-1, 192, 17, 17]             384
     BasicConv2d-207          [-1, 192, 17, 17]               0
          Conv2d-208          [-1, 192, 17, 17]         258,048
     BatchNorm2d-209          [-1, 192, 17, 17]             384
     BasicConv2d-210          [-1, 192, 17, 17]               0
          Conv2d-211          [-1, 192, 17, 17]         258,048
     BatchNorm2d-212          [-1, 192, 17, 17]             384
     BasicConv2d-213          [-1, 192, 17, 17]               0
          Conv2d-214          [-1, 192, 17, 17]         258,048
     BatchNorm2d-215          [-1, 192, 17, 17]             384
     BasicConv2d-216          [-1, 192, 17, 17]               0
          Conv2d-217          [-1, 192, 17, 17]         147,456
     BatchNorm2d-218          [-1, 192, 17, 17]             384
     BasicConv2d-219          [-1, 192, 17, 17]               0
      InceptionC-220          [-1, 768, 17, 17]               0
          Conv2d-221            [-1, 128, 5, 5]          98,304
     BatchNorm2d-222            [-1, 128, 5, 5]             256
     BasicConv2d-223            [-1, 128, 5, 5]               0
          Conv2d-224            [-1, 768, 1, 1]       2,457,600
     BatchNorm2d-225            [-1, 768, 1, 1]           1,536
     BasicConv2d-226            [-1, 768, 1, 1]               0
          Linear-227                 [-1, 1000]         769,000
    InceptionAux-228                 [-1, 1000]               0
          Conv2d-229          [-1, 192, 17, 17]         147,456
     BatchNorm2d-230          [-1, 192, 17, 17]             384
     BasicConv2d-231          [-1, 192, 17, 17]               0
          Conv2d-232            [-1, 320, 8, 8]         552,960
     BatchNorm2d-233            [-1, 320, 8, 8]             640
     BasicConv2d-234            [-1, 320, 8, 8]               0
          Conv2d-235          [-1, 192, 17, 17]         147,456
     BatchNorm2d-236          [-1, 192, 17, 17]             384
     BasicConv2d-237          [-1, 192, 17, 17]               0
          Conv2d-238          [-1, 192, 17, 17]         258,048
     BatchNorm2d-239          [-1, 192, 17, 17]             384
     BasicConv2d-240          [-1, 192, 17, 17]               0
          Conv2d-241          [-1, 192, 17, 17]         258,048
     BatchNorm2d-242          [-1, 192, 17, 17]             384
     BasicConv2d-243          [-1, 192, 17, 17]               0
          Conv2d-244            [-1, 192, 8, 8]         331,776
     BatchNorm2d-245            [-1, 192, 8, 8]             384
     BasicConv2d-246            [-1, 192, 8, 8]               0
      InceptionD-247           [-1, 1280, 8, 8]               0
          Conv2d-248            [-1, 320, 8, 8]         409,600
     BatchNorm2d-249            [-1, 320, 8, 8]             640
     BasicConv2d-250            [-1, 320, 8, 8]               0
          Conv2d-251            [-1, 384, 8, 8]         491,520
     BatchNorm2d-252            [-1, 384, 8, 8]             768
     BasicConv2d-253            [-1, 384, 8, 8]               0
          Conv2d-254            [-1, 384, 8, 8]         442,368
     BatchNorm2d-255            [-1, 384, 8, 8]             768
     BasicConv2d-256            [-1, 384, 8, 8]               0
          Conv2d-257            [-1, 384, 8, 8]         442,368
     BatchNorm2d-258            [-1, 384, 8, 8]             768
     BasicConv2d-259            [-1, 384, 8, 8]               0
          Conv2d-260            [-1, 448, 8, 8]         573,440
     BatchNorm2d-261            [-1, 448, 8, 8]             896
     BasicConv2d-262            [-1, 448, 8, 8]               0
          Conv2d-263            [-1, 384, 8, 8]       1,548,288
     BatchNorm2d-264            [-1, 384, 8, 8]             768
     BasicConv2d-265            [-1, 384, 8, 8]               0
          Conv2d-266            [-1, 384, 8, 8]         442,368
     BatchNorm2d-267            [-1, 384, 8, 8]             768
     BasicConv2d-268            [-1, 384, 8, 8]               0
          Conv2d-269            [-1, 384, 8, 8]         442,368
     BatchNorm2d-270            [-1, 384, 8, 8]             768
     BasicConv2d-271            [-1, 384, 8, 8]               0
          Conv2d-272            [-1, 192, 8, 8]         245,760
     BatchNorm2d-273            [-1, 192, 8, 8]             384
     BasicConv2d-274            [-1, 192, 8, 8]               0
      InceptionE-275           [-1, 2048, 8, 8]               0
          Conv2d-276            [-1, 320, 8, 8]         655,360
     BatchNorm2d-277            [-1, 320, 8, 8]             640
     BasicConv2d-278            [-1, 320, 8, 8]               0
          Conv2d-279            [-1, 384, 8, 8]         786,432
     BatchNorm2d-280            [-1, 384, 8, 8]             768
     BasicConv2d-281            [-1, 384, 8, 8]               0
          Conv2d-282            [-1, 384, 8, 8]         442,368
     BatchNorm2d-283            [-1, 384, 8, 8]             768
     BasicConv2d-284            [-1, 384, 8, 8]               0
          Conv2d-285            [-1, 384, 8, 8]         442,368
     BatchNorm2d-286            [-1, 384, 8, 8]             768
     BasicConv2d-287            [-1, 384, 8, 8]               0
          Conv2d-288            [-1, 448, 8, 8]         917,504
     BatchNorm2d-289            [-1, 448, 8, 8]             896
     BasicConv2d-290            [-1, 448, 8, 8]               0
          Conv2d-291            [-1, 384, 8, 8]       1,548,288
     BatchNorm2d-292            [-1, 384, 8, 8]             768
     BasicConv2d-293            [-1, 384, 8, 8]               0
          Conv2d-294            [-1, 384, 8, 8]         442,368
     BatchNorm2d-295            [-1, 384, 8, 8]             768
     BasicConv2d-296            [-1, 384, 8, 8]               0
          Conv2d-297            [-1, 384, 8, 8]         442,368
     BatchNorm2d-298            [-1, 384, 8, 8]             768
     BasicConv2d-299            [-1, 384, 8, 8]               0
          Conv2d-300            [-1, 192, 8, 8]         393,216
     BatchNorm2d-301            [-1, 192, 8, 8]             384
     BasicConv2d-302            [-1, 192, 8, 8]               0
      InceptionE-303           [-1, 2048, 8, 8]               0
AdaptiveAvgPool2d-304           [-1, 2048, 1, 1]               0
         Dropout-305           [-1, 2048, 1, 1]               0
          Linear-306                   [-1, 10]          20,490
================================================================
Total params: 25,132,754
Trainable params: 25,132,754
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 1.02
Forward/backward pass size (MB): 228.65
Params size (MB): 95.87
Estimated Total Size (MB): 325.55
----------------------------------------------------------------
```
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

预训练模型结果如下：
```
输出结果：
epoch 0: loss=0.3854, acc=0.8520
epoch 1: loss=0.3797, acc=0.8780
epoch 2: loss=0.3061, acc=0.8900
epoch 3: loss=0.3518, acc=0.8840
epoch 4: loss=0.3192, acc=0.8880
epoch 5: loss=0.3824, acc=0.8960
epoch 6: loss=0.4322, acc=0.8820
epoch 7: loss=0.3676, acc=0.8940
epoch 8: loss=0.4132, acc=0.9020
epoch 9: loss=0.3829, acc=0.9040
```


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

<img width="737" height="293" alt="image" src="https://github.com/user-attachments/assets/f0c606ed-16e6-47aa-a992-e62bd6066667" />

## 三、实验结果与分析

1. **模型结构**

从模型结构摘要可以看出，Inception-v3 由基础卷积层、批量归一化层以及多种 Inception 多分支模块（InceptionA/B/C/D/E）堆叠构成。卷积层负责提取图像底层到高层的空间特征；批量归一化层对特征图做归一化，缓解梯度消失、加快收敛；Inception 模块采用多分支并行结构，使用不同尺寸卷积核同时捕获多尺度特征，再将特征拼接融合，提升特征表达能力。实验中将原面向 ImageNet 1000 分类的全连接层替换为输出维度为 10 的线性层，适配 Fashion-MNIST 的 10 个服饰类别，完成迁移学习的适配改造。模型总参数量约 2513 万，全部参数参与训练，参数量规模较大，具备较强的特征拟合能力。

2. **模型训练效果分析**

本次实验在抽样子集上进行训练，共设置 10 个训练轮次。模型初始测试准确率约 85.20%，随着迭代推进，准确率整体呈上升趋势，在第 9 轮达到 90.40%；测试损失在波动中逐步下降。曲线出现震荡，主要有几方面原因：一是本次实验仅抽取原数据集的 1/20，测试样本总量较少，样本分布容易带来评估指标波动；二是 Inception-v3 参数量大，在小数据集训练时稳定性相对有限；三是学习率、批次大小等超参数未做精细调优。
整体来看，基于 ImageNet 预训练权重的迁移学习效果明显，模型不需要从零学习基础视觉特征，训练初期就拥有不错的分类能力，收敛速度更快，能够较好区分不同服饰类别。

3. **方案存在的不足**

数据预处理阶段没有使用和 Inception-v3 预训练权重配套的均值、方差归一化；同时没有单独划分验证集，直接使用测试集监控训练过程，无法客观判断模型是否过拟合。另外仅单次实验，结果存在偶然性，不能充分证明模型的稳定性能。

## 四、实验总结
本次实验完整实现了基于 Inception-v3 的 Fashion-MNIST 图像分类任务，流程包含数据集加载与预处理、预训练模型加载、分类头修改、模型训练、测试评估与结果可视化。实验过程直观理解了 Inception 多分支结构、批量归一化、卷积特征提取的作用，同时掌握了迁移学习的基本思路：利用大型数据集上预训练得到的通用视觉特征，只适配下游任务的分类头，在小数据集上快速完成分类任务。

对比从零训练的模型思路，预训练迁移学习在本实验中优势突出，模型初始准确率更高，收敛更快，在有限轮次内取得了较高的分类精度。但实验仍存在缺陷：子集抽样带来评估不稳定、缺少独立验证集、预处理没有匹配预训练标准、未进行多次重复实验。后续改进方向：使用与预训练模型匹配的图像归一化策略，划分训练集、验证集、测试集，利用验证集选择最优模型，多次重复实验取平均指标，同时尝试冻结部分主干网络参数，减少训练开销，进一步提升模型的稳定性与泛化能力。
