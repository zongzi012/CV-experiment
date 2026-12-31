# 实验八：自编码器与异常检测
### 202410315012-张连艺

## 一、实验目的

本次实验基于PyTorch框架搭建自编码器（Autoencoder）神经网络，并使用MNIST手写数字数据集完成图像重建任务。在原有自编码器实验的基础上，进一步增加基于重建误差的异常检测功能，实现对正常输入图像和模拟异常图像的识别。

实验首先通过构建编码器和解码器两个部分，实现对输入图像的特征提取、压缩表示以及重建输出。在此基础上，通过比较原始图像与重建图像之间的差异，计算图像的重建误差，并根据正常训练数据的重建误差分布确定异常检测阈值。

本次实验通过向原始图像添加高斯噪声的方式构造模拟异常样本，利用重建误差判断图像是否存在异常，并通过准确率、精确率、召回率和F1值评价异常检测效果。

通过本次实验，深入理解自编码器的基本原理，掌握基于重建误差的异常检测方法，熟悉使用PyTorch实现模型训练、图像重建、异常检测和结果可视化的完整流程。

## 二、实验内容

### 1. 导入必要库

- `torch`：PyTorch的核心库，负责张量运算以及GPU加速计算。
- `torch.nn`：神经网络模块，提供各类网络层、激活函数和损失函数。
- `torch.optim`：优化器模块，包含Adam等参数更新算法。
- `torchvision.datasets`：用于加载MNIST手写数字数据集。
- `torchvision.transforms`：用于图像预处理，本实验使用ToTensor将图像转换为张量。
- `torch.utils.data.DataLoader`：用于批量加载数据，并支持数据随机打乱。
- `torch.utils.data.Subset`：用于从完整数据集中选取部分样本构造子集。
- `matplotlib.pyplot`：绘图工具，用于展示原始图像、重建图像和异常检测结果。

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
```

### 2. 定义自编码器模型

自编码器主要由编码器（Encoder）和解码器（Decoder）两部分组成。

编码器负责将输入图像转换为低维特征表示。本实验输入的MNIST图像大小为28×28，因此首先将图像展平为784维向量，然后通过两个全连接层，依次将维度压缩至128和64，最终得到64维的特征表示。

解码器负责根据编码器提取的低维特征恢复原始图像。通过两个全连接层，将特征维度依次恢复为128和784，最后使用Sigmoid激活函数，使输出值保持在0到1之间，适合表示图像像素值。

```python
# 定义自编码器模型
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()

        # 编码层
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # 解码层
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```

从网络结构可以看出，自编码器采用对称的编码与解码结构，先将原始784维图像压缩为64维特征，再通过解码器恢复为原始图像大小。

通过这种方式，模型能够学习输入图像中的主要特征信息，并利用提取到的特征完成图像重建。

### 3. 实例化模型，定义损失函数和优化器

完成网络结构定义后，实例化自编码器模型，并设置损失函数和优化器。

本实验使用均方误差损失函数（MSELoss）计算原始图像与重建图像之间的差异。损失值越小，说明重建图像与原始图像越接近。

优化器使用Adam，学习率设置为0.001，通过不断调整模型参数，使重建误差逐渐降低。

```python
# 实例化模型，定义损失函数和优化器
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```

### 4. 加载 MNIST 数据集

本实验使用 MNIST 手写数字数据集进行自编码器训练。

首先使用 `transforms.Compose()` 定义图像预处理操作，通过 `transforms.ToTensor()` 将原始图像转换PyTorch张量，并将像素值转换到0到1的范围。

随后使用 `datasets.MNIST()` 加载训练数据集，设置 `download=True`，当本地不存在数据集时自动下载。

最后通过DataLoader按照批次加载数据，将批次大小设置为64，并开启随机打乱功能。

```python
# 载入MNIST数据集
transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
```

### 5. 训练模型

本实验设置训练轮数为20轮。

在训练过程中，首先从DataLoader中读取一个批次的数据。由于原始MNIST图像的形状为1×28×28，因此需要使用 `view()` 将图像展平为784维向量，以匹配全连接层的输入要求。

随后将输入图像送入自编码器，经过编码器和解码器得到重建结果。由于自编码器的目标是尽可能恢复原始图像，因此将模型输出与原始输入进行比较，使用MSELoss计算重建误差。

接着通过 `optimizer.zero_grad()` 清空梯度，使用 `loss.backward()` 进行反向传播，最后通过 `optimizer.step()` 更新网络参数。

每轮训练结束后打印当前批次的损失值。

```python
# 训练模型
num_epochs = 20

for epoch in range(num_epochs):
    for data in train_loader:
        inputs, _ = data
        inputs = inputs.view(inputs.size(0), -1)

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(
        f'Epoch [{epoch+1}/{num_epochs}], '
        f'Loss: {loss.item():.4f}'
    )
```

运行结果：
```
Epoch [1/20], Loss: 0.0191
Epoch [2/20], Loss: 0.0174
Epoch [3/20], Loss: 0.0100
Epoch [4/20], Loss: 0.0103
Epoch [5/20], Loss: 0.0079
Epoch [6/20], Loss: 0.0079
Epoch [7/20], Loss: 0.0072
Epoch [8/20], Loss: 0.0066
Epoch [9/20], Loss: 0.0068
Epoch [10/20], Loss: 0.0070
Epoch [11/20], Loss: 0.0067
Epoch [12/20], Loss: 0.0055
Epoch [13/20], Loss: 0.0053
Epoch [14/20], Loss: 0.0048
Epoch [15/20], Loss: 0.0057
Epoch [16/20], Loss: 0.0060
Epoch [17/20], Loss: 0.0050
Epoch [18/20], Loss: 0.0055
Epoch [19/20], Loss: 0.0051
Epoch [20/20], Loss: 0.0045
```

### 6. 可视化重建的图像

为了直观观察自编码器的图像重建效果，本实验编写了 `visualize_reconstruction()` 函数，将原始图像与模型重建后的图像进行对比。

首先调用 `model.eval()` 将模型切换到评估模式，并将输入图像展平。随后使用 `torch.no_grad()` 关闭梯度计算，减少不必要的计算开销。

模型完成重建后，将输出重新调整为1×28×28的图像格式。

最后使用Matplotlib创建两行子图：第一行显示原始MNIST图像，第二行显示对应的重建图像。通过对比两行图像，可以观察模型对手写数字特征的学习和恢复效果。

```python
# 可视化重建的图像
def visualize_reconstruction(model, images, rows=10):
    model.eval()

    images = images.view(
        images.size(0), -1
    )

    with torch.no_grad():
        reconstructions = model(images)

    # 将重建的图像转换回图片格式
    reconstructions = reconstructions.view(
        reconstructions.size(0), 1, 28, 28
    )

    plt.figure(figsize=(15, 5))

    for i in range(rows):
        plt.subplot(2, rows, i+1)
        plt.imshow(
            images[i].reshape(28, 28),
            cmap='gray'
        )
        plt.axis('off')

        plt.subplot(2, rows, rows+i+1)
        plt.imshow(
            reconstructions[i].reshape(28, 28),
            cmap='gray'
        )
        plt.axis('off')

    plt.show()
```

```python
# 从数据集中获取一些图像并可视化重建结果
images, _ = next(iter(train_loader))
visualize_reconstruction(model, images, rows=5)
```
运行结果：

<img width="152" height="62" alt="autoencoder_reconstruction" src="https://github.com/user-attachments/assets/62721296-dfb3-4875-804c-80f23cfc53de" />

从对比结果来看，模型能够较好地保留原始手写数字的主要轮廓和形状特征，说明自编码器已经学习到一定的图像特征表示能力，能够完成基本的图像重建任务。

### 7. 基于重建误差的异常检测

在原有自编码器模型训练和图像重建的基础上，本次实验进一步增加了基于重建误差的异常检测功能。

该功能不改变原有模型结构、数据集加载方式和训练流程，而是在模型训练完成后，利用训练好的自编码器进行异常检测。

首先将模型切换到评估模式，使用原有训练集计算每张图像的重建误差。重建误差采用均方误差计算：

\[
E(x)=\frac{1}{784}\sum_{i=1}^{784}(x_i-\hat{x}_i)^2
\]

其中，\(x_i\) 表示原始图像的像素值，\(\hat{x}_i\) 表示重建图像对应位置的像素值。

随后使用所有训练样本重建误差的第95百分位数作为异常检测阈值。

```python
# 设置评估模式
model.eval()

device = next(model.parameters()).device

train_errors = []

with torch.no_grad():
    for data in train_loader:
        inputs, _ = data

        inputs = inputs.view(
            inputs.size(0), -1
        ).to(device)

        outputs = model(inputs)

        # 计算每张图像的平均重建误差
        errors = torch.mean(
            (outputs - inputs) ** 2,
            dim=1
        )

        train_errors.append(errors.cpu())

# 合并重建误差
train_errors = torch.cat(train_errors)

# 使用95%分位数作为异常检测阈值
threshold = torch.quantile(
    train_errors, 0.95
).item()

print("异常检测阈值：", threshold)
```

```
========== 异常检测阈值 ==========
异常检测阈值：0.010737
```

通过上述方法，可以根据训练数据的重建误差分布自动确定异常判断标准，不需要人为指定固定的误差数值。

当输入图像的重建误差大于该阈值时，将其判断为异常；当重建误差小于或等于该阈值时，则判断为正常。

### 8. 构造模拟异常样本并进行检测

为了验证异常检测功能，本实验通过向原始MNIST图像添加高斯噪声的方式构造模拟异常样本。

首先从原有训练数据加载器中获取一个批次的原始图像，然后使用 `torch.randn_like()` 生成与原图形状相同的高斯随机噪声，并将噪声乘以0.5后添加到原始图像中。

使用 `torch.clamp()` 将添加噪声后的像素值限制在0到1之间，得到模拟异常图像。

随后将原始图像和模拟异常图像分别输入训练好的自编码器，计算两组图像的重建误差。

```python
# 获取一个批次的原始图像
normal_images, _ = next(iter(train_loader))
normal_images = normal_images.to(device)

# 添加高斯噪声，构造模拟异常图像
noisy_images = torch.clamp(
    normal_images + 0.5 * torch.randn_like(normal_images),
    0, 1
)

# 展平图像
normal_inputs = normal_images.view(
    normal_images.size(0), -1
)

noisy_inputs = noisy_images.view(
    noisy_images.size(0), -1
)

with torch.no_grad():

    # 原始图像重建
    normal_outputs = model(normal_inputs)

    # 异常图像重建
    noisy_outputs = model(noisy_inputs)

    # 计算原始图像重建误差
    normal_scores = torch.mean(
        (normal_outputs - normal_inputs) ** 2,
        dim=1
    ).cpu()

    # 计算异常图像重建误差
    noisy_scores = torch.mean(
        (noisy_outputs - noisy_inputs) ** 2,
        dim=1
    ).cpu()

# 合并检测分数
scores = torch.cat([
    normal_scores,
    noisy_scores
])

# 真实标签：0表示原始图像，1表示模拟异常图像
true_labels = torch.cat([
    torch.zeros(len(normal_scores), dtype=torch.long),
    torch.ones(len(noisy_scores), dtype=torch.long)
])

# 根据阈值进行预测
predictions = (scores > threshold).long()
```

其中，原始图像作为对照样本，标签设置为0；添加高斯噪声后的图像作为模拟异常样本，标签设置为1。

通过比较两类图像的重建误差，可以观察添加噪声前后模型重建能力的变化。

### 9. 计算异常检测评价指标

为了更加全面地评价模型的异常检测效果，本实验计算准确率（Accuracy）、精确率（Precision）、召回率（Recall）以及F1值。

其中：

- TP：实际为异常，模型也正确检测为异常的样本数量。
- TN：实际为正常，模型也正确检测为正常的样本数量。
- FP：实际为正常，但模型错误判断为异常的样本数量。
- FN：实际为异常，但模型错误判断为正常的样本数量。

```python
TP = (
    (predictions == 1) & (true_labels == 1)
).sum().item()

TN = (
    (predictions == 0) & (true_labels == 0)
).sum().item()

FP = (
    (predictions == 1) & (true_labels == 0)
).sum().item()

FN = (
    (predictions == 0) & (true_labels == 1)
).sum().item()

accuracy = (TP + TN) / len(true_labels)

precision = (
    TP / (TP + FP)
    if TP + FP > 0 else 0
)

recall = (
    TP / (TP + FN)
    if TP + FN > 0 else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print("========== 异常检测结果 ==========")
print(f"TP：{TP}")
print(f"TN：{TN}")
print(f"FP：{FP}")
print(f"FN：{FN}")

print(f"Accuracy：{accuracy:.4f}")
print(f"Precision：{precision:.4f}")
print(f"Recall：{recall:.4f}")
print(f"F1 Score：{f1:.4f}")
```

```
========== 异常检测结果 ==========
TP（正确检测异常）：64
TN（正确检测正常）：59
FP（正常误报异常）：5
FN（异常漏检正常）：0
Accuracy：0.9609
Precision：0.9275
Recall：1.0000
F1 Score：0.9624
```

准确率用于衡量整体预测正确的比例；精确率用于衡量被模型判断为异常的样本中真正异常的比例；召回率用于衡量实际异常样本中被成功检测出来的比例；F1值则综合考虑精确率和召回率。

通过这些指标，可以从不同角度评价模型对模拟异常图像的检测能力。

### 10. 可视化异常检测结果

为了直观展示异常检测过程，本实验使用Matplotlib将原始图像、添加噪声后的图像、重建图像以及误差图进行对比。

其中：

1. 第一行：原始MNIST图像。
2. 第二行：添加高斯噪声后的模拟异常图像。
3. 第三行：自编码器对模拟异常图像的重建结果。
4. 第四行：模拟异常图像与重建图像之间的绝对误差图。

误差图使用热力图形式展示，颜色较明显的区域代表重建误差较大的位置。

同时，根据前面计算得到的异常检测阈值，在每张模拟异常图像下方显示模型的预测结果。

```python
num_show = min(5, normal_images.size(0))

# 恢复异常图像重建结果
noisy_reconstructions = noisy_outputs.view(
    noisy_outputs.size(0), 1, 28, 28
)

# 计算图像绝对误差
error_maps = torch.abs(
    noisy_images - noisy_reconstructions
)

# 转换到CPU
original = normal_images[:num_show].cpu()
noisy = noisy_images[:num_show].cpu()
reconstructed = noisy_reconstructions[:num_show].cpu()
errors = error_maps[:num_show].cpu()

# 将四组图像拼接
comparison = torch.cat([
    original,
    noisy,
    reconstructed,
    errors
], dim=0)

# 创建图片网格
grid = make_grid(
    comparison,
    nrow=num_show,
    padding=2
)

# 保存异常检测图片
save_image(
    grid,
    "autoencoder_anomaly_detection.png"
)

print("\n异常检测可视化结果已保存：")
print("autoencoder_anomaly_detection.png")

# 显示图片
display(
    IPyImage(
        filename="autoencoder_anomaly_detection.png"
    )
)

# 打印每张模拟异常图像的检测结果
print("\n========== 样本检测结果 ==========")

for i in range(num_show):

    result = (
        "Anomaly"
        if predictions[len(normal_scores) + i].item()
        else "Normal"
    )

    print(
        f"样本{i+1}："
        f"重建误差={noisy_scores[i].item():.6f}，"
        f"检测结果={result}"
    )
```
```
========== 样本检测结果 ==========
样本1：重建误差=0.139961，检测结果=Anomaly
样本2：重建误差=0.157709，检测结果=Anomaly
样本3：重建误差=0.139861，检测结果=Anomaly
样本4：重建误差=0.131651，检测结果=Anomaly
样本5：重建误差=0.137190，检测结果=Anomaly
```
<img width="152" height="122" alt="autoencoder_anomaly_detection" src="https://github.com/user-attachments/assets/9a49d159-09e9-47f1-bbcc-2d37fb789524" />


通过上述可视化方法，可以更加直观地观察原始图像与模拟异常图像之间的差异，理解自编码器如何利用重建误差完成异常检测。

## 三、实验结果与分析

### 1. 自编码器模型训练结果分析

本次实验采用MNIST手写数字数据集训练自编码器模型，设置批次大小为64，训练轮数为20，优化器采用Adam，学习率为0.001，损失函数采用均方误差损失函数。

在训练过程中，模型通过不断比较原始输入图像与重建输出图像之间的差异，调整编码器和解码器中的网络参数，使重建图像逐渐接近原始图像。

从网络结构可以看出，编码器将原始784维图像压缩为64维特征表示，解码器再根据这些特征恢复图像。通过这种方式，模型能够学习MNIST手写数字图像中的主要特征。

训练过程中，每轮结束后输出当前最后一个批次的损失值，可以通过观察不同轮次的损失变化，了解模型的训练情况。

### 2. 图像重建结果分析

本次实验通过 Matplotlib 将原始 MNIST 图像与自编码器重建后的图像进行对比展示。

第一行是输入的原始手写数字图像，第二行是模型经过编码和解码后生成的重建图像。

通过对比两行图像，可以观察模型是否能够保留手写数字的主要轮廓和形状特征。

由于编码器将原始 784 维图像压缩为 64 维特征表示，因此在特征压缩过程中，部分细节信息可能会丢失，导致重建图像与原始图像之间存在一定差异。

如果模型训练效果较好，重建图像应当能够保留原始数字的大致形状和主要结构。这说明模型能够从输入图像中提取有效特征，并利用低维特征表示恢复图像。

### 3. 异常检测阈值分析

在原有模型训练完成后，本次实验增加了基于重建误差的异常检测功能。

首先使用原始训练集计算每张图像的重建误差，并将所有训练样本重建误差的第 95 百分位数作为异常检测阈值。

采用这种方法，可以根据模型在训练数据上的重建误差分布自动确定判断标准，避免直接使用人为指定的固定数值。

当输入图像的重建误差超过阈值时，模型将其判断为异常；当重建误差没有超过阈值时，则判断为正常。

需要注意的是，本次实验的阈值来自包含全部十个数字类别的原始训练集，因此它反映的是整个训练数据的重建误差分布，而不是某一个特定正常类别的误差分布。

### 4. 异常检测结果分析

为了验证异常检测功能，本次实验通过向原始 MNIST 图像添加高斯噪声，构造模拟异常样本。

将原始图像与添加噪声后的图像分别输入训练好的自编码器，计算对应的重建误差，并根据异常检测阈值判断图像是否存在异常。

在评价模型性能时，使用 TP、TN、FP 和 FN 统计检测结果，并进一步计算准确率、精确率、召回率和 F1 值。

其中，准确率反映整体检测正确的比例；精确率反映模型判断异常时的可靠程度；召回率反映模型发现异常样本的能力；F1 值综合考虑精确率和召回率。

通过这些评价指标，可以更加全面地分析模型对模拟异常图像的检测效果。

由于本实验采用人为添加高斯噪声的方式构造异常样本，因此实验主要验证模型对噪声扰动的识别能力。实际检测效果需要结合程序运行后输出的指标进行分析。

### 5. 异常检测可视化分析

为了更加直观地观察异常检测过程，本次实验将原始图像、添加噪声后的图像、重建图像以及绝对误差图放在同一张图中进行对比。

通过观察原始图像和添加噪声后的图像，可以发现噪声会改变原始图像的像素分布，使输入图像产生一定程度的扰动。

模型对模拟异常图像进行重建后，可以通过误差图观察原始输入与重建结果之间的差异。误差较大的区域通常会在热力图中呈现出更加明显的颜色。

结合异常检测阈值，可以判断模型是否能够有效识别这些受到噪声干扰的图像。

需要注意的是，重建误差较大并不一定意味着模型能够识别所有异常情况。如果某些噪声图像仍然能够被模型较好地重建，也可能出现异常漏检的情况。

## 四、实验心得与总结

通过本次自编码器与异常检测实验，我对深度学习中的特征提取、数据压缩、图像重建以及异常检测有了更加深入的理解，同时也进一步熟悉了使用 PyTorch 搭建和训练神经网络的完整流程。

首先，通过本次实验，我进一步理解了自编码器的基本结构和工作原理。自编码器由编码器和解码器组成，编码器负责将输入数据压缩为低维特征表示，解码器则根据提取到的特征恢复原始数据。通过这种方式，模型能够学习输入数据中的主要信息。

其次，本次实验让我掌握了均方误差损失函数在图像重建任务中的应用。自编码器通过比较原始图像与重建图像之间的差异计算损失，再利用反向传播和优化器不断更新模型参数，从而逐步改善图像重建效果。


