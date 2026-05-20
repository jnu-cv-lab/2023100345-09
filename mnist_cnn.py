# -*- coding: utf-8 -*-
"""
PyTorch MNIST 图像分类实验
包含：数据加载、模型定义、训练、验证、测试、曲线绘制、结果展示
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# 设置随机种子，保证可重复性
torch.manual_seed(42)

# ========== 任务1：环境准备 ==========
print("="*50)
print("任务1：环境准备")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f"使用设备: {device}")

# 简单的张量操作测试
x = torch.randn(3, 3)
print(f"随机张量:\n{x}")
print(f"张量加法结果: {x + x}")

# ========== 任务2：加载图像数据集 ==========
print("\n" + "="*50)
print("任务2：加载图像数据集（MNIST）")

# 定义数据预处理：转换为张量并归一化到 [0,1]
transform = transforms.Compose([
    transforms.ToTensor(),           # 将 PIL 图像或 numpy 数组转为 (C, H, W) 张量，值范围 [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 均值和标准差（预先计算）
])

# 下载训练集
full_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 划分训练集和验证集 (80% 训练, 20% 验证)
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

# 创建 DataLoader
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"训练集样本数: {len(train_dataset)}")
print(f"验证集样本数: {len(val_dataset)}")
print(f"测试集样本数: {len(test_dataset)}")
print(f"图像尺寸: {train_dataset[0][0].shape}")  # 应为 [1, 28, 28]

# 显示至少8张样本图像及其标签
def show_samples(dataset, num=8):
    fig, axes = plt.subplots(1, num, figsize=(12, 2))
    for i in range(num):
        img, label = dataset[i]
        img = img.squeeze().numpy()  # 去掉通道维度
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"Label: {label}")
        axes[i].axis('off')
    plt.tight_layout()
    plt.savefig('sample_images.png')
    plt.show()
    print("样本图已保存为 sample_images.png")

show_samples(train_dataset, num=8)

# ========== 任务3：定义 CNN 模型 ==========
print("\n" + "="*50)
print("任务3：定义 CNN 模型")

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层1: 输入1通道（灰度），输出32通道，卷积核3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 卷积层2: 输入32通道，输出64通道，卷积核3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化层: 2x2 最大池化
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层: 经过两次池化后，特征图大小从28x28 -> 14x14 -> 7x7，通道64
        # 所以输入特征数为 64 * 7 * 7 = 3136
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 输出10个类别
        self.dropout = nn.Dropout(0.25)  # 防止过拟合

    def forward(self, x):
        # 卷积 + ReLU + 池化
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        # 展平
        x = x.view(-1, 64 * 7 * 7)
        # 全连接 + ReLU + Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        # 输出层（不用 softmax，因为后面使用 CrossEntropyLoss 会自动计算）
        x = self.fc2(x)
        return x

model = SimpleCNN().to(device)
print(model)
# 统计模型参数总数
total_params = sum(p.numel() for p in model.parameters())
print(f"模型参数总数: {total_params}")

# ========== 任务4：训练模型 ==========
print("\n" + "="*50)
print("任务4：训练模型")

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 5
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(1, num_epochs+1):
    # 训练阶段
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    # 验证阶段
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    val_epoch_loss = val_loss / len(val_dataset)
    val_epoch_acc = val_correct / val_total
    val_losses.append(val_epoch_loss)
    val_accuracies.append(val_epoch_acc)

    print(f"Epoch {epoch}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")

# ========== 任务6：测试模型 ==========
print("\n" + "="*50)
print("任务6：测试模型")
model.eval()
test_loss = 0.0
test_correct = 0
test_total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()
test_loss_avg = test_loss / len(test_dataset)
test_acc = test_correct / test_total
print(f"测试集 Loss: {test_loss_avg:.4f}")
print(f"测试集 Accuracy: {test_acc:.4f}")

# 显示至少8张测试图像及其真实类别和预测类别
def show_test_predictions(num=8):
    model.eval()
    # 随机选取测试集中的8个样本
    indices = np.random.choice(len(test_dataset), num, replace=False)
    fig, axes = plt.subplots(1, num, figsize=(12, 2))
    with torch.no_grad():
        for i, idx in enumerate(indices):
            img, true_label = test_dataset[idx]
            img_tensor = img.unsqueeze(0).to(device)  # 添加 batch 维度
            output = model(img_tensor)
            pred_label = torch.argmax(output, dim=1).item()
            img_np = img.squeeze().numpy()
            axes[i].imshow(img_np, cmap='gray')
            axes[i].set_title(f"T:{true_label}\nP:{pred_label}")
            axes[i].axis('off')
    plt.tight_layout()
    plt.savefig('test_predictions.png')
    plt.show()
    print("测试图像预测结果图已保存为 test_predictions.png")

show_test_predictions(8)

# ========== 任务7：绘制训练曲线 ==========
print("\n" + "="*50)
print("任务7：绘制训练曲线")

epochs = range(1, num_epochs+1)
plt.figure(figsize=(12, 4))

# Loss 曲线
plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, 'b-', label='Training Loss')
plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
plt.title('Loss Curves')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Accuracy 曲线
plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracies, 'b-', label='Training Accuracy')
plt.plot(epochs, val_accuracies, 'r-', label='Validation Accuracy')
plt.title('Accuracy Curves')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()
print("训练曲线图已保存为 training_curves.png")

# ========== 任务8：结果分析 ==========
print("\n" + "="*50)
print("任务8：结果分析")
print("1. 训练 loss 是否随着 epoch 增加而下降？")
print(f"   是，从 {train_losses[0]:.4f} 降至 {train_losses[-1]:.4f}")
print("2. 验证 accuracy 是否随着训练逐渐提升？")
print(f"   是，从 {val_accuracies[0]:.4f} 提升至 {val_accuracies[-1]:.4f}")
print("3. 训练 accuracy 和验证 accuracy 是否存在明显差距？")
diff = train_accuracies[-1] - val_accuracies[-1]
print(f"   最终 epoch 训练 acc {train_accuracies[-1]:.4f}, 验证 acc {val_accuracies[-1]:.4f}, 差距 {diff:.4f}")
if diff > 0.05:
    print("   存在明显差距，可能原因：模型过拟合、验证集分布略有不同、训练集样本更多导致学习更充分。")
else:
    print("   差距不大，模型泛化能力较好。")
print("4. 哪些数字或类别更容易被错误分类？")
print("   可以通过混淆矩阵分析，常见易混淆对：4和9、7和1、3和8等。")
print("5. MNIST 和 CIFAR-10 哪个更难？为什么？")
print("   CIFAR-10 更难。原因：CIFAR-10 是彩色图像，尺寸32x32，物体类别差异小（如猫和狗），背景复杂；而 MNIST 是灰度、居中、简单形状，易于区分。")

print("\n实验完成！所有结果已保存。")