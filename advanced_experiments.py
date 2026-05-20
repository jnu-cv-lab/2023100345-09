# -*- coding: utf-8 -*-
"""
PyTorch 进阶实验：修改网络结构、比较优化器、MNIST vs CIFAR-10
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import time

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ========== 1. 定义多种CNN模型结构 ==========
class BaselineCNN(nn.Module):
    """基础模型（原实验中的模型）"""
    def __init__(self, input_channels=1, num_classes=10):
        super(BaselineCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # 计算全连接层输入维度：输入假设为28x28，两次池化后为7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.25)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class DeeperCNN(nn.Module):
    """更深网络：增加一个卷积层"""
    def __init__(self, input_channels=1, num_classes=10):
        super(DeeperCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # 经过三次池化（28->14->7->3）? 实际上两个池化层后已经是7x7，再加一次池化变为3x3
        # 注意：为了通用性，这里动态计算输入维度
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))  # 第三次池化
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class WiderCNN(nn.Module):
    """更宽网络：增加卷积核数量"""
    def __init__(self, input_channels=1, num_classes=10):
        super(WiderCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.25)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class LargerFC(nn.Module):
    """更大全连接层"""
    def __init__(self, input_channels=1, num_classes=10):
        super(LargerFC, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.25)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ========== 2. 定义训练和测试函数 ==========
def train_model(model, train_loader, val_loader, epochs=5, lr=0.001, optimizer_name='Adam'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError("Unsupported optimizer")
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0
    
    for epoch in range(1, epochs+1):
        # 训练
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
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = correct / total
        
        # 验证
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
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct / val_total
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
    
    return best_val_acc, train_accs[-1], val_accs[-1]

def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return correct / total

# ========== 3. 数据准备（MNIST 和 CIFAR-10）==========
def get_data_loaders(dataset_name, batch_size=64):
    if dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        full_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
        input_channels = 1
        img_size = 28
    elif dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        full_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        input_channels = 3
        img_size = 32
    else:
        raise ValueError("Unknown dataset")
    
    train_size = int(0.8 * len(full_train))
    val_size = len(full_train) - train_size
    train_set, val_set = random_split(full_train, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, input_channels, img_size

# ========== 进阶任务1：修改网络结构对比（使用MNIST）==========
print("="*60)
print("进阶任务1：修改网络结构对比 (MNIST)")
print("="*60)

# 获取MNIST数据加载器
train_loader, val_loader, test_loader, input_channels, img_size = get_data_loaders('MNIST')
models_to_test = {
    'Baseline': BaselineCNN(input_channels=input_channels, num_classes=10),
    'Deeper': DeeperCNN(input_channels=input_channels, num_classes=10),
    'Wider': WiderCNN(input_channels=input_channels, num_classes=10),
    'LargerFC': LargerFC(input_channels=input_channels, num_classes=10)
}
results_struct = {}
for name, model in models_to_test.items():
    print(f"\n训练 {name}...")
    start = time.time()
    best_val_acc, final_train_acc, final_val_acc = train_model(model, train_loader, val_loader, epochs=5, lr=0.001, optimizer_name='Adam')
    test_acc = test_model(model, test_loader)
    elapsed = time.time() - start
    results_struct[name] = {
        'test_acc': test_acc,
        'best_val_acc': best_val_acc,
        'final_train_acc': final_train_acc,
        'final_val_acc': final_val_acc,
        'time': elapsed
    }
    print(f"{name} 测试准确率: {test_acc:.4f}, 训练时间: {elapsed:.2f}s")

print("\n网络结构对比结果:")
print(f"{'Model':<12} {'Test Acc':<10} {'Best Val Acc':<12} {'Time (s)':<8}")
for name, res in results_struct.items():
    print(f"{name:<12} {res['test_acc']:.4f}     {res['best_val_acc']:.4f}        {res['time']:.2f}")

# ========== 进阶任务2：比较优化器（使用Baseline模型，MNIST）==========
print("\n" + "="*60)
print("进阶任务2：优化器比较 (MNIST)")
print("="*60)

optimizers = ['Adam', 'SGD']
learning_rates = [0.001, 0.01]
opt_results = {}
for opt in optimizers:
    for lr in learning_rates:
        print(f"\n训练 {opt}, lr={lr}...")
        model = BaselineCNN(input_channels=input_channels, num_classes=10)
        best_val_acc, _, _ = train_model(model, train_loader, val_loader, epochs=5, lr=lr, optimizer_name=opt)
        test_acc = test_model(model, test_loader)
        opt_results[(opt, lr)] = test_acc
        print(f"测试准确率: {test_acc:.4f}")

print("\n优化器比较结果:")
print(f"{'Optimizer':<10} {'Learning Rate':<12} {'Test Accuracy':<12}")
for (opt, lr), acc in opt_results.items():
    print(f"{opt:<10} {lr:<12} {acc:.4f}")

# ========== 进阶任务3：比较 MNIST 和 CIFAR-10 ==========
print("\n" + "="*60)
print("进阶任务3：MNIST vs CIFAR-10")
print("="*60)

datasets_to_compare = ['MNIST', 'CIFAR10']
compare_results = {}
for ds in datasets_to_compare:
    print(f"\n处理数据集: {ds}")
    train_loader, val_loader, test_loader, in_ch, img_sz = get_data_loaders(ds)
    # 注意：CIFAR-10 图像尺寸32x32，需要调整全连接层输入维度。简单起见我们使用一个通用的CNN结构（可根据尺寸动态计算）
    # 但为了公平比较，我们定义一个简单的CNN，输入通道和全连接层自适应
    class SimpleCNN(nn.Module):
        def __init__(self, input_channels, img_size, num_classes=10):
            super(SimpleCNN, self).__init__()
            self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            # 计算全连接输入维度
            self.img_size = img_size
            self._to_linear = None
            self._compute_linear_size()
            self.fc1 = nn.Linear(self._to_linear, 128)
            self.fc2 = nn.Linear(128, num_classes)
            self.dropout = nn.Dropout(0.25)
            self.relu = nn.ReLU()

        def _compute_linear_size(self):
            with torch.no_grad():
                x = torch.zeros(1, self.conv1.in_channels, self.img_size, self.img_size)
                x = self.pool(self.relu(self.conv1(x)))
                x = self.pool(self.relu(self.conv2(x)))
                self._to_linear = x.numel()

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x

    model = SimpleCNN(in_ch, img_sz, 10).to(device)
    best_val_acc, _, _ = train_model(model, train_loader, val_loader, epochs=5, lr=0.001, optimizer_name='Adam')
    test_acc = test_model(model, test_loader)
    compare_results[ds] = test_acc
    print(f"{ds} 测试准确率: {test_acc:.4f}")

print("\nMNIST vs CIFAR-10 对比结果:")
print(f"{'Dataset':<10} {'Image Type':<15} {'Classes':<8} {'Test Accuracy':<12} {'Difficulty'}")
print(f"{'MNIST':<10} {'Grayscale':<15} {'10':<8} {compare_results['MNIST']:.4f}        {'Easy'}")
print(f"{'CIFAR-10':<10} {'Color':<15} {'10':<8} {compare_results['CIFAR10']:.4f}        {'Harder'}")

print("\n所有进阶任务完成！")