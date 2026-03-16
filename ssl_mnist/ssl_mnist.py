from torchvision import transforms, datasets
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import torch.optim as optim
import itertools
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 数据预处理与强弱增强定义
# ==========================================
# 基本处理(面向测试与仅监督训练)
transform_basic = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 弱增强(面向一致性正则的伪标签生成)
transform_weak = transforms.Compose([
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 自定义一个简单的加噪声函数
class AddGaussianNoise(object):
    def __init__(self, mean=0, std=1):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        # 加入合理的高斯噪声
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

# 强增强(面向一致性正则的预测)
transform_strong = transforms.Compose([
    # transforms.RandomRotation(15),
    # transforms.RandomRotation(5),
    # transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    # transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    # transforms.RandomErasing(p=0.5, scale=(0.02, 0.1)),

    AddGaussianNoise(0., 0.3),

    transforms.Normalize((0.1307,), (0.3081,))
])

# 自定义无标签数据集, 同时返回弱增强和强增强后的图像
class UnlabeledDataset(Dataset):
    def __init__(self, base_dataset, indices):
        self.base_dataset = base_dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[self.indices[idx]]
        img_weak = transform_weak(img)
        img_strong = transform_strong(img)
        img_basic = transform_basic(img)
        return img_basic, img_weak, img_strong
    
class LabeledDataset(Dataset):
    def __init__(self, base_dataset, indices):
        self.base_dataset = base_dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, target = self.base_dataset[self.indices[idx]]
        return transform_weak(img), target  # 监督数据也做弱增强防止过拟合

def get_mnist_splits(num_per_class):
    """根据给定的每类样本数, 划分有标签和无标签数据集"""
    base_train = datasets.MNIST('./data', train=True, download=True)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform_basic)

    targets = np.array(base_train.targets)
    labeled_indices = []
    unlabeled_indices = []

    for i in range(10):
        idx = np.where(targets == i)[0]
        np.random.shuffle(idx)
        labeled_indices.extend(idx[:num_per_class])
        unlabeled_indices.extend(idx[num_per_class:])

    labeled_set = LabeledDataset(base_train, labeled_indices)
    unlabeled_set = UnlabeledDataset(base_train, unlabeled_indices)

    return labeled_set, unlabeled_set, test_dataset

# ==========================================
# 2. 仅监督模型定义(简单CNN)
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)

        self.bn1 = nn.BatchNorm2d(32)  # v2

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.bn2 = nn.BatchNorm2d(64)  # v2

        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        # self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        # x = self.dropout(x)
        x = self.fc2(x)
        return x
    
# ==========================================
# 3. 训练
# ==========================================
def evaluate(model, test_loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    cm = confusion_matrix(all_targets, all_preds)
    return acc, f1, cm

def train_experiment(method, num_labels_per_class, epochs=10, device='cpu'):
    print(f"\n--- 实验启动: {method} | 每类标注数: {num_labels_per_class} ---")
    labeled_set, unlabeled_set, test_dataset = get_mnist_splits(num_labels_per_class)

    labeled_loader = DataLoader(labeled_set, batch_size=32, shuffle=True, drop_last=True)
    unlabeled_loader = DataLoader(unlabeled_set, batch_size=128, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    threshold = 0.9  # τ

    model.train()
    for epoch in range(epochs):
        labeled_iter = itertools.cycle(labeled_loader)
        total_loss, total_sup, total_unsup = 0, 0, 0

        # 针对半监督, 以无标签数据的长度为主循环
        pbar = tqdm(unlabeled_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        for unlab_batch in pbar:
            # 1. 获取监督数据
            inputs_x, targets_x = next(labeled_iter)
            inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)

            # 监督损失
            logits_x = model(inputs_x)
            sup_loss = F.cross_entropy(logits_x, targets_x)

            unsup_loss = torch.tensor(0.0).to(device)

            # 2. 获取无标签数据并计算半监督损失
            if method != 'baseline':
                img_basic, img_weak, img_strong = unlab_batch

                if method == 'pseudo_label':
                    # 伪标签
                    inputs_u = img_basic.to(device)
                    logits_u = model(inputs_u)
                    probs_u = torch.softmax(logits_u, dim=1)
                    max_probs, pseudo_labels = torch.max(probs_u, dim=1)

                    # 掩码: 只取置信度大于threshold的样本
                    mask = max_probs.ge(threshold).float()
                    if mask.sum() > 0:
                        unsup_loss = (F.cross_entropy(logits_u, pseudo_labels, reduction='none') * mask).mean()

                elif method == 'consistency':
                    # 一致性正则
                    inputs_u_w = img_weak.to(device)
                    inputs_u_s = img_strong.to(device)

                    with torch.no_grad():
                        logits_u_w = model(inputs_u_w)
                        probs_u_w = torch.softmax(logits_u_w, dim=1)
                        max_probs, pseudo_labels = torch.max(probs_u_w, dim=1)
                        mask = max_probs.ge(threshold).float()

                    logits_u_s = model(inputs_u_s)
                    if mask.sum() > 0:
                        unsup_loss = (F.cross_entropy(logits_u_s, pseudo_labels, reduction='none') * mask).mean()

            # 3. 总损失与反向传播

            lambda_u = 0.5  # 引入权重系数

            # loss = sup_loss + unsup_loss
            loss = sup_loss + lambda_u * unsup_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_sup += sup_loss.item()
            total_unsup += unsup_loss.item()
            pbar.set_postfix({'Loss': total_loss/(pbar.n+1)})

    # 评估
    acc, f1, cm = evaluate(model, test_loader, device)
    print(f"[{method} - {num_labels_per_class}/class] Top-1 Acc: {acc*100:.2f} | Macro-F1: {f1*100:.2f}%")
    return acc, f1 ,cm

# ==========================================
# 4. 控制与可视化绘制
# ==========================================
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    budgets = [20, 50, 100]
    methods = ['baseline', 'pseudo_label', 'consistency']

    results = {m: {'acc': [], 'f1': [], 'cm': None} for m in methods}

    torch.manual_seed(37)
    np.random.seed(37)

    for budget in budgets:
        for method in methods:
            # acc, f1, cm  = train_experiment(method, budget, epochs=10, device=device)
            acc, f1, cm  = train_experiment(method, budget, epochs=30, device=device)
            results[method]['acc'].append(acc)
            results[method]['f1'].append(f1)
            # 保存最大标签量下的一致性正则混淆矩阵用于展示
            if budget == 100 and method == 'consistency':
                results['final_cm'] = cm
    
    # 绘制曲线
    plt.figure(figsize=(12, 5))

    #Accuracy曲线
    plt.subplot(1, 2, 1)
    for method in methods:
        plt.plot(budgets, results[method]['acc'], marker='o', label=method)
    plt.title('Top-1 Accuracy vs Labeled Budget')
    plt.xlabel('Labeled Samples per Class')
    plt.ylabel('Accuracy')
    plt.xticks(budgets)
    plt.legend()
    plt.grid(True)

    # Macro-F1曲线
    plt.subplot(1, 2, 2)
    for method in methods:
        plt.plot(budgets, results[method]['f1'], marker='s', label=method)
    plt.title('Macro-F1 vs Labeled Budget')
    plt.xlabel('Labeled Samples per Class')
    plt.ylabel('Macro-F1 Score')
    plt.xticks(budgets)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('learning_curves.png')
    print("\n学习曲线已保存为: learning_curves.png")

    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(results['final_cm'], annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (Consistency Reg, Budget=100)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("混淆矩阵已保存为: confusion_matrix.png")

if __name__ == "__main__":
    main()