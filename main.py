import os
import shutil
import random
import numpy as np
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
from torch.utils import data
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from time import time
import matplotlib.pyplot as plt





# 配置Windows系统默认中文字体（解决中文显示乱码问题）
plt.rcParams["font.family"] = ["SimHei"]  # 设置字体为黑体（Windows系统自带）
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题


# ====================== 1. 文件移动函数 ======================
def mymovefile(srcfile, dstfile):
    """移动文件函数：将源文件移动到目标路径"""
    # 检查源文件是否存在
    if not os.path.isfile(srcfile):
        return  # 源文件不存在则直接返回
    try:
        # 分离目标文件的路径和文件名（只获取路径部分）
        fpath, _ = os.path.split(dstfile)
        # 如果目标路径不存在，创建该路径（递归创建多级目录）
        if not os.path.exists(fpath):
            os.makedirs(fpath)
        # 如果目标文件不存在，执行移动操作
        if not os.path.exists(dstfile):
            shutil.move(srcfile, dstfile)
    except Exception as e:
        # 捕获异常并打印错误信息
        print(f"移动失败：{srcfile}，错误：{e}")


# ====================== 2. 数据集划分（只执行一次） ======================
# 定义数据集根路径
file_path = r"D:\CODE\pycharm\Deep_Learning_Class\Cat_Dog_CLA\PetImages"
# 定义测试集目录路径
test_dir = os.path.join(file_path, "test")

# 只在test目录不存在时执行划分（避免重复移动文件）
if not os.path.exists(test_dir):
    test_rate = 0.2  # 测试集比例（20%）
    img_num = 500    # 每类图片总数（猫/狗各500张）
    test_num = int(img_num * test_rate)  # 计算测试集数量（100张）
    # 从1-500中随机选择100个不重复的索引作为测试集
    test_index = random.sample(range(1, img_num + 1), test_num)

    # 移动猫图片到测试集
    for idx in test_index:
        # 拼接源文件路径（训练集中的猫图片）
        src = os.path.join(file_path, "train", "Cat", f"cat.{idx}.jpg")
        # 拼接目标文件路径（测试集中的猫图片）
        dst = os.path.join(file_path, "test", "Cat", f"cat.{idx}.jpg")
        # 执行移动操作
        mymovefile(src, dst)

    # 移动狗图片到测试集
    for idx in test_index:
        # 拼接源文件路径（训练集中的狗图片）
        src = os.path.join(file_path, "train", "Dog", f"dog.{idx}.jpg")
        # 拼接目标文件路径（测试集中的狗图片）
        dst = os.path.join(file_path, "test", "Dog", f"dog.{idx}.jpg")
        # 执行移动操作
        mymovefile(src, dst)

# ====================== 3. 数据预处理 ======================
# 定义图像变换组合（数据增强+预处理）
transform = transforms.Compose([
    transforms.RandomResizedCrop(150),  # 随机裁剪为150x150大小
    transforms.ToTensor(),              # 转换为Tensor格式（CxHxW）
    # 标准化（使用ImageNet数据集的均值和标准差）
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 加载训练集（按文件夹分类，自动分配标签）
train_data = datasets.ImageFolder(os.path.join(file_path, "train"), transform=transform)
# 加载测试集
test_data = datasets.ImageFolder(os.path.join(file_path, "test"), transform=transform)
# 获取类别名称（['Cat', 'Dog']）
class_names = train_data.classes

# 定义批次大小（每次处理32张图片）
batch_size = 32
# 创建训练集数据加载器（打乱顺序）
train_loader = data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
# 创建测试集数据加载器（不打乱顺序）
test_loader = data.DataLoader(test_data, batch_size=batch_size)


# ====================== 4. CNN模型定义 ======================
class CNN(nn.Module):
    """卷积神经网络模型：用于猫狗分类"""
    def __init__(self):
        super(CNN, self).__init__()  # 继承父类初始化
        # 第一层卷积：输入3通道(RGB)，输出20通道，卷积核5x5，步长5
        self.conv1 = nn.Conv2d(3, 20, 5, 5)
        # 第二层卷积：输入20通道，输出50通道，卷积核4x4，步长1
        self.conv2 = nn.Conv2d(20, 50, 4, 1)
        # 全连接层1：输入50*6*6（卷积输出特征图大小），输出200维
        self.fc1 = nn.Linear(50 * 6 * 6, 200)
        # 全连接层2：输入200维，输出2维（对应两类）
        self.fc2 = nn.Linear(200, 2)

    def forward(self, x):
        """前向传播：定义数据在模型中的流动路径"""
        x = F.relu(self.conv1(x))      # 卷积+ReLU激活
        x = F.max_pool2d(x, 2, 2)      # 最大池化（核2x2，步长2）
        x = F.relu(self.conv2(x))      # 卷积+ReLU激活
        x = F.max_pool2d(x, 2, 2)      # 最大池化
        x = x.view(-1, 50 * 6 * 6)     # 展平为一维向量（-1表示自动计算batch_size）
        x = F.relu(self.fc1(x))        # 全连接+ReLU激活
        x = self.fc2(x)                # 输出层
        return F.log_softmax(x, dim=1) # 对数Softmax（输出概率分布）


# ====================== 5. 初始化参数 ======================
# 选择计算设备：优先使用GPU（CUDA），否则使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 实例化模型并移到指定设备
model = CNN().to(device)
# 定义优化器：Adam优化器，学习率1e-4
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 初始化训练过程记录列表
train_losses = []       # 记录训练损失
train_accs = []         # 记录训练准确率
test_losses = []        # 记录测试损失
test_accs = []          # 记录测试准确率
misclassified = []      # 记录错误分类样本
confusion_matrix = np.zeros((2, 2))  # 初始化混淆矩阵（2x2）


# ====================== 6. 训练函数 ======================
def train_one_epoch(model, loader, optimizer, epoch):
    """训练一个epoch的函数"""
    model.train()  # 设置模型为训练模式（启用Dropout等）
    total_loss = 0  # 累计损失
    correct = 0     # 正确预测数
    total = 0       # 总样本数

    # 遍历数据加载器中的每个批次
    for batch_idx, (data, target) in enumerate(loader):
        # 将数据和标签移到指定设备（GPU/CPU）
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()  # 清空梯度（避免累积）

        output = model(data)    # 前向传播得到预测结果
        loss = F.nll_loss(output, target)  # 计算负对数似然损失
        loss.backward()         # 反向传播计算梯度
        optimizer.step()        # 更新模型参数

        # 累计损失和准确率
        total_loss += loss.item() * data.size(0)  # 损失乘以批次大小
        pred = output.argmax(dim=1)               # 获取预测类别（概率最大的类）
        correct += pred.eq(target).sum().item()   # 统计正确预测数
        total += data.size(0)                     # 累计样本数

        # 每10个批次打印一次训练状态
        if batch_idx % 10 == 0:
            print(f'Epoch {epoch + 1}, Step {batch_idx}, Loss: {loss.item():.4f}')

    # 计算平均损失和准确率
    avg_loss = total_loss / total
    avg_acc = correct / total
    train_losses.append(avg_loss)  # 保存训练损失
    train_accs.append(avg_acc)     # 保存训练准确率


# ====================== 7. 测试函数 ======================
def test_model(model, loader, record_misclassified=False):
    """测试模型函数"""
    model.eval()  # 设置模型为评估模式（禁用Dropout等）
    total_loss = 0  # 累计损失
    correct = 0     # 正确预测数
    cm = np.zeros((2, 2))  # 初始化混淆矩阵
    mis = []        # 记录错误分类样本

    with torch.no_grad():  # 禁用梯度计算（节省内存）
        # 遍历数据加载器中的每个批次
        for data, target in loader:
            # 将数据和标签移到指定设备
            data, target = data.to(device), target.to(device)
            output = model(data)  # 前向传播得到预测结果
            # 计算损失（求和模式）
            total_loss += F.nll_loss(output, target, reduction='sum').item()

            pred = output.argmax(dim=1)  # 获取预测类别
            correct += pred.eq(target).sum().item()  # 统计正确预测数

            # 更新混淆矩阵
            for t, p in zip(target.cpu().numpy(), pred.cpu().numpy()):
                cm[t, p] += 1

            # 如果需要记录错误分类样本
            if record_misclassified:
                # 找到错误分类的索引
                wrong_idx = (pred != target).nonzero()
                if wrong_idx.numel() > 0:
                    # 遍历所有错误样本
                    for i in range(wrong_idx.size(0)):
                        # 处理索引维度
                        idx = wrong_idx[i][0] if wrong_idx.dim() > 1 else wrong_idx[i]
                        # 保存错误样本信息
                        mis.append({
                            'images': data[idx].cpu(),    # 图片数据（移到CPU）
                            'true': target[idx].cpu().item(),  # 真实标签
                            'pred': pred[idx].cpu().item()     # 预测标签
                        })

    # 计算平均损失和准确率
    avg_loss = total_loss / len(loader.dataset)
    avg_acc = correct / len(loader.dataset)
    print(f'\nTest: Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.4f}\n')

    return avg_loss, avg_acc, cm, mis  # 返回测试结果


# ====================== 8. 开始训练 ======================
num_epochs = 10  # 训练轮数
start_time = time()  # 记录开始时间

# 遍历每个训练轮次
for epoch in range(num_epochs):
    print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
    # 训练一个epoch
    train_one_epoch(model, train_loader, optimizer, epoch)

    # 最后一轮测试时记录错误样本
    if epoch == num_epochs - 1:
        test_loss, test_acc, confusion_matrix, misclassified = test_model(model, test_loader, True)
    else:
        test_loss, test_acc, _, _ = test_model(model, test_loader)

    # 保存测试结果
    test_losses.append(test_loss)
    test_accs.append(test_acc)

# 打印训练总耗时
print(f"\n训练完成！总耗时：{(time() - start_time) / 60:.2f}分钟")

torch.save(model.state_dict(), 'model.pth')

# ====================== 9. 可视化结果 ======================
def denormalize(img):
    """反归一化函数：将标准化的Tensor转换为可显示的图片"""
    mean = np.array([0.485, 0.456, 0.406])  # 均值
    std = np.array([0.229, 0.224, 0.225])   # 标准差
    img = img.numpy().transpose((1, 2, 0))  # 转换形状：CxHxW → HxWxC
    img = std * img + mean                  # 反归一化
    return np.clip(img, 0, 1)               # 限制像素值在0-1之间


# 创建画布（15x10英寸）
plt.figure(figsize=(15, 10))

# 1. 绘制损失曲线
plt.subplot(2, 3, 1)  # 2行3列，第1个子图
plt.plot(range(1, num_epochs + 1), train_losses, 'b-', label='训练损失')  # 训练损失曲线
plt.plot(range(1, num_epochs + 1), test_losses, 'r-', label='测试损失')    # 测试损失曲线
plt.xlabel('Epoch')       # x轴标签
plt.ylabel('Loss')        # y轴标签
plt.title('损失曲线')     # 标题
plt.legend()              # 显示图例
plt.grid(True)            # 显示网格

# 2. 绘制准确率曲线
plt.subplot(2, 3, 2)  # 2行3列，第2个子图
plt.plot(range(1, num_epochs + 1), train_accs, 'b-', label='训练准确率')  # 训练准确率曲线
plt.plot(range(1, num_epochs + 1), test_accs, 'r-', label='测试准确率')    # 测试准确率曲线
plt.xlabel('Epoch')       # x轴标签
plt.ylabel('Accuracy')    # y轴标签
plt.title('准确率曲线')   # 标题
plt.legend()              # 显示图例
plt.grid(True)            # 显示网格

# 3. 绘制混淆矩阵
plt.subplot(2, 3, 3)  # 2行3列，第3个子图
plt.imshow(confusion_matrix, cmap='Blues')  # 绘制热力图
plt.title('混淆矩阵')                       # 标题
plt.colorbar()                              # 显示颜色条
plt.xticks([0, 1], class_names)             # x轴刻度标签
plt.yticks([0, 1], class_names)             # y轴刻度标签

# 在混淆矩阵中显示具体数值
for i in range(2):
    for j in range(2):
        plt.text(j, i, int(confusion_matrix[i, j]),
                 ha='center', va='center',  # 居中对齐
                 color='white' if confusion_matrix[i, j] > 50 else 'black')  # 根据数值选择文字颜色

# 4. 绘制错误分类示例
plt.subplot(2, 1, 2)  # 2行1列，第2个子图
if misclassified:
    n = min(6, len(misclassified))  # 最多显示6个错误样本
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))  # 创建2x3子图
    axes = axes.flatten()  # 展平为一维数组
    # 遍历错误样本
    for i in range(n):
        ex = misclassified[i]
        img = denormalize(ex['images'])  # 反归一化图片
        axes[i].imshow(img)             # 显示图片
        # 设置标题（真实标签和预测标签）
        axes[i].set_title(f"真实：{class_names[ex['true']]}\n预测：{class_names[ex['pred']]}")
        axes[i].axis('off')             # 关闭坐标轴

    plt.suptitle('错误分类示例', fontsize=16)  # 总标题
else:
    # 如果没有错误样本，显示提示文字
    plt.text(0.5, 0.5, '没有错误分类样本！', ha='center', va='center', fontsize=20)
    plt.axis('off')  # 关闭坐标轴

plt.tight_layout()  # 调整布局（防止重叠）
plt.show()          # 显示所有图表


# ====================== 10. 性能报告 ======================
print("\n" + "=" * 50)
print("模型性能报告")
print("=" * 50)
print(f"最终测试准确率：{test_accs[-1]:.4f}")  # 打印最终测试准确率
# 打印最佳测试准确率及对应epoch
print(f"最佳测试准确率：{max(test_accs):.4f} (Epoch {np.argmax(test_accs) + 1})")
print(f"\n混淆矩阵：")
# 格式化打印混淆矩阵
print(f"          预测：{class_names[0]}    {class_names[1]}")
print(f"真实：{class_names[0]}    {confusion_matrix[0, 0]:.0f}        {confusion_matrix[0, 1]:.0f}")
print(f"真实：{class_names[1]}    {confusion_matrix[1, 0]:.0f}        {confusion_matrix[1, 1]:.0f}")

# 计算各类别准确率
cat_acc = confusion_matrix[0, 0] / (confusion_matrix[0, 0] + confusion_matrix[0, 1])
dog_acc = confusion_matrix[1, 1] / (confusion_matrix[1, 0] + confusion_matrix[1, 1])
# 打印各类别准确率
print(f"\n{class_names[0]}分类准确率：{cat_acc:.4f}")
print(f"{class_names[1]}分类准确率：{dog_acc:.4f}")


