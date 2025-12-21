import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# 配置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 1. 定义模型结构（必须与训练时一致） ======================
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 20, 5, 5)
        self.conv2 = nn.Conv2d(20, 50, 4, 1)
        self.fc1 = nn.Linear(50 * 6 * 6, 200)
        self.fc2 = nn.Linear(200, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 50 * 6 * 6)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

# ====================== 2. 加载预训练模型 ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)

# 加载模型参数（关键：map_location适配CPU/GPU）
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()  # 设置为评估模式（禁用Dropout等）
print("模型加载完成！")

# ====================== 3. 定义图像预处理（必须与训练时一致） ======================
transform = transforms.Compose([
    transforms.Resize((150, 150)),  # 调整为训练时的尺寸
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====================== 4. 推理函数 ======================
def predict_image(image_path):
    # 加载并预处理图像
    image = Image.open(image_path).convert('RGB')  # 确保RGB格式
    input_tensor = transform(image).unsqueeze(0)  # 添加batch维度（1,3,150,150）
    input_tensor = input_tensor.to(device)

    # 推理（禁用梯度计算）
    with torch.no_grad():
        output = model(input_tensor)
        pred_prob = torch.exp(output)  # 转换为概率（因为模型输出是log_softmax）
        pred_class = output.argmax(dim=1).item()  # 获取预测类别索引

    # 类别映射
    class_names = ['猫', '狗']
    result = class_names[pred_class]
    confidence = pred_prob[0][pred_class].item()  # 预测置信度

    # 显示结果
    plt.figure(figsize=(6, 4))
    plt.imshow(image)
    plt.title(f'预测结果：{result}\n置信度：{confidence:.4f}')
    plt.axis('off')
    plt.show()

    return result, confidence

# ====================== 5. 测试推理 ======================
if __name__ == "__main__":
    # 替换为你的图片路径
    test_image_path =  r"D:\CODE\pycharm\Deep_Learning_Class\Cat_Dog_CLA\PetImages\Recognition\dog0.jpg"
    result, confidence = predict_image(test_image_path)
    print(f"\n预测结果：{result}")
    print(f"置信度：{confidence:.2%}")