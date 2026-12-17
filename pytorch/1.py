import sys
import os

# 动态获取项目根目录 (也就是 pytorch 的上一级)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import torch
import torch.nn as nn

# 现在可以正常导入了
from pytorch.common.losses import TotalLoss
from pytorch.VEmotionNet.models.pretrained_net import CNNNet


def diagnose():
    print("=== 开始体检 ===")

    # 1. 模拟数据 (Batch=8, Channel=3, Depth=1, H=128, W=128)
    dummy_data = torch.randn(8, 3, 1, 128, 128)
    # 模拟真实标签，范围通常在 -1 到 1 之间
    dummy_targets = torch.randn(8, 2)

    # 2. 实例化网络
    net = CNNNet(num_classes=2, depth=18, data_size={"width": 128, "height": 128, "depth": 1})
    net.train()

    # 3. 实例化你写的损失函数 (必须确保你的 losses.py 里已经有 CCCLoss 类)
    try:
        loss_fn = TotalLoss({"MSE": {"w": 1.0}, "CCC": {"w": 1.0}}, 1, 0)
    except Exception as e:
        print("实例化 TotalLoss 失败！请检查 losses.py 里是否写了 CCC 相关的代码。")
        raise e

    # 4. 前向传播
    logits = net(dummy_data)
    print(f"网络输出形状: {logits.shape}，输出值样例: {logits[0].tolist()}")

    # 5. 计算损失
    loss = loss_fn(logits, dummy_targets)
    print(f"初始计算出的 Loss: {loss.item():.4f}")

    # 6. 反向传播
    loss.backward()

    # 7. 检查每一层的梯度大小
    print("\n=== 检查各层梯度（找出爆炸源头） ===")
    max_grad = 0
    for name, param in net.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > max_grad:
                max_grad = grad_norm
            # 如果梯度大于 10，说明这一层已经开始异常了
            if grad_norm > 10:
                print(f"[警告] 层 {name} 梯度过大！梯度范数: {grad_norm:.2f}")

    print(f"当前 Batch 的最大梯度范数: {max_grad:.2f}")
    if max_grad > 10:
        print("=> 结论：你的网络梯度严重爆炸！必须加入梯度裁剪（Gradient Clipping）。")
    else:
        print("=> 结论：梯度正常。")


if __name__ == "__main__":
    diagnose()