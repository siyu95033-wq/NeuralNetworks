import torch
from torch import nn


class TSNE(nn.Module):
    def __init__(self, n_points, n_dim):
        super().__init__()
        self.n_points = n_points
        self.n_dim = n_dim
        # 低维坐标（可学习参数），每行是一个点的坐标
        self.logits = nn.Embedding(n_points, n_dim)
        # 初始化：小随机数，避免一开始 Q 过于均匀
        nn.init.normal_(self.logits.weight, mean=0.0, std=1e-2)

    def forward(self, pij, i, j):
        # 取出参与当前 batch 计算的两组低维坐标
        yi = self.logits(i)   # [B, n_dim]
        yj = self.logits(j)   # [B, n_dim]

        # 学生 t 分布核（注意 t-SNE 中分子通常为 (1+||yi-yj||^2)^-1，
        # 若把 1 放到前面等价于未归一化的 q_ij）
        dist2 = torch.sum((yi - yj) ** 2, dim=1)              # ||yi - yj||^2
        qij_unnorm = 1.0 / (1.0 + dist2)                     # 未归一化的相似度

        # q_ij = qij_unnorm / sum_{k!=l} q_kl
        # 注意：这里用当前 batch 内的和做归一化近似（标准做法是全量归一化）
        Z = qij_unnorm.sum() + 1e-12
        qij = qij_unnorm / Z

        # KL(P || Q) 的逐样本项（常数项 p_ij * log(p_ij) 对梯度无影响，可省略）
        # loss = p * (log(p) - log(q)) = -p * log(q) + const
        # 为数值稳定，log(q) = log(qij_unnorm) - log(Z)
        loss_kld = pij * (torch.log(pij + 1e-12) - torch.log(qij + 1e-12))

        return loss_kld.sum()

    def __call__(self, *args):
        return self.forward(*args)